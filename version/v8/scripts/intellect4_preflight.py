"""Weight-free coverage of the published INTELLECT-4 expert projections."""
import json
from math import ceil, floor, log, pi
from pathlib import Path

from version.v8.scripts import convert_gguf_to_bump_v8 as gguf
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "test_assets/intellect4/layouts.json"
FORMATS = {name: getattr(gguf, "GGML_TYPE_" + name.upper()) for name in (
    "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "q2_k", "iq3_xxs",
    "iq3_s", "q3_k", "q4_k", "q5_k", "iq4_xs",
)}


ROLES = ("gate", "up", "down", "shared_gate", "shared_up", "shared_down")


def rotary_frequencies(ratio, pairs=32):
    """Pairwise RoPE, with the 65536-token YaRN ramp on compressed layers."""
    if ratio not in (0, 4, 128) or not 1 <= pairs <= 32:
        raise ValueError("invalid rotary geometry")
    base = 160000 if ratio else 10000
    low = max(0, floor(pairs * log(65536 / (32 * 2 * pi)) / log(base)))
    high = min(2 * pairs - 1, ceil(pairs * log(65536 / (2 * pi)) / log(base)))

    def freq(i):
        ramp = min(1, max(0, (i - low) / max(0.001, high - low))) if ratio else 0
        return base ** (-i / pairs) * (1 - ramp + ramp / 16)

    return [freq(i) for i in range(pairs)]


def inventory():
    profiles = json.loads(PROFILES.read_text())["profiles"]
    result = {}
    for profile, record in profiles.items():
        layers = [None] * 43
        for key, indices in record["gate_up_down"].items():
            triple = tuple(key.split("/"))
            if len(triple) != 3 or not set(triple) <= FORMATS.keys():
                raise ValueError(f"{profile}: unsupported gate/up/down {key}")
            for i in indices:
                if type(i) is not int or not 0 <= i < 43 or layers[i] is not None:
                    raise ValueError(f"{profile}: invalid or duplicate layer {i}")
                layers[i] = triple
        if None in layers:
            raise ValueError(f"{profile}: incomplete layer inventory")
        result[profile] = layers
    return result


def packed_layouts():
    records = json.loads(PROFILES.read_text())["profiles"]
    routed = inventory()
    for profile, layers in routed.items():
        shared = [None] * 43
        for key, indices in records[profile]["shared_gate_up_down"].items():
            triple = tuple(key.split("/"))
            if len(triple) != 3 or not set(triple) <= {"q5_k", "q6_k", "q8_0"}:
                raise ValueError(f"invalid shared formats in {profile}")
            for i in indices:
                if type(i) is not int or not 0 <= i < 43 or shared[i] is not None:
                    raise ValueError(f"invalid shared layer {i}")
                shared[i] = triple
        if None in shared:
            raise ValueError(f"missing shared layer in {profile}")
        yield profile, [a + b for a, b in zip(layers, shared)]


def expert_circuit(formats, rows=1, width=4096, inner=2048):
    """One preselected expert. No routing, replication or dense expansion."""
    gate, up, down = formats
    graph = projection_graph(rows, width, width)
    graph["name"] = "intellect4_selected_expert"
    graph["native_entry"]["function"] = "ck_intellect4_selected_expert"
    for key in ("gate", "up", "activated"):
        graph["activation_buffers"][key] = {"shape": [rows, inner]}
        graph["activation_bindings"][key] = key
    schema = {}

    def project(role, dtype, source, target, k, n):
        op = f"linear_rows_{dtype}_checked"
        weight = f"expert.{role}"
        schema[weight] = ([n, k], dtype.upper())
        return {
            "id": role, "op": op, "kernel": op + "_f32", "returns_status": True,
            "weight_refs": {"weight": weight},
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": target}},
            "params": {"M": rows, "K": k, "N": n, "call_constants": {
                "input_elements": rows*k, "weight_bytes": n*gguf.ggml_row_bytes(FORMATS[dtype], k),
                "output_elements": rows*n, "rows": rows, "width": k, "channels": n,
            }},
        }

    graph["block_types"]["block"]["body"]["ops"] = [
        project("gate", gate, "external:input", "gate", width, inner),
        project("up", up, "external:input", "up", width, inner),
        {
            "id": "activated", "op": "clamped_swiglu_rows_checked",
            "kernel": "clamped_swiglu_rows_checked_f32", "returns_status": True,
            "graph_slots": {"inputs": {"gate": "gate", "up": "up"}, "outputs": {"output": "activated"}},
            "params": {"N": rows*inner, "limit": 10.0, "call_constants": dict.fromkeys(
                ("gate_elements", "up_elements", "output_elements", "elements"), rows*inner)},
        },
        project("down", down, "activated", "output", inner, width),
    ]
    config = dict(num_layers=1, embed_dim=width, num_heads=1, num_kv_heads=1, head_dim=width,
                  intermediate_size=inner, context_length=rows, max_seq_len=rows,
                  activation_buffer_dtypes=dict.fromkeys(graph["activation_buffers"], "fp32"))
    return graph, config, schema


def report():
    profiles = json.loads(PROFILES.read_text())["profiles"]
    result = {}
    for name, combined in packed_layouts():
        layers = [layout[:3] for layout in combined]
        shared = sum(2048 * gguf.ggml_row_bytes(getattr(gguf, "GGML_TYPE_" + fmt.upper()), 4096)
                     for layout in combined for fmt in layout[3:])
        size = 0
        for triple in layers:
            graph, _, _ = expert_circuit(triple)
            for node in graph["block_types"]["block"]["body"]["ops"]:
                path = ROOT / "kernel_maps" / (node["kernel"] + ".json")
                provider = json.loads(path.read_text())
                if provider["id"] != node["kernel"] or provider["op"] != node["op"]:
                    raise ValueError(f"provider mismatch: {path}")
                size += 256 * node["params"]["call_constants"].get("weight_bytes", 0)
        if not 0 < size < size + shared < profiles[name]["bytes"]:
            raise ValueError(f"{name}: impossible expert bank size")
        result[name] = dict(layers=len(layers), combinations=len(set(layers)),
                            expert_bytes=size, shared_expert_bytes=shared, file_bytes=profiles[name]["bytes"])
    return {"profiles": result, "scope": "routed projection maps and shared expert inventory",
            "download_ready": False, "native_checkpoint_profiles": ["IQ2_XS"],
            "pending": ["independent logit agreement across longer contexts",
                        "other checkpoint profiles and serving memory checks"]}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))


def router_circuit(layer, rows=1, width=4096, experts=256, top_k=6, vocab=129280):
    from version.v8.scripts.checked_circuit_authoring_v8 import sigmoid_router_graph

    if type(layer) is not int or not 0 <= layer < 43:
        raise ValueError("invalid INTELLECT-4 layer")
    prefix = f"blk.{layer}"
    bias = prefix + ".exp_probs_b.bias"
    graph, config, schema = sigmoid_router_graph(
        "intellect4_router", rows, width, experts, top_k, 1.5,
        prefix + ".ffn_gate_inp.weight", bias)
    route = graph["block_types"]["block"]["body"]["ops"][1]
    mode = "table" if layer < 3 else "topk"
    route["op"] = f"sqrtsoftplus_{mode}_router_checked"
    route["kernel"] = route["op"] + "_f32"
    if mode == "table":
        table = prefix + ".ffn_gate_tid2eid.weight"
        del schema[bias]
        schema[table] = ([vocab, top_k], "I32")
        graph["activation_buffers"]["tokens"] = {"shape": [rows]}
        graph["activation_bindings"]["tokens"] = "tokens"
        config["activation_buffer_dtypes"]["tokens"] = "i32"
        route["graph_slots"]["inputs"]["tokens"] = "external:tokens"
        route["weight_refs"] = {"table": table}
        sizes = route["params"]["call_constants"]
        del sizes["bias_elements"]
        sizes.update(token_elements=rows, table_elements=vocab*top_k, vocab=vocab)
        route["params"]["V"] = vocab
    return graph, config, schema


def stream_circuit(rows, width):
    """Probe the residual path with projected mix logits and an external branch."""
    graph = projection_graph(rows, width, width)
    graph["name"] = "intellect4_streams"
    graph["native_entry"]["function"] = "ck_intellect4_streams"
    shapes = {"mix": [rows, 24], "streams": [rows, 4, width], "branch": [rows, width],
              "coefficients": [rows, 24], "pre": [rows, width], "output": [rows, 4, width]}
    graph["activation_buffers"] = {k: {"shape": shape} for k, shape in shapes.items()}
    graph["activation_bindings"] = {k: k for k in shapes}
    ops = graph["block_types"]["block"]["body"]["ops"] = []
    for mode in ("coefficients", "pre", "post"):
        op = f"manifold_{mode}4_checked"
        target = "output" if mode == "post" else mode
        node = {"id": target, "op": op, "kernel": op + "_f32", "returns_status": True}
        if mode == "coefficients":
            inputs = {"mix": "external:mix"}
            node["weight_refs"] = {"scale": "scale", "base": "base"}
            node["params"] = {"R": rows, "epsilon": 1e-6, "call_constants": {
                "mix_elements": rows*24, "scale_elements": 3, "base_elements": 24,
                "output_elements": rows*24, "rows": rows, "iterations": 20}}
        else:
            inputs = {"streams": "external:streams", "coefficients": "coefficients"}
            sizes = dict(stream_elements=rows*4*width, coefficient_elements=rows*24,
                         output_elements=rows*width, rows=rows, width=width)
            if mode == "post":
                inputs["branch"] = "external:branch"
                sizes.update(branch_elements=rows*width, output_elements=4*rows*width)
            node["params"] = {"R": rows, "W": width, "call_constants": sizes}
        node["graph_slots"] = {"inputs": inputs, "outputs": {"output": target}}
        ops.append(node)
    config = dict(num_layers=1, embed_dim=width, num_heads=1, num_kv_heads=1, head_dim=width,
                  intermediate_size=width, context_length=rows, max_seq_len=rows,
                  activation_buffer_dtypes=dict.fromkeys(shapes, "fp32"))
    return graph, config, {"scale": ([3], "F32"), "base": ([24], "F32")}
