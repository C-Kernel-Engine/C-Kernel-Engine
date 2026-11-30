"""Compose the released BF16 layer-zero prefill attention context."""

from version.v8.decision.build_inkling_decision_bf16_kv import build_circuit as kv_circuit
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_conversion
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows, *, heads=24, kv_heads=8, head_dim=128, band=1024, window=1024, **geometry):
    if type(window) is not int or not 0 <= window <= 16384:
        raise ValueError("unsupported attention window")
    graph, config, weights = kv_circuit(
        rows, heads=heads, kv_heads=kv_heads, head_dim=head_dim, band=band, **geometry,
    )
    graph["name"] = "inkling_decision_bf16_attention"
    graph["native_entry"]["function"] = "ck_inkling_decision_bf16_attention"
    output = "attention_context"
    graph["activation_buffers"][output] = {"shape": [rows, heads, head_dim]}
    graph["activation_bindings"][output] = output
    config["activation_buffer_dtypes"][output] = "bf16"
    ops = graph["block_types"]["block"]["body"]["ops"]
    kind = "gqa_relative_sink_checked"
    ops.append({
        "id": output, "op": kind, "kernel": kind + "_bf16", "returns_status": True,
        "graph_slots": {"inputs": {"query": "q_clip", "key": "k_ready", "value": "v_ready",
                                   "relative": "relative_logits", "sink": "sink"},
                        "outputs": {"output": output}},
        "params": {"T": rows, "H": heads, "KV": kv_heads, "D": head_dim, "S": rows, "B": band,
                   "call_constants": {
                       "query_elements": rows * heads * head_dim,
                       "key_elements": rows * kv_heads * head_dim,
                       "value_elements": rows * kv_heads * head_dim,
                       "relative_elements": rows * heads * band,
                       "sink_elements": rows * heads, "output_elements": rows * heads * head_dim,
                       "score_elements": rows, "staged_elements": rows * heads * head_dim,
                       "tokens": rows, "heads": heads, "kv_heads": kv_heads, "dim": head_dim,
                       "capacity": rows, "position": 0, "relative_extent": band, "window": window,
                   }},
    })
    channels, width = heads * head_dim, config["embed_dim"]
    count = rows * channels

    def buffer(name, shape, dtype):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype
        return name

    def project(name, source, inp, out, weight):
        node = projection_graph(rows, inp, out)["block_types"]["block"]["body"]["ops"][0]
        node.update(id=name, weight_refs={"weight": weight},
                    graph_slots={"inputs": {"input": source}, "outputs": {"output": buffer(name, [rows, out], "bf16")}})
        ops.append(node)
        weights[weight] = ([out, inp], "BF16")

    project("attention_gate", "normalized", width, channels, "gate_proj.weight")
    for name, source in (("context_wide", output), ("gate_wide", "attention_gate")):
        ops.append(bf16_conversion(name, source, buffer(name, [rows, channels], "fp32"), count, "fp32"))
    kind = "sigmoid_gate_rows_checked"
    ops.append({
        "id": "apply_gate", "op": kind, "kernel": kind + "_f32", "returns_status": True,
        "graph_slots": {"inputs": {"input": "context_wide", "gate": "gate_wide"},
                        "outputs": {"output": buffer("gated_wide", [rows, channels], "fp32")}},
        "params": {"N": count, "call_constants": {"input_elements": count, "gate_elements": count,
                                                 "output_elements": count, "elements": count}},
    })
    ops.append(bf16_conversion("gated_context", "gated_wide", buffer("gated_context", [rows, channels], "bf16"),
                               count, "bf16"))
    project("attention_output", "gated_context", channels, width, "out_proj.weight")
    return graph, config, weights
