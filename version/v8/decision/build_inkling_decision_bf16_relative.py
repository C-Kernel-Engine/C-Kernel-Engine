"""Connect BF16 token ingress to query clipping and the relative score bank."""

from math import isfinite, prod

from version.v8.decision.build_inkling_decision_bf16_ingress import build_circuit as ingress
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows, *, heads=24, kv_heads=8, head_dim=128, relative_dim=16, band=1024,
                  query_clip=22.627416997969522, relative_clip=8.0, **geometry):
    if any(type(value) is not int or value < 1 for value in (heads, kv_heads, head_dim, relative_dim, band)):
        raise ValueError("attention dimensions must be positive integers")
    if heads % kv_heads or band > 16384 or not all(isfinite(cap) and cap > 0 for cap in (query_clip, relative_clip)):
        raise ValueError("unsupported relative attention geometry")
    graph, config, weights = ingress(
        rows, heads=heads, q_width=heads * head_dim, kv_width=kv_heads * head_dim,
        relative_width=heads * relative_dim, **geometry,
    )
    graph["name"] = "inkling_decision_bf16_relative"
    graph["native_entry"]["function"] = "ck_inkling_decision_bf16_relative"
    buffers = graph["activation_buffers"]
    dtypes = config["activation_buffer_dtypes"]
    ops = graph["block_types"]["block"]["body"]["ops"]

    def buffer(name, shape, dtype):
        buffers[name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        dtypes[name] = dtype
        return name

    def convert(name, source, shape, dtype):
        kind = "widen_bf16_checked" if dtype == "fp32" else "narrow_f32_bf16_checked"
        elements = prod(shape)
        ops.append({
            "id": name, "op": kind, "kernel": kind, "returns_status": True,
            "graph_slots": {"inputs": {"input": source}, "outputs": {"out": buffer(name, shape, dtype)}},
            "params": {"N": elements, "call_constants": {"elements": elements}},
        })
        return name

    def clip(source, dim, cap, output_shape):
        prefix = source + "_clip"
        channels = heads * dim
        wide = convert(prefix + "_wide", source, [rows, heads, dim], "fp32")
        scaled = buffer(prefix + "_scaled", [rows, heads, dim], "fp32")
        scale = prefix + ".weight"
        weights[scale] = ([heads, dim], "F32")
        kind = "scaled_head_l2_clip_checked"
        ops.append({
            "id": scaled, "op": kind, "kernel": kind + "_f32", "returns_status": True,
            "weight_refs": {"gamma": scale},
            "graph_slots": {"inputs": {"input": wide}, "outputs": {"output": scaled}},
            "params": {"R": rows, "C": channels, "H": heads, "D": dim, "cap": cap, "epsilon": 1e-6,
                       "call_constants": {"rows": rows, "channels": channels, "heads": heads, "dim": dim,
                                          "input_elements": rows * channels, "output_elements": rows * channels,
                                          "gamma_elements": channels}},
        })
        return convert(prefix, scaled, output_shape, "bf16")

    clip("q", head_dim, query_clip, [rows, heads, head_dim])
    relative = clip("relative", relative_dim, relative_clip, [rows * heads, relative_dim])
    output = buffer("relative_logits", [rows, heads, band], "bf16")
    projection = projection_graph(rows * heads, relative_dim, band)["block_types"]["block"]["body"]["ops"][0]
    projection.update(id=output, weight_refs={"weight": "relative_bank.weight"},
                      graph_slots={"inputs": {"input": relative}, "outputs": {"output": output}})
    ops.append(projection)
    weights["relative_bank.weight"] = ([band, relative_dim], "BF16")
    return graph, config, weights
