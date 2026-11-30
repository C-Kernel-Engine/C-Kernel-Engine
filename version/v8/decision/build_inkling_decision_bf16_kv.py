"""Connect BF16 Inkling token ingress to causal K/V preparation."""

from math import isfinite, prod

from version.v8.decision.build_inkling_decision_bf16_relative import build_circuit as relative_circuit
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_conversion


def build_circuit(rows, *, kv_heads=8, head_dim=128, taps=4, key_clip=22.627416997969522, **geometry):
    if type(taps) is not int or not 2 <= taps <= 256 or not isfinite(key_clip) or key_clip <= 0:
        raise ValueError("unsupported causal K/V geometry")
    graph, config, weights = relative_circuit(rows, kv_heads=kv_heads, head_dim=head_dim, **geometry)
    graph["name"] = "inkling_decision_bf16_kv"
    graph["native_entry"]["function"] = "ck_inkling_decision_bf16_kv"
    buffers = graph["activation_buffers"]
    dtypes = config["activation_buffer_dtypes"]
    ops = graph["block_types"]["block"]["body"]["ops"]
    channels = kv_heads * head_dim
    count = rows * channels

    def buffer(name, shape, dtype, *, resident=False):
        buffers[name] = {"shape": shape}
        if resident:
            buffers[name]["lifetime"] = "sequence"
        graph["activation_bindings"][name] = name
        dtypes[name] = dtype
        return name

    def convert(name, source, shape, dtype):
        ops.append(bf16_conversion(name, source, buffer(name, shape, dtype), prod(shape), dtype))
        return name

    def convolve(port):
        wide = convert(port + "_wide", port, [rows, channels], "fp32")
        history = "external:" + buffer(port + "_history", [taps - 1, channels], "fp32", resident=True)
        output = buffer(port + "_conv_fp32", [rows, channels], "fp32")
        weight = port + "_conv.weight"
        weights[weight] = ([channels, taps], "F32")
        kind = "causal_depthwise_residual_checked"
        ops.append({
            "id": output, "op": kind, "kernel": kind + "_ordered_f32", "returns_status": True,
            "graph_slots": {"inputs": {"input": wide, "history": history},
                            "outputs": {"output": output, "history": history}},
            "weight_refs": {"weight": weight},
            "params": {"T": rows, "C": channels, "K": taps, "H": taps - 1, "N": channels,
                       "call_constants": {
                           "input_elements": count, "weight_elements": channels * taps,
                           "history_elements": (taps - 1) * channels, "output_elements": count,
                           "tokens": rows, "channels": channels, "taps": taps, "history_rows": taps - 1,
                       }},
        })
        rounded = convert(port + "_conv", output, [rows, channels], "bf16")
        return convert(port + "_conv_wide", rounded, [rows, channels], "fp32")

    key, value = convolve("k"), convolve("v")
    head_shape = [kv_heads, rows, head_dim]
    cache = {f"cache_{port}": "external:" + buffer(f"{port}_normalized", head_shape, "fp32", resident=True)
             for port in ("k", "v")}
    kind = "kv_cache_l2_rms_append_checked"
    ops.append({
        "id": "prepare_kv", "op": kind, "kernel": kind + "_f32", "returns_status": True,
        "graph_slots": {"inputs": {"k": key, "v": value, **cache}, "outputs": cache},
        "params": {"T": rows, "KV": kv_heads, "D": head_dim, "S": rows, "key_clip": key_clip, "epsilon": 1e-6,
                   "call_constants": {
                       "key_elements": count, "value_elements": count, "k_cache_elements": count,
                       "v_cache_elements": count, "tokens": rows, "heads": kv_heads, "dim": head_dim,
                       "capacity": rows, "position": 0,
                   }},
    })
    for port in ("k", "v"):
        convert(port + "_ready", cache["cache_" + port], head_shape, "bf16")
    return graph, config, weights
