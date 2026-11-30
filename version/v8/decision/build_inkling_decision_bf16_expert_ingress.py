"""Connect layer-zero BF16 attention to the inputs of the routed experts."""

from version.v8.decision.build_inkling_decision_bf16_attention import build_circuit as attention
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_conversion


def causal_residual(source, history, output, weight, rows, width, taps):
    count = rows * width
    kind = "causal_depthwise_residual_checked"
    return {
        "id": output, "op": kind, "kernel": kind + "_ordered_f32", "returns_status": True,
        "graph_slots": {"inputs": {"input": source, "history": history},
                        "outputs": {"output": output, "history": history}},
        "weight_refs": {"weight": weight},
        "params": {"T": rows, "C": width, "K": taps, "H": taps - 1, "N": width, "call_constants": {
            "input_elements": count, "weight_elements": width * taps, "history_elements": (taps - 1) * width,
            "output_elements": count, "tokens": rows, "channels": width, "taps": taps,
            "history_rows": taps - 1,
        }},
    }


def build_circuit(rows, *, taps=4, **geometry):
    graph, config, weights = attention(rows, taps=taps, **geometry)
    graph["name"] = "inkling_decision_bf16_expert_ingress"
    graph["native_entry"]["function"] = "ck_inkling_decision_bf16_expert_ingress"
    width = config["embed_dim"]
    count = rows * width
    ops = graph["block_types"]["block"]["body"]["ops"]

    def buffer(name, shape, dtype, *, resident=False):
        spec = {"shape": shape}
        if resident:
            spec["lifetime"] = "sequence"
        graph["activation_buffers"][name] = spec
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype
        return name

    def convert(name, source, dtype, shape=None):
        ops.append(bf16_conversion(name, source, buffer(name, shape or [rows, width], dtype), count, dtype))
        return name

    wide = convert("attention_output_wide", "attention_output", "fp32")
    history = "external:" + buffer("attention_history", [taps - 1, width], "fp32", resident=True)
    convolved = buffer("attention_conv_wide", [rows, width], "fp32")
    weights["attn_sconv.weight"] = ([width, taps], "F32")
    ops.append(causal_residual(wide, history, convolved, "attn_sconv.weight", rows, width, taps))
    rounded = convert("attention_conv", convolved, "bf16")
    residual = convert("attention_residual", rounded, "fp32")
    block_state = convert("first_block_state", "embedded", "fp32", [rows, 1, width])
    mixed = buffer("expert_depth_mix", [rows, width], "fp32")
    weights["ffn_res_query.weight"] = ([width], "F32")
    kind = "depth_residual_mix_checked"
    ops.append({
        "id": mixed, "op": kind, "kernel": kind + "_f32", "returns_status": True,
        "graph_slots": {"inputs": {"bank": block_state, "current": residual}, "outputs": {"output": mixed}},
        "weight_refs": {"query": "ffn_res_query.weight"},
        "params": {"R": rows, "S": 1, "C": width, "epsilon": 1e-6, "call_constants": {
            "rows": rows, "states": 1, "width": width, "bank_elements": count, "current_elements": count,
            "query_elements": width, "output_elements": count,
        }},
    })
    normalized = buffer("expert_norm", [rows, width], "fp32")
    weights["ffn_norm.weight"] = ([width], "F32")
    kind = "rmsnorm_rows_checked"
    ops.append({
        "id": normalized, "op": kind, "kernel": kind + "_f32", "returns_status": True,
        "graph_slots": {"inputs": {"input": mixed}, "outputs": {"output": normalized}},
        "weight_refs": {"gamma": "ffn_norm.weight"},
        "params": {"R": rows, "C": width, "eps": 1e-6, "call_constants": {
            "rows": rows, "width": width, "gamma_elements": width, "input_stride": width,
            "output_stride": width, "input_elements": count, "output_elements": count,
        }},
    })
    convert("expert_input", normalized, "bf16")
    return graph, config, weights
