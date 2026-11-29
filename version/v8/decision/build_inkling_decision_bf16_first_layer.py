"""Compose the first released BF16 attention and routed expert layer."""

from math import isfinite

from version.v8.decision.build_inkling_decision_bf16_expert_ingress import causal_residual
from version.v8.decision.build_inkling_decision_bf16_expert_router import build_circuit as router
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_conversion


def build_circuit(rows, *, taps=4, experts=128, top_k=8, inner=1152, gate_cap=4.0, up_cap=25.0, **geometry):
    if type(inner) is not int or not 1 <= inner <= 8192:
        raise ValueError("unsupported expert width")
    if not all(isfinite(cap) and cap > 0 for cap in (gate_cap, up_cap)):
        raise ValueError("invalid expert softcap")
    graph, config, weights = router(rows, taps=taps, experts=experts, top_k=top_k, **geometry)
    graph["name"] = "inkling_decision_bf16_first_layer"
    graph["native_entry"]["function"] = "ck_inkling_decision_bf16_first_layer"
    width = config["embed_dim"]
    count = rows * width
    ops = graph["block_types"]["block"]["body"]["ops"]

    for name, shape, dtype in (
        ("expert_output", [rows, top_k, width], "bf16"),
        ("expert_mixture", [rows, width], "bf16"),
        ("mixture_wide", [rows, width], "fp32"),
        ("mlp_history", [taps - 1, width], "fp32"),
        ("mlp_conv_wide", [rows, width], "fp32"),
        ("mlp_conv", [rows, width], "bf16"),
        ("mlp_residual", [rows, width], "fp32"),
        ("first_layer_output_wide", [rows, width], "fp32"),
        ("first_layer_output", [rows, width], "bf16"),
    ):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype
    graph["activation_buffers"]["mlp_history"]["lifetime"] = "sequence"

    weights["experts.gate_up"] = ([experts, 2 * inner, width], "BF16")
    weights["experts.down"] = ([experts, width, inner], "BF16")
    weights["mlp_sconv.weight"] = ([width, taps], "F32")
    kind = "routed_softcapped_experts_checked"
    ops.append({
        "id": "run_experts", "op": kind, "kernel": kind + "_bf16", "returns_status": True,
        "weight_refs": {"gate_up": "experts.gate_up", "down": "experts.down"},
        "graph_slots": {"inputs": {"input": "expert_input", "ids": "expert_ids", "scores": "route_weights"},
                        "outputs": {"out": "expert_mixture", "routes": "expert_output"}},
        "params": {"R": rows, "H": width, "I": inner, "E": experts, "K": top_k,
                   "gate_cap": gate_cap, "up_cap": up_cap, "call_constants": {
                       "rows": rows, "width": width, "inner": inner, "experts": experts, "top_k": top_k,
                       "hidden_elements": count, "selected_elements": rows * top_k,
                       "route_elements": count * top_k, "gate_elements": experts * 2 * inner * width,
                       "down_elements": experts * inner * width,
                   }},
    })
    ops.extend((
        bf16_conversion("mixture_wide", "expert_mixture", "mixture_wide", count, "fp32"),
        causal_residual("mixture_wide", "external:mlp_history", "mlp_conv_wide", "mlp_sconv.weight", rows, width, taps),
        bf16_conversion("mlp_conv", "mlp_conv_wide", "mlp_conv", count, "bf16"),
        bf16_conversion("mlp_residual", "mlp_conv", "mlp_residual", count, "fp32"),
        {
            "id": "first_layer_output_wide", "op": "add_rows_checked", "kernel": "add_rows_checked_f32",
            "returns_status": True,
            "graph_slots": {"inputs": {"left": "attention_residual", "right": "mlp_residual"},
                            "outputs": {"output": "first_layer_output_wide"}},
            "params": {"N": count, "call_constants": {
                "left_elements": count, "right_elements": count, "output_elements": count, "elements": count,
            }},
        },
        bf16_conversion("first_layer_output", "first_layer_output_wide", "first_layer_output", count, "bf16"),
    ))
    return graph, config, weights
