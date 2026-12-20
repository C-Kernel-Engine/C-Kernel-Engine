"""Connect the released layer-zero BF16 expert inputs to the FP32 router."""

from math import isfinite

from version.v8.decision.build_inkling_decision_bf16_expert_ingress import build_circuit as ingress
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_conversion
from version.v8.scripts.checked_circuit_authoring_v8 import linear


def build_circuit(rows, *, experts=128, top_k=8, route_scale=8.0, **geometry):
    if type(experts) is not int or type(top_k) is not int or not 1 <= top_k <= experts <= 1024:
        raise ValueError("invalid router dimensions")
    if not isfinite(route_scale) or route_scale <= 0:
        raise ValueError("invalid router scale")

    graph, config, weights = ingress(rows, **geometry)
    graph["name"] = "inkling_decision_bf16_expert_router"
    graph["native_entry"]["function"] = "ck_inkling_decision_bf16_expert_router"
    width = config["embed_dim"]
    ops = graph["block_types"]["block"]["body"]["ops"]

    for name, channels, dtype in (
        ("router_input", width, "fp32"),
        ("router_logits", experts, "fp32"),
        ("expert_ids", top_k, "i32"),
        ("route_weights", top_k, "fp32"),
    ):
        graph["activation_buffers"][name] = {"shape": [rows, channels]}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype

    ops.append(bf16_conversion("router_input", "expert_input", "router_input", rows * width, "fp32"))
    project = linear("router_logits", "router_input", "router_logits", width, experts, rows, "router")
    project.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
                   weight_refs={"weight": "router.weight"})
    del project["params"]["call_constants"]["linear_bias_elements"]
    ops.append(project)
    weights["router.weight"] = ([experts, width], "F32")
    weights["router.bias"] = ([experts], "F32")

    ops.append({
        "id": "select_experts", "op": "sigmoid_topk_router_checked",
        "kernel": "sigmoid_topk_router_weight_bias_checked_f32", "returns_status": True,
        "weight_refs": {"bias": "router.bias"},
        "graph_slots": {"inputs": {"logits": "router_logits"},
                        "outputs": {"indices": "expert_ids", "weights": "route_weights"}},
        "params": {"R": rows, "E": experts, "K": top_k, "route_scale": route_scale, "call_constants": {
            "logits_elements": rows * experts, "bias_elements": experts,
            "indices_elements": rows * top_k, "weights_elements": rows * top_k,
            "rows": rows, "experts": experts, "top_k": top_k,
        }},
    })
    return graph, config, weights
