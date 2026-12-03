"""Declare LingBot-VLA 2.0's FP32 action-expert routing."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph

EXPERT = "model.qwenvl_with_expert.qwen_expert.model.layers"


def build_circuit(rows, *, layer=0):
    if type(rows) is not int or not 1 <= rows <= 4096 or type(layer) is not int or not 0 <= layer < 36:
        raise ValueError("invalid LingBot action-router geometry")
    width, experts, top_k = 768, 32, 4
    prefix = f"{EXPERT}.{layer}.mlp"
    graph = projection_graph(rows, width, experts)
    graph["name"] = "lingbot_action_router"
    graph["native_entry"]["function"] = "ck_lingbot_action_router"
    shapes = {"hidden": [rows, width], "logits": [rows, experts],
              "indices": [rows, top_k], "route_weights": [rows, top_k]}
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    dtypes = {**dict.fromkeys(shapes, "fp32"), "indices": "i32"}

    gate = linear("logits", "external:hidden", "logits", width, experts, rows, prefix + ".gate")
    gate.update(op="linear_rows_checked_no_bias", kernel="linear_rows_checked_no_bias_f32")
    del gate["weight_refs"]["bias"], gate["params"]["call_constants"]["linear_bias_elements"]
    route = {
        "id": "routes", "op": "sigmoid_topk_router_checked",
        "kernel": "sigmoid_topk_router_weight_bias_checked_f32", "returns_status": True,
        "graph_slots": {"inputs": {"logits": "logits"},
                        "outputs": {"indices": "indices", "weights": "route_weights"}},
        "weight_refs": {"bias": prefix + ".e_score_correction_bias"},
        "params": {"R": rows, "E": experts, "K": top_k, "route_scale": 4.0, "call_constants": {
            "logits_elements": rows * experts, "bias_elements": experts, "indices_elements": rows * top_k,
            "weights_elements": rows * top_k, "rows": rows, "experts": experts, "top_k": top_k,
        }},
    }
    graph["block_types"]["block"]["body"]["ops"] = [gate, route]
    config = dict(num_layers=1, embed_dim=width, num_heads=1, num_kv_heads=1, head_dim=width,
                  intermediate_size=experts, context_length=rows, max_seq_len=rows,
                  activation_buffer_dtypes=dtypes)
    schema = {prefix + ".gate.weight": ([experts, width], "F32"),
              prefix + ".e_score_correction_bias": ([experts], "F32")}
    return graph, config, schema
