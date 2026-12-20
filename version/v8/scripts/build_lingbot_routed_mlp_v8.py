"""Connect the RoboTwin action expert's sparse and shared FP32 MLP paths."""

from version.v8.scripts.build_lingbot_action_router_v8 import EXPERT, build_circuit as router
from version.v8.scripts.checked_circuit_authoring_v8 import linear


def build_circuit(rows, *, layer=0):
    graph, config, weights = router(rows, layer=layer)
    hidden, experts, top_k, inner, shared = 768, 32, 4, 512, 704
    ops = graph["block_types"]["block"]["body"]["ops"]
    stem = f"{EXPERT}.{layer}.mlp."

    def add_buffer(name, shape, dtype="fp32"):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype

    for name, shape, dtype in (
        ("expert_slots", [experts], "i32"), ("expert_output", [rows * top_k, hidden], "fp32"),
        ("mixture", [rows, hidden], "fp32"),
    ):
        add_buffer(name, shape, dtype)
    for role in ("gate", "up", "down"):
        dims = [experts, hidden, inner] if role == "down" else [experts, inner, hidden]
        weights[f"{stem}experts.{role}_proj"] = (dims, "F32")
    work = rows * (top_k + 1) * hidden + rows * 3 * inner
    ops.append({
        "id": "mixture", "op": "routed_swiglu_experts_checked",
        "kernel": "routed_swiglu_experts_checked_f32", "returns_status": True,
        "graph_slots": {
            "inputs": {"hidden": "external:hidden", "ids": "indices", "route_weights": "route_weights",
                       "expert_slots": "external:expert_slots"},
            "outputs": {"expert_output": "expert_output", "output": "mixture"},
        },
        "weight_refs": {role: f"{stem}experts.{role}_proj" for role in ("gate", "up", "down")},
        "params": {"R": rows, "H": hidden, "I": inner, "E": experts, "S": experts, "K": top_k,
                   "P": rows * top_k, "W": work, "call_constants": {
                       "rows": rows, "hidden_dim": hidden, "inner": inner, "experts": experts,
                       "slots": experts, "top_k": top_k, "matrix_bytes": 4 * experts * inner * hidden,
                       "hidden_elements": rows * hidden, "id_elements": rows * top_k,
                       "route_elements": rows * top_k, "expert_slot_elements": experts,
                       "expert_output_elements": rows * top_k * hidden,
                       "output_capacity": rows * hidden, "work_elements": work,
                   }},
    })

    def project(role, source, columns, channels):
        name = "shared_" + role
        prefix = f"{stem}shared_expert.{role}_proj"
        weights[prefix + ".weight"] = ([channels, columns], "F32")
        add_buffer(name, [rows, channels])
        op = linear(name, source, name, columns, channels, rows, prefix)
        op.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
        del op["weight_refs"]["bias"], op["params"]["call_constants"]["linear_bias_elements"]
        ops.append(op)

    for role in ("gate", "up"):
        project(role, "external:hidden", hidden, shared)
    add_buffer("shared_activation", [rows, shared])
    ops.append({
        "id": "shared_activation", "op": "silu_mul_rows_checked", "kernel": "silu_mul_rows_checked_f32",
        "returns_status": True,
        "graph_slots": {"inputs": {"gate": "shared_gate", "up": "shared_up"},
                        "outputs": {"output": "shared_activation"}},
        "params": {"N": rows * shared, "call_constants": dict.fromkeys(
            ("gate_elements", "up_elements", "output_elements", "elements"), rows * shared)},
    })
    project("down", "shared_activation", shared, hidden)
    add_buffer("output", [rows, hidden])
    ops.append({
        "id": "output", "op": "add_rows_checked", "kernel": "add_rows_checked_f32",
        "returns_status": True,
        "graph_slots": {"inputs": {"left": "mixture", "right": "shared_down"}, "outputs": {"output": "output"}},
        "params": {"N": rows * hidden, "call_constants": dict.fromkeys(
            ("left_elements", "right_elements", "output_elements", "elements"), rows * hidden)},
    })
    graph["name"] = "lingbot_action_routed_mlp"
    graph["native_entry"]["function"] = "ck_lingbot_action_routed_mlp"
    return graph, config, weights
