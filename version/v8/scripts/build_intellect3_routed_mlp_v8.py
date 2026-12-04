"""Compose the routed and shared SwiGLU branches of INTELLECT-3 GGUF block 1."""

from version.v8.scripts.build_intellect3_router_v8 import build_circuit as build_router
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_Q3_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, ggml_row_bytes,
)

ROUTED_PROVIDER = "routed_swiglu_experts_checked_q3_k_q5_1"


def connect_mlp(graph, config, weights, inner, slots):
    """Connect the checked mixed expert bank to a single-group sigmoid router."""
    rows, width = graph["activation_buffers"]["hidden"]["shape"]
    experts = graph["activation_buffers"]["logits"]["shape"][-1]
    top_k = graph["activation_buffers"]["indices"]["shape"][-1]
    if type(slots) is not int or not top_k <= slots <= experts:
        raise ValueError("expert bank must hold at least top_k and at most experts")
    ops = graph["block_types"]["block"]["body"]["ops"]

    def add_buffer(name, shape, dtype="fp32"):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype

    gate_bytes = slots * inner * ggml_row_bytes(GGML_TYPE_Q3_K, width)
    down_bytes = slots * width * ggml_row_bytes(GGML_TYPE_Q5_1, inner)
    routes = rows * top_k
    elements = rows * width
    work = (routes + rows) * width + max(rows, top_k if rows == 1 else 1) * 3 * inner
    add_buffer("expert_slots", [experts], "i32")
    add_buffer("expert_output", [routes, width])
    add_buffer("routed", [rows, width])
    routed = {role: f"blk.1.ffn_{role}_exps.weight" for role in ("gate", "up", "down")}
    for role, name in routed.items():
        weights[name] = (([slots, width, inner], "Q5_1") if role == "down"
                         else ([slots, inner, width], "Q3_K"))
    ops.append({
        "id": "routed", "op": "routed_swiglu_experts_checked", "kernel": ROUTED_PROVIDER,
        "returns_status": True,
        "graph_slots": {"inputs": {"hidden": "external:hidden", "ids": "indices",
                                   "route_weights": "route_weights", "expert_slots": "external:expert_slots"},
                        "outputs": {"expert_output": "expert_output", "output": "routed"}},
        "weight_refs": routed,
        "params": {"R": rows, "H": width, "I": inner, "E": experts, "S": slots, "K": top_k,
                   "P": routes, "W": work, "call_constants": {
                       "rows": rows, "hidden_dim": width, "inner": inner, "experts": experts,
                       "slots": slots, "top_k": top_k, "matrix_bytes": gate_bytes,
                       "down_matrix_bytes": down_bytes, "hidden_elements": elements,
                       "id_elements": routes, "route_elements": routes, "expert_slot_elements": experts,
                       "expert_output_elements": routes * width, "output_capacity": elements,
                       "work_elements": work,
                   }},
    })

    def shared_linear(role, source, columns, channels):
        name = f"shared_{role}"
        weight = f"blk.1.ffn_{role}_shexp.weight"
        weights[weight] = ([channels, columns], "Q8_0")
        add_buffer(name, [rows, channels])
        ops.append({
            "id": name, "op": "linear_rows_q8_0_checked", "kernel": "linear_rows_q8_0_checked_f32",
            "returns_status": True, "weight_refs": {"weight": weight},
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
            "params": {"M": rows, "K": columns, "N": channels, "call_constants": {
                "input_elements": rows * columns,
                "weight_bytes": channels * ggml_row_bytes(GGML_TYPE_Q8_0, columns),
                "output_elements": rows * channels, "rows": rows, "width": columns, "channels": channels,
            }},
        })

    shared_linear("gate", "external:hidden", width, inner)
    shared_linear("up", "external:hidden", width, inner)
    add_buffer("shared_activation", [rows, inner])
    ops.append({
        "id": "shared_activation", "op": "silu_mul_rows_checked", "kernel": "silu_mul_rows_checked_f32",
        "returns_status": True,
        "graph_slots": {"inputs": {"gate": "shared_gate", "up": "shared_up"},
                        "outputs": {"output": "shared_activation"}},
        "params": {"N": rows * inner, "call_constants": dict.fromkeys(
            ("gate_elements", "up_elements", "output_elements", "elements"), rows * inner)},
    })
    shared_linear("down", "shared_activation", inner, width)
    add_buffer("output", [rows, width])
    ops.append({
        "id": "output", "op": "add_rows_checked", "kernel": "add_rows_checked_f32", "returns_status": True,
        "graph_slots": {"inputs": {"left": "routed", "right": "shared_down"}, "outputs": {"output": "output"}},
        "params": {"N": elements, "call_constants": dict.fromkeys(
            ("left_elements", "right_elements", "output_elements", "elements"), elements)},
    })
    graph.update(name="intellect3_routed_mlp")
    graph["native_entry"]["function"] = "ck_intellect3_routed_mlp"
    return graph, config, weights


def build_circuit(rows, *, slots=128):
    return connect_mlp(*build_router(rows), 1408, slots)
