"""Compose the routed and shared SwiGLU branches of INTELLECT-3 GGUF block 1."""

from version.v8.scripts.build_intellect3_router_v8 import build_circuit as build_router
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_IQ4_NL, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, ggml_row_bytes,
)

ROUTED_GATE = {"Q3_K": GGML_TYPE_Q3_K, "Q4_K": GGML_TYPE_Q4_K}
ROUTED_DOWN = {"Q3_K": {"Q5_1": GGML_TYPE_Q5_1, "IQ4_NL": GGML_TYPE_IQ4_NL},
               "Q4_K": {"Q5_0": GGML_TYPE_Q5_0, "Q8_0": GGML_TYPE_Q8_0}}
SHARED_STORAGE = {"Q8_0": GGML_TYPE_Q8_0, "Q5_K": GGML_TYPE_Q5_K,
                  "Q5_1": GGML_TYPE_Q5_1, "Q6_K": GGML_TYPE_Q6_K}


def connect_mlp(graph, config, weights, inner, slots, *, prefix="blk.1",
                routed_gate="Q3_K", routed_down="Q5_1", shared_types=("Q8_0", "Q8_0", "Q8_0")):
    """Connect the checked mixed expert bank to a single-group sigmoid router."""
    rows, width = graph["activation_buffers"]["hidden"]["shape"]
    experts = graph["activation_buffers"]["logits"]["shape"][-1]
    top_k = graph["activation_buffers"]["indices"]["shape"][-1]
    if type(slots) is not int or not top_k <= slots <= experts:
        raise ValueError("expert bank must hold at least top_k and at most experts")
    down_types = ROUTED_DOWN.get(routed_gate, {})
    if routed_down not in down_types or len(shared_types) != 3 or any(
            dtype not in SHARED_STORAGE for dtype in shared_types):
        raise ValueError(f"{prefix}: unsupported packed expert storage {routed_gate}/{routed_down}/{shared_types}")
    ops = graph["block_types"]["block"]["body"]["ops"]

    def add_buffer(name, shape, dtype="fp32"):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype

    gate_bytes = slots * inner * ggml_row_bytes(ROUTED_GATE[routed_gate], width)
    down_bytes = slots * width * ggml_row_bytes(down_types[routed_down], inner)
    routes = rows * top_k
    elements = rows * width
    work = (routes + rows) * width + max(rows, top_k if rows == 1 else 1) * 3 * inner
    add_buffer("expert_slots", [experts], "i32")
    add_buffer("expert_output", [routes, width])
    add_buffer("routed", [rows, width])
    routed = {role: f"{prefix}.ffn_{role}_exps.weight" for role in ("gate", "up", "down")}
    for role, name in routed.items():
        weights[name] = (([slots, width, inner], routed_down) if role == "down"
                         else ([slots, inner, width], routed_gate))
    ops.append({
        "id": "routed", "op": "routed_swiglu_experts_checked",
        "kernel": f"routed_swiglu_experts_checked_{routed_gate.lower()}_{routed_down.lower()}",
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

    def shared_linear(role, source, columns, channels, dtype):
        name = f"shared_{role}"
        weight = f"{prefix}.ffn_{role}_shexp.weight"
        weights[weight] = ([channels, columns], dtype)
        op = f"linear_rows_{dtype.lower()}_checked"
        add_buffer(name, [rows, channels])
        ops.append({
            "id": name, "op": op, "kernel": op + "_f32",
            "returns_status": True, "weight_refs": {"weight": weight},
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
            "params": {"M": rows, "K": columns, "N": channels, "call_constants": {
                "input_elements": rows * columns,
                "weight_bytes": channels * ggml_row_bytes(SHARED_STORAGE[dtype], columns),
                "output_elements": rows * channels, "rows": rows, "width": columns, "channels": channels,
            }},
        })

    shared_linear("gate", "external:hidden", width, inner, shared_types[0])
    shared_linear("up", "external:hidden", width, inner, shared_types[1])
    add_buffer("shared_activation", [rows, inner])
    ops.append({
        "id": "shared_activation", "op": "silu_mul_rows_checked", "kernel": "silu_mul_rows_checked_f32",
        "returns_status": True,
        "graph_slots": {"inputs": {"gate": "shared_gate", "up": "shared_up"},
                        "outputs": {"output": "shared_activation"}},
        "params": {"N": rows * inner, "call_constants": dict.fromkeys(
            ("gate_elements", "up_elements", "output_elements", "elements"), rows * inner)},
    })
    shared_linear("down", "shared_activation", inner, width, shared_types[2])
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
