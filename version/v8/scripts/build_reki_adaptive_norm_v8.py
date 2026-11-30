"""Declare the REKI action expert's mixed register/action normalization entry."""

from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


PROVIDER = "adaptive_rmsnorm_rows_bf16_checked"


def build_circuit(rows, width, register_rows, *, epsilon=1e-6):
    if (any(type(value) is not int for value in (rows, width, register_rows))
            or not 1 <= rows <= 4096 or not 1 <= width <= 4096
            or not 0 <= register_rows <= rows):
        raise ValueError("invalid adaptive RMSNorm geometry")

    graph = projection_graph(rows, width, width)
    graph["name"] = "reki_adaptive_norm"
    graph["native_entry"]["function"] = "ck_reki_adaptive_norm"
    graph["activation_buffers"].update(modulation={"shape": [3, width]}, gate={"shape": [rows, width]})
    graph["activation_bindings"].update(modulation="modulation", gate="gate")
    count = rows * width
    graph["block_types"]["block"]["body"]["ops"] = [{
        "id": "normalize",
        "op": PROVIDER,
        "kernel": PROVIDER,
        "returns_status": True,
        "graph_slots": {
            "inputs": {"input": "external:input", "modulation": "external:modulation"},
            "outputs": {"output": "output", "gate": "gate"},
        },
        "weight_refs": {"register_weight": "register_weight"},
        "params": {
            "M": rows, "K": width, "epsilon": epsilon,
            "call_constants": {
                "input_elements": count, "modulation_elements": 3 * width,
                "register_weight_elements": width, "output_elements": count,
                "gate_elements": count, "work_elements": count, "rows": rows,
                "width": width, "register_rows": register_rows,
            },
        },
    }]
    config = {
        "num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
        "head_dim": width, "intermediate_size": width, "context_length": rows,
        "max_seq_len": rows,
        "activation_buffer_dtypes": {name: "bf16" for name in graph["activation_buffers"]},
    }
    return graph, config, {"register_weight": ([width], "BF16")}


def build_mlp_circuit(rows, width, register_rows, inner):
    """Connect adaptive pre-norm, SwiGLU MLP and the gated residual."""
    if type(inner) is not int or not 1 <= inner <= 16384:
        raise ValueError("invalid action-expert MLP width")
    graph, config, parameters = build_circuit(rows, width, register_rows)
    graph["name"] = "reki_action_mlp"
    graph["native_entry"]["function"] = "ck_reki_action_mlp"
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops[0]["graph_slots"]["outputs"]["output"] = "normalized"

    def bind(name, channels):
        graph["activation_buffers"][name] = {"shape": [rows, channels]}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = "bf16"

    def project(name, weight_role, source, incoming, outgoing):
        op = projection_graph(rows, incoming, outgoing)["block_types"]["block"]["body"]["ops"][0]
        weight = f"mlp.{weight_role}_proj.weight"
        op.update(id=name, weight_refs={"weight": weight}, graph_slots={
            "inputs": {"input": source}, "outputs": {"output": name},
        })
        bind(name, outgoing)
        parameters[weight] = ([outgoing, incoming], "BF16")
        ops.append(op)

    def pointwise(operation, name, inputs, channels):
        count = rows * channels
        bind(name, channels)
        ops.append({
            "id": name, "op": operation, "kernel": operation, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": {"out": name}},
            "params": {"N": count, "call_constants": {"elements": count}},
        })

    bind("normalized", width)
    project("mlp_gate", "gate", "normalized", width, inner)
    project("up", "up", "normalized", width, inner)
    pointwise("swiglu_bf16_checked", "activated", {"gate": "mlp_gate", "up": "up"}, inner)
    project("down", "down", "activated", inner, width)
    pointwise("mul_bf16_checked", "gated_down", {"left": "gate", "right": "down"}, width)
    pointwise("add_bf16_checked", "output", {"left": "external:input", "right": "gated_down"}, width)
    return graph, config, parameters
