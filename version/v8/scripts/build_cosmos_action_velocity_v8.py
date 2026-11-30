"""Connect prepared noisy action rows to their velocity readout in generated C."""

from version.v8.scripts.build_cosmos_generator_block_v8 import build_stack
from version.v8.scripts.build_indexed_action_projection_v8 import build_circuit as action_projections


def build_circuit(layers, rows, *, action_width=64, banks=32, **geometry):
    graph, config, weights = build_stack(layers, rows, **geometry)
    width = config["embed_dim"]
    action, action_config, action_weights = action_projections(rows, action_width, width, banks)

    def operation_list(circuit):
        return circuit["block_types"]["block"]["body"]["ops"]

    ops = operation_list(graph)
    ingress, modality, readout = operation_list(action)
    buffers = graph["activation_buffers"]
    dtypes = config["activation_buffer_dtypes"]
    buffers.pop("input")
    dtypes.pop("input")
    for name in ("hidden",):
        action["activation_buffers"].pop(name)
        action_config["activation_buffer_dtypes"].pop(name)
    buffers.update(action["activation_buffers"])
    dtypes.update(action_config["activation_buffer_dtypes"])
    weights.update(action_weights)

    for name in ("timestep_embedding", "conditioned_actions", "action_normalized"):
        buffers[name] = {"shape": [rows, width]}
        dtypes[name] = "bf16"
    count = rows * width
    for op in ops:
        inputs = op["graph_slots"]["inputs"]
        for port, ref in inputs.items():
            if ref == "external:input":
                inputs[port] = "conditioned_actions"

    conditioning = {
        "id": "conditioned_actions", "op": "add_bf16_checked", "kernel": "add_bf16_checked",
        "returns_status": True,
        "graph_slots": {"inputs": {"left": "action_embedding", "right": "external:timestep_embedding"},
                        "outputs": {"out": "conditioned_actions"}},
        "params": {"N": count, "call_constants": {"elements": count}},
    }
    norm = {
        "id": "action_normalized", "op": "rmsnorm_rows_bf16_checked",
        "kernel": "rmsnorm_rows_weighted_single_round_bf16_checked", "returns_status": True,
        "graph_slots": {"inputs": {"input": "output" if layers == 1 else f"layer_{layers-1}.output"},
                        "outputs": {"output": "action_normalized"}},
        "weight_refs": {"gamma": "norm_moe_gen.weight"},
        "params": {"M": rows, "K": width, "epsilon": 1e-5, "call_constants": {
            "input_elements": count, "gamma_elements": width, "output_elements": count,
            "work_elements": count + width, "rows": rows, "width": width,
        }},
    }
    weights["norm_moe_gen.weight"] = ([width], "BF16")
    readout["graph_slots"]["inputs"]["input"] = "action_normalized"
    ops[:0] = [ingress, modality, conditioning]
    ops.extend((norm, readout))
    graph["name"] = "cosmos_action_velocity"
    graph["native_entry"]["function"] = "ck_cosmos_action_velocity"
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, weights
