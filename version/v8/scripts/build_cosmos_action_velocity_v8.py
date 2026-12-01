"""Connect action rows and optional vision rows to generated velocity readouts."""

from version.v8.scripts.build_cosmos_generator_block_v8 import build_stack
from version.v8.scripts.build_indexed_action_projection_v8 import build_circuit as action_projections


def build_circuit(layers, rows, *, action_width=64, banks=32, vision=None, **geometry):
    if vision is not None and (len(vision) != 3 or any(type(n) is not int or n < 1 for n in vision)):
        raise ValueError("vision geometry requires clean rows, noisy rows and packed patch width")
    vision_rows = sum(vision[:2]) if vision is not None else 0
    joint_rows = rows + vision_rows
    graph, config, weights = build_stack(layers, joint_rows, **geometry)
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
                inputs[port] = "joint_input" if vision_rows else "conditioned_actions"

    conditioning = {
        "id": "conditioned_actions", "op": "add_bf16_checked", "kernel": "add_bf16_checked",
        "returns_status": True,
        "graph_slots": {"inputs": {"left": "action_embedding", "right": "external:timestep_embedding"},
                        "outputs": {"out": "conditioned_actions"}},
        "params": {"N": count, "call_constants": {"elements": count}},
    }
    stack_output = "output" if layers == 1 else f"layer_{layers-1}.output"
    norm = {
        "id": "action_normalized", "op": "rmsnorm_rows_bf16_checked",
        "kernel": "rmsnorm_rows_weighted_single_round_bf16_checked", "returns_status": True,
        "graph_slots": {"inputs": {"input": "action_output" if vision_rows else stack_output},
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
    if vision_rows:
        clean_rows, noisy_rows, patch_width = vision
        add_joint_vision(ops, buffers, dtypes, weights, width, rows, clean_rows, noisy_rows, patch_width, stack_output)
    ops.extend((norm, readout))
    graph["name"] = "cosmos_joint_velocity" if vision_rows else "cosmos_action_velocity"
    graph["native_entry"]["function"] = "ck_" + graph["name"]
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, weights


def add_joint_vision(ops, buffers, dtypes, weights, width, action_rows, clean_rows, noisy_rows, patch_width, stack_output):
    """Bind clean, noisy vision and action rows in the declared GEN sequence order."""
    vision_rows = clean_rows + noisy_rows
    total = vision_rows + action_rows

    def declare(name, shape):
        buffers[name] = {"shape": shape}
        dtypes[name] = "bf16"

    def op(kernel, output, inputs, dims, constants, *, output_slot="out", refs=None):
        operation = {
            "id": output, "op": kernel, "kernel": kernel, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": {output_slot: output}},
            "params": {**dims, "call_constants": constants},
        }
        if refs is not None:
            operation["weight_refs"] = refs
        return operation

    def project(name, source, output, input_width, output_width):
        declare(output, [noisy_rows, output_width])
        weights[f"{name}.weight"] = ([output_width, input_width], "BF16")
        weights[f"{name}.bias"] = ([output_width], "BF16")
        return op("linear_rows_bias_bf16_checked", output, {"input": source},
            {"M": noisy_rows, "K": input_width, "N": output_width}, {
                "input_elements": noisy_rows * input_width, "weight_elements": input_width * output_width,
                "bias_elements": output_width, "output_elements": noisy_rows * output_width,
                "staged_elements": noisy_rows * output_width, "rows": noisy_rows,
                "input_width": input_width, "output_width": output_width,
            }, output_slot="output", refs={"weight": f"{name}.weight", "bias": f"{name}.bias"})

    def concat(left, right, output, left_rows, right_rows):
        declare(output, [left_rows + right_rows, width])
        a, b = left_rows * width, right_rows * width
        return op("concat_features_bf16_checked", output, {"left": left, "right": right},
            {"R": 1, "A": a, "B": b, "C": a + b}, {
                "rows": 1, "left_width": a, "right_width": b, "out_width": a + b,
                "left_elements": a, "right_elements": b, "out_elements": a + b,
            })

    def slice_rows(output, start, rows):
        declare(output, [rows, width])
        return op("slice_bf16_checked", output, {"input": stack_output}, {"S": total * width, "N": rows * width},
                  {"input_elements": total * width, "offset": start * width, "elements": rows * width})

    declare("clean_vision", [clean_rows, width])
    declare("noisy_vision_patches", [noisy_rows, patch_width])
    declare("vision_timestep", [noisy_rows, width])
    declare("conditioned_vision", [noisy_rows, width])
    count = noisy_rows * width
    ops[3:3] = [
        project("proj_in", "external:noisy_vision_patches", "noisy_vision", patch_width, width),
        op("add_bf16_checked", "conditioned_vision",
           {"left": "noisy_vision", "right": "external:vision_timestep"}, {"N": count}, {"elements": count}),
        concat("external:clean_vision", "conditioned_vision", "vision_input", clean_rows, noisy_rows),
        concat("vision_input", "conditioned_actions", "joint_input", vision_rows, action_rows),
    ]
    declare("vision_normalized", [noisy_rows, width])
    ops.extend((
        slice_rows("action_output", vision_rows, action_rows),
        slice_rows("vision_output", clean_rows, noisy_rows),
        {
            "id": "vision_normalized", "op": "rmsnorm_rows_bf16_checked",
            "kernel": "rmsnorm_rows_weighted_single_round_bf16_checked", "returns_status": True,
            "graph_slots": {"inputs": {"input": "vision_output"}, "outputs": {"output": "vision_normalized"}},
            "weight_refs": {"gamma": "norm_moe_gen.weight"},
            "params": {"M": noisy_rows, "K": width, "epsilon": 1e-5, "call_constants": {
                "input_elements": count, "gamma_elements": width, "output_elements": count,
                "work_elements": count + width, "rows": noisy_rows, "width": width,
            }},
        },
        project("proj_out", "vision_normalized", "vision_velocity", width, patch_width),
    ))
