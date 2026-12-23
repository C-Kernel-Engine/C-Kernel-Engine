"""Compose REKI's generated expert pass with its FP32 Euler action update."""

from version.v8.scripts.build_reki_action_stack_v8 import build_circuit as expert_stack
from version.v8.scripts.build_reki_adaptive_norm_v8 import build_circuit as adaptive_norm
from version.v8.scripts.checked_circuit_authoring_v8 import execution_port, linear, linear_fp64_contract


def build_circuit(actions, *, register_rows, prior_rows, source_rows, action_width=32, valid_action_width=None, **geometry):
    if type(actions) is not int or actions < 1 or type(action_width) is not int or not 1 <= action_width <= 256:
        raise ValueError("invalid action step geometry")
    if type(register_rows) is not int or register_rows < 0:
        raise ValueError("invalid register row count")
    rows = actions + register_rows
    graph, config, weights = expert_stack(rows, register_rows, prior_rows, source_rows, **geometry)
    width, layers = geometry["width"], geometry["layers"]
    graph.setdefault("required_numerical_contracts", {})["linear_rows_checked"] = linear_fp64_contract()
    graph["name"] = "reki_flow_step"
    graph["native_entry"]["function"] = "ck_reki_flow_step"
    body = graph["block_types"]["block"]["body"]
    stack = body["ops"]
    ops = body["ops"] = []

    def buffer(name, shape, dtype="bf16"):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype

    def emit(name, op, inputs, outputs, shape, constants, *, provider=None):
        ops.append({
            "id": name, "op": op, "kernel": provider or op, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": outputs},
            "params": {**shape, "call_constants": constants},
        })

    def project(name, source, incoming, outgoing):
        buffer(name, [actions, outgoing], "fp32")
        weights[name + ".weight"] = ([outgoing, incoming], "F32")
        weights[name + ".bias"] = ([outgoing], "F32")
        ops.append(linear(name, source, name, incoming, outgoing, actions, name))

    def cast(name, op, source, dtype):
        buffer(name, [actions, width], dtype)
        count = actions * width
        emit(name, op, {"input": source}, {"out": name}, {"N": count}, {"elements": count})

    buffer("latent", [actions, action_width], "fp32")
    buffer("dt", [1], "fp32")
    latent = "external:latent"
    if valid_action_width is not None:
        if type(valid_action_width) is not int or not 1 <= valid_action_width <= action_width:
            raise ValueError("invalid valid action width")
        if valid_action_width < action_width:
            count = actions * action_width
            buffer("masked_latent", [actions, action_width], "fp32")
            weights["action_mask"] = ([action_width], "F32")
            emit("masked_latent", "channel_scale_rows_checked", {"input": latent},
                 {"output": "masked_latent"}, {"R": actions, "C": action_width},
                 {"input_elements": count, "input_stride": action_width, "scale_elements": action_width,
                  "output_elements": count, "output_stride": action_width, "rows": actions,
                  "channels": action_width}, provider="channel_scale_rows_checked_f32")
            ops[-1]["weight_refs"] = {"scale": "action_mask"}
            latent = "masked_latent"
    project("action_in_proj", latent, action_width, width)
    cast("action_hidden", "narrow_f32_bf16_checked", "action_in_proj", "bf16")
    initial = "action_hidden"
    if register_rows:
        buffer("registers", [register_rows, width])
        left, right = register_rows * width, actions * width
        sizes = {"left": left, "right": right, "out": left + right}
        initial = "input"
        emit(initial, "concat_features_bf16_checked",
             {"left": "external:registers", "right": "action_hidden"}, {"out": initial},
             {"R": 1, "A": left, "B": right, "C": left + right},
             {"rows": 1, **{side + "_width": n for side, n in sizes.items()},
              **{side + "_elements": n for side, n in sizes.items()}})
    else:
        graph["activation_buffers"].pop("input")
        graph["activation_bindings"].pop("input")
        config["activation_buffer_dtypes"].pop("input")

    for node in stack:
        slots = node["graph_slots"]
        for key, ref in slots["inputs"].items():
            if ref == "external:input":
                slots["inputs"][key] = initial
        ops.append(node)

    result = f"layers.{layers - 1}.ff.output"
    if register_rows:
        buffer("action_rows", [actions, width])
        emit("action_rows", "slice_bf16_checked", {"input": result}, {"out": "action_rows"},
             {"N": actions * width, "S": rows * width},
             {"input_elements": rows * width, "offset": register_rows * width, "elements": actions * width})
        result = "action_rows"
    buffer("final_modulation", [3, width])
    buffer("final_hidden", [actions, width])
    buffer("final_gate", [actions, width])
    weights["norm.register_weight"] = ([width], "BF16")
    norm = adaptive_norm(actions, width, 0)[0]["block_types"]["block"]["body"]["ops"][0]
    norm.update(id="final_norm", weight_refs={"register_weight": "norm.register_weight"}, graph_slots={
        "inputs": {"input": result, "modulation": "external:final_modulation"},
        "outputs": {"output": "final_hidden", "gate": "final_gate"},
    })
    ops.append(norm)
    cast("velocity_source", "widen_bf16_checked", "final_hidden", "fp32")
    project("action_out_proj", "velocity_source", width, action_width)

    count = actions * action_width
    buffer("scaled_velocity", [actions, action_width], "fp32")
    emit("scaled_velocity", "scale_vector_checked", {"input": "action_out_proj", "gain": "external:dt"},
         {"output": "scaled_velocity"}, {"R": count, "X": count},
         {"input_elements": count, "gain_elements": 1, "output_elements": count,
          "scratch_elements": count, "rows": count}, provider="scale_vector_checked_f32")
    buffer("next_latent", [actions, action_width], "fp32")
    emit("next_latent", "add_rows_checked", {"left": latent, "right": "scaled_velocity"},
         {"output": "next_latent"}, {"N": count},
         dict.fromkeys(("left_elements", "right_elements", "output_elements", "elements"), count),
         provider="add_rows_checked_f32")

    ports = {name: execution_port(graph, name) for name in ("latent", "next_latent")}
    if register_rows:
        for layer in range(layers):
            for cache, produced in (("key", "k_norm"), ("value", "v_proj")):
                name = f"layers.{layer}.self_attn.{produced}"
                ports[f"register_{cache}_{layer}"] = execution_port(
                    graph, name, leading_slice=(0, register_rows),
                )
    graph["execution_exports"] = {
        "schema": "cke.checked.execution_exports.v1",
        "ports": ports, "entries": {"step": graph["native_entry"]["function"]},
        "properties": {"actions": actions, "action_width": action_width, "register_rows": register_rows},
    }
    return graph, config, weights
