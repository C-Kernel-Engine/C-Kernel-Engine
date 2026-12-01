"""Compile prepared Cosmos actions and optional vision through GEN and UniPC."""

from copy import deepcopy

from version.v8.scripts.build_cosmos_action_velocity_v8 import build_circuit as velocity_circuit
from version.v8.scripts.build_flow_unipc_v8 import build_circuit as flow_circuit


def build_circuit(layers, rows, sigmas, *, action_width=64, banks=32, vision=None, **geometry):
    graph, config, schema = velocity_circuit(layers, rows, action_width=action_width, banks=banks, vision=vision, **geometry)
    body = graph["block_types"]["block"]["body"]
    velocity_ops, body["ops"] = body["ops"], []
    count = rows * action_width
    flow = flow_circuit(count, sigmas)
    schedule_ops = flow["block_types"]["schedule"]["body"]["ops"]
    vision_flow = flow_circuit(vision[1] * vision[2], sigmas) if vision is not None else None
    if len(schedule_ops) > 8:
        raise ValueError("prepared action replay supports at most eight native updates")

    velocity_buffers = graph["activation_buffers"]
    velocity_dtypes = config["activation_buffer_dtypes"]
    shared = {name for name in velocity_buffers if (
        name in {"domains", "positions", "ranges"} or name.endswith(("prefix_key", "prefix_value"))
    )}
    if vision_flow is not None:
        shared.add("clean_vision")
    buffers = graph["activation_buffers"] = dict(flow["activation_buffers"])
    if vision_flow is not None:
        buffers.update({"vision." + name: spec for name, spec in vision_flow["activation_buffers"].items()})
        buffers["vision.initial"] = {"shape": [vision[1], vision[2]]}
        vision_ops = vision_flow["block_types"]["schedule"]["body"]["ops"]
    dtypes = config["activation_buffer_dtypes"] = {name: "fp32" for name in buffers}
    for name in shared:
        buffers[name] = velocity_buffers[name]
        dtypes[name] = velocity_dtypes[name]
    buffers["initial"] = {"shape": [rows, action_width]}

    def cast(name, source, output, kernel, elements):
        return {
            "id": name, "op": kernel, "kernel": kernel, "returns_status": True,
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": output}},
            "params": {"N": elements, "call_constants": {"count": elements}},
        }

    def vision_ref(ref):
        if ref.startswith("external:"):
            return "external:vision." + ref.removeprefix("external:")
        return "vision." + ref

    for step, solver in enumerate(schedule_ops):
        scope = f"denoise_{step}."

        def local(name):
            return name if name in shared else scope + name

        for name, spec in velocity_buffers.items():
            buffers[local(name)] = spec
            dtypes[local(name)] = velocity_dtypes[name]

        latent = solver["graph_slots"]["inputs"]["latent"]
        body["ops"].append(cast(scope + "action_cast", latent, scope + "actions", "cast_f32_bf16_checked", count))
        endogenous = {"actions"}
        if vision_flow is not None:
            vision_solver = vision_ops[step]
            vision_solver["id"] = vision_ref(vision_solver["id"])
            slots = vision_solver["graph_slots"]
            for role in ("inputs", "outputs"):
                slots[role] = {port: vision_ref(ref) for port, ref in slots[role].items()}
            vision_count = vision[1] * vision[2]
            body["ops"].append(cast(scope + "vision_cast", slots["inputs"]["latent"],
                scope + "noisy_vision_patches", "cast_f32_bf16_checked", vision_count))
            endogenous.add("noisy_vision_patches")
        for template in velocity_ops:
            op = deepcopy(template)
            op["id"] = scope + op["id"]
            slots = op["graph_slots"]
            for port, ref in slots["inputs"].items():
                bare = ref.removeprefix("external:")
                name = local(bare)
                if ref.startswith("external:") and bare not in endogenous:
                    name = "external:" + name
                slots["inputs"][port] = name
            slots["outputs"] = {port: local(ref) for port, ref in slots["outputs"].items()}
            body["ops"].append(op)

        velocity = f"step_{step}_velocity"
        body["ops"].append(cast(scope + "velocity_cast", scope + "velocity", velocity, "cast_bf16_f32_checked", count))
        solver["graph_slots"]["inputs"]["velocity"] = velocity
        body["ops"].append(solver)
        if vision_flow is not None:
            vision_velocity = f"vision.step_{step}_velocity"
            body["ops"].append(cast(scope + "vision_velocity_cast", scope + "vision_velocity",
                                    vision_velocity, "cast_bf16_f32_checked", vision_count))
            vision_solver["graph_slots"]["inputs"]["velocity"] = vision_velocity
            body["ops"].append(vision_solver)

    graph["name"] = "cosmos_joint_loop" if vision_flow is not None else "cosmos_action_loop"
    graph["native_entry"]["function"] = "ck_" + graph["name"]
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, schema
