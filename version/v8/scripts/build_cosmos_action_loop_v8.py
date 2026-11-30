"""Compile a prepared Cosmos action request through the generator and flow sampler."""

from copy import deepcopy

from version.v8.scripts.build_cosmos_action_velocity_v8 import build_circuit as velocity_circuit
from version.v8.scripts.build_flow_unipc_v8 import build_circuit as flow_circuit


def build_circuit(layers, rows, sigmas, *, action_width=64, banks=32, **geometry):
    graph, config, schema = velocity_circuit(layers, rows, action_width=action_width, banks=banks, **geometry)
    body = graph["block_types"]["block"]["body"]
    velocity_ops, body["ops"] = body["ops"], []
    count = rows * action_width
    flow = flow_circuit(count, sigmas)
    schedule_ops = flow["block_types"]["schedule"]["body"]["ops"]
    if len(schedule_ops) > 8:
        raise ValueError("prepared action replay supports at most eight native updates")

    velocity_buffers = graph["activation_buffers"]
    velocity_dtypes = config["activation_buffer_dtypes"]
    shared = {name for name in velocity_buffers if (
        name in {"domains", "positions", "ranges"} or name.endswith(("prefix_key", "prefix_value"))
    )}
    buffers = graph["activation_buffers"] = dict(flow["activation_buffers"])
    dtypes = config["activation_buffer_dtypes"] = {name: "fp32" for name in buffers}
    for name in shared:
        buffers[name] = velocity_buffers[name]
        dtypes[name] = velocity_dtypes[name]
    buffers["initial"] = {"shape": [rows, action_width]}

    def cast(name, source, output, kernel):
        return {
            "id": name, "op": kernel, "kernel": kernel, "returns_status": True,
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": output}},
            "params": {"N": count, "call_constants": {"count": count}},
        }

    for step, solver in enumerate(schedule_ops):
        scope = f"denoise_{step}."

        def local(name):
            return name if name in shared else scope + name

        for name, spec in velocity_buffers.items():
            buffers[local(name)] = spec
            dtypes[local(name)] = velocity_dtypes[name]

        latent = solver["graph_slots"]["inputs"]["latent"]
        body["ops"].append(cast(scope + "action_cast", latent, scope + "actions", "cast_f32_bf16_checked"))
        for template in velocity_ops:
            op = deepcopy(template)
            op["id"] = scope + op["id"]
            slots = op["graph_slots"]
            for port, ref in slots["inputs"].items():
                bare = ref.removeprefix("external:")
                name = local(bare)
                if ref.startswith("external:") and bare != "actions":
                    name = "external:" + name
                slots["inputs"][port] = name
            slots["outputs"] = {port: local(ref) for port, ref in slots["outputs"].items()}
            body["ops"].append(op)

        velocity = f"step_{step}_velocity"
        body["ops"].append(cast(scope + "velocity_cast", scope + "velocity", velocity, "cast_bf16_f32_checked"))
        solver["graph_slots"]["inputs"]["velocity"] = velocity
        body["ops"].append(solver)

    graph["name"] = "cosmos_action_loop"
    graph["native_entry"]["function"] = "ck_cosmos_action_loop"
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, schema
