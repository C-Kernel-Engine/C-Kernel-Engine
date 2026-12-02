"""Compile prepared Cosmos actions and optional vision through GEN and UniPC."""

from copy import deepcopy

from version.v8.scripts.checked_circuit_authoring_v8 import concat_bf16, slice_bf16
from version.v8.scripts.build_cosmos_action_velocity_v8 import build_circuit as velocity_circuit
from version.v8.scripts.build_flow_unipc_v8 import build_circuit as flow_circuit


def build_circuit(layers, rows, sigmas, *, action_width=64, banks=32, vision=None, unconditional_prefix_rows=None, raw_action_width=None, guidance_steps=None, conditioned_action_rows=0, **geometry):
    if (type(rows) is not int or type(conditioned_action_rows) is not int
            or not 0 <= conditioned_action_rows < rows):
        raise ValueError("conditioned action rows must leave a nonempty noisy suffix")
    noisy_rows = rows - conditioned_action_rows
    if raw_action_width is not None and (
            type(raw_action_width) is not int or not 1 <= raw_action_width <= action_width):
        raise ValueError("raw action width exceeds the declared model width")
    narrow_actions = raw_action_width is not None and raw_action_width != action_width
    graph, config, schema = velocity_circuit(layers, rows, action_width=action_width, banks=banks, vision=vision, **geometry)
    unconditional = None
    if unconditional_prefix_rows is not None:
        if type(unconditional_prefix_rows) is not int or unconditional_prefix_rows < 1:
            raise ValueError("unconditional prefix must have a positive row count")
        unconditional, uncond_config, uncond_schema = velocity_circuit(
            layers, rows, action_width=action_width, banks=banks, vision=vision,
            **{**geometry, "prefix_rows": unconditional_prefix_rows},
        )
        if schema != uncond_schema:
            raise ValueError("guidance passes must share one parameter schema")
    body = graph["block_types"]["block"]["body"]
    velocity_ops, body["ops"] = body["ops"], []
    count = noisy_rows * action_width
    flow = flow_circuit(count, sigmas)
    schedule_ops = flow["block_types"]["schedule"]["body"]["ops"]
    vision_flow = flow_circuit(vision[1] * vision[2], sigmas) if vision is not None else None
    if len(schedule_ops) > 8:
        raise ValueError("prepared action replay supports at most eight native updates")

    if guidance_steps is not None and (
            unconditional is None or not guidance_steps
            or any(type(step) is not int or not 0 <= step < len(schedule_ops) for step in guidance_steps)):
        raise ValueError("guidance steps require an unconditional prefix and valid sampler step IDs")
    guided_steps = frozenset(range(len(schedule_ops)) if guidance_steps is None else guidance_steps)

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
    for name in sorted(shared):
        buffers[name] = velocity_buffers[name]
        dtypes[name] = velocity_dtypes[name]
    if unconditional is not None:
        buffers["guidance_scale"] = {"shape": [1]}
        dtypes["guidance_scale"] = "fp32"
    buffers["initial"] = {"shape": [noisy_rows, action_width]}

    def action_prefix(source, output, input_width, output_width, rows=noisy_rows):
        buffers[output] = {"shape": [rows, output_width]}
        dtypes[output] = "fp32"
        provider = "row_prefix_f32_checked"
        return {
            "id": output, "op": provider, "kernel": provider, "returns_status": True,
            "graph_slots": {"inputs": {"input": source}, "outputs": {"out": output}},
            "params": {"M": rows, "K": input_width, "N": output_width, "call_constants": {
                "input_elements": rows * input_width, "output_elements": rows * output_width,
                "rows": rows, "input_width": input_width, "output_width": output_width,
                "prefix_width": raw_action_width,
            }},
        }

    if narrow_actions:
        buffers["initial"] = {"shape": [noisy_rows, raw_action_width]}
        body["ops"].append(action_prefix("external:initial", "initial_padded", raw_action_width, action_width))

    def cast(name, source, output, kernel, elements):
        return {
            "id": name, "op": kernel, "kernel": kernel, "returns_status": True,
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": output}},
            "params": {"N": elements, "call_constants": {"count": elements}},
        }

    state_count = conditioned_action_rows * action_width
    if conditioned_action_rows:
        width = raw_action_width if narrow_actions else action_width
        buffers["action_state"] = {"shape": [conditioned_action_rows, width]}
        dtypes["action_state"] = "fp32"
        source = "external:action_state"
        if narrow_actions:
            body["ops"].append(action_prefix(source, "state_padded", width, action_width, conditioned_action_rows))
            source = "state_padded"
        buffers["state_bf16"] = {"shape": [conditioned_action_rows, action_width]}
        dtypes["state_bf16"] = "bf16"
        body["ops"].append(cast("state_cast", source, "state_bf16", "cast_f32_bf16_checked", state_count))

    def vision_ref(ref):
        if ref.startswith("external:"):
            return "external:vision." + ref.removeprefix("external:")
        return "vision." + ref

    def bind_pass(scope, namespace, ops, specs, types, endogenous):
        def local(name):
            if name in {"domains", "clean_vision"}:
                return name
            if name in shared:
                return namespace + name
            if name in endogenous:
                return scope + name
            return scope + namespace + name

        for name, spec in specs.items():
            target = local(name)
            buffers[target] = spec
            dtypes[target] = types[name]
        for template in ops:
            op = deepcopy(template)
            op["id"] = scope + namespace + op["id"]
            slots = op["graph_slots"]
            for port, ref in slots["inputs"].items():
                bare = ref.removeprefix("external:")
                name = local(bare)
                if ref.startswith("external:") and bare not in endogenous:
                    name = "external:" + name
                slots["inputs"][port] = name
            slots["outputs"] = {port: local(ref) for port, ref in slots["outputs"].items()}
            body["ops"].append(op)

    def solver_velocity(scope, port, target, elements, guided):
        if not guided:
            return [cast(scope + port + "_cast", scope + port, target, "cast_bf16_f32_checked", elements)]
        provider = "diffusion_guidance_bf16_f32_checked"
        return [{
            "id": target, "op": provider, "kernel": provider, "returns_status": True,
            "graph_slots": {"inputs": {
                "conditional": scope + port, "unconditional": scope + "unconditional." + port,
                "scale": "external:guidance_scale",
            }, "outputs": {"output": target}},
            "params": {"N": elements, "call_constants": {"elements": elements, "scale_elements": 1}},
        }]

    for step, solver in enumerate(schedule_ops):
        scope = f"denoise_{step}."

        if narrow_actions:
            inputs = solver["graph_slots"]["inputs"]
            for port, ref in inputs.items():
                if ref == "external:initial":
                    inputs[port] = "initial_padded"
        latent = solver["graph_slots"]["inputs"]["latent"]
        actions = scope + ("noisy_actions" if conditioned_action_rows else "actions")
        body["ops"].append(cast(scope + "action_cast", latent, actions, "cast_f32_bf16_checked", count))
        if conditioned_action_rows:
            buffers[actions] = {"shape": [noisy_rows, action_width]}
            dtypes[actions] = "bf16"
            body["ops"].append(concat_bf16(scope + "actions", "state_bf16", actions, state_count, count))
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
        bind_pass(scope, "", velocity_ops, velocity_buffers, velocity_dtypes, endogenous)
        guided = unconditional is not None and step in guided_steps
        if guided:
            bind_pass(scope, "unconditional.", unconditional["block_types"]["block"]["body"]["ops"],
                      unconditional["activation_buffers"], uncond_config["activation_buffer_dtypes"], endogenous)

        velocity = f"step_{step}_velocity"
        widened = velocity
        if narrow_actions:
            widened = scope + "unmasked_velocity"
            buffers[widened] = {"shape": [rows, action_width]}
            dtypes[widened] = "fp32"
        port = "velocity"
        if conditioned_action_rows:
            port = "noisy_velocity"
            for namespace in (("", "unconditional.") if guided else ("",)):
                base = scope + namespace
                name = base + port
                buffers[name] = {"shape": [noisy_rows, action_width]}
                dtypes[name] = "bf16"
                body["ops"].append(slice_bf16(name, base + "velocity", state_count + count, state_count, count))
        body["ops"].extend(solver_velocity(scope, port, widened, count, guided))
        if narrow_actions:
            body["ops"].append(action_prefix(widened, velocity, action_width, action_width))
        solver["graph_slots"]["inputs"]["velocity"] = velocity
        if vision_flow is not None:
            vision_velocity = f"vision.step_{step}_velocity"
            body["ops"].extend(solver_velocity(scope, "vision_velocity", vision_velocity, vision_count, guided))
            vision_solver["graph_slots"]["inputs"]["velocity"] = vision_velocity
        body["ops"].append(solver)
        if vision_flow is not None:
            body["ops"].append(vision_solver)

    if narrow_actions:
        body["ops"].append(action_prefix(f"step_{len(schedule_ops) - 1}_next_latent",
                                         "action_output", action_width, raw_action_width))

    graph["name"] = "cosmos_joint_loop" if vision_flow is not None else "cosmos_action_loop"
    graph["native_entry"]["function"] = "ck_" + graph["name"]
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, schema
