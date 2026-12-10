"""Declare FLUX 3 Action's joint UniPC replay from supplied BF16 velocities."""

from version.v8.scripts.build_flow_unipc_v8 import build_circuit as flow_circuit, fixed_schedule


def build_circuit(video_elements, action_elements, steps, shift, *, two_pass):
    """Use FP32 history and apply the publisher's BF16 guidance when both passes run."""
    if type(two_pass) is not bool:
        raise ValueError("two_pass must be selected for the whole request")
    sigmas, ticks = fixed_schedule(steps, shift)
    video = flow_circuit(video_elements, sigmas)
    action = flow_circuit(action_elements, sigmas)
    buffers = {}
    dtypes = {}
    stream_ops = []
    for name, stream, elements in (
        ("video", video, video_elements), ("action", action, action_elements),
    ):
        def label(buffer):
            return f"{name}.{buffer}"

        buffers.update({label(key): spec for key, spec in stream["activation_buffers"].items()})
        scale = label("guidance_scale")
        if two_pass:
            buffers[scale] = {"shape": [1]}
        ops = []
        solvers = stream["block_types"]["schedule"]["body"]["ops"]
        for solver in solvers:
            step = solver["id"]
            velocity = label(f"{step}_velocity")
            positive = label(f"{step}_conditional")
            buffers[positive] = {"shape": [elements]}
            dtypes[positive] = "bf16"
            if two_pass:
                negative = label(f"{step}_unconditional")
                buffers[negative] = {"shape": [elements]}
                dtypes[negative] = "bf16"
                op = "diffusion_guidance_bf16_f32_checked"
                provider = "diffusion_guidance_bf16_two_pass_checked"
                inputs = {"conditional": f"external:{positive}", "unconditional": f"external:{negative}",
                          "scale": f"external:{scale}"}
                constants = {"elements": elements, "scale_elements": 1}
            else:
                op = provider = "cast_bf16_f32_checked"
                inputs = {"input": f"external:{positive}"}
                constants = {"count": elements}
            ops.append(dict(id=label(f"{step}_guide"), op=op, kernel=provider, returns_status=True,
                            graph_slots=dict(inputs=inputs, outputs={"output": velocity}),
                            params=dict(N=elements, call_constants=constants)))
            slots = solver["graph_slots"]
            solver["id"] = label(step)
            slots["inputs"] = {
                port: (f"external:{label('initial')}" if ref == "external:initial" else label(ref))
                for port, ref in slots["inputs"].items() if port != "velocity"
            }
            slots["inputs"]["velocity"] = velocity
            slots["outputs"] = {port: label(ref) for port, ref in slots["outputs"].items()}
            ops.append(solver)
        stream_ops.append(ops)
    graph = video
    graph["name"] = "flux_action_sampler"
    graph["native_entry"]["function"] = "ck_flux_action_sampler"
    graph["activation_buffers"] = buffers
    graph["activation_buffer_dtypes"] = dtypes
    graph["block_types"]["schedule"]["body"]["ops"] = [op for pair in zip(*stream_ops, strict=True) for op in pair]
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, ticks
