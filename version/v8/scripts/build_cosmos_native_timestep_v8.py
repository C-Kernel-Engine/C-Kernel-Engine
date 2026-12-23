"""Declare the FP32 timestep MLP inside the checked BF16 action loop."""

import math

import numpy as np

from version.v8.scripts.build_cosmos_action_loop_v8 import build_circuit as action_loop
from version.v8.scripts.build_flow_unipc_v8 import fixed_schedule
from version.v8.scripts.checked_circuit_authoring_v8 import concat_bf16, linear, linear_fp64_contract, slice_bf16


PUBLISHED_TIMESTEP_WEIGHTS = {
    f"time_embedder.linear_{layer}.{kind}": f"time_embedder.linear_{layer}.{kind}"
    for layer in (1, 2) for kind in ("weight", "bias")
}


def timestep_artifact(timesteps, frequencies, learned_weights):
    """Prepare fixed schedule scalars and inverse frequencies alongside learned weights."""
    if type(frequencies) is not int or not 1 <= frequencies <= 2048:
        raise ValueError("invalid number of timestep frequencies")
    if set(learned_weights) != set(PUBLISHED_TIMESTEP_WEIGHTS):
        raise ValueError("incomplete timestep projection weights")
    return {
        **learned_weights,
        **{f"time_embedder.step_{step}": np.asarray([time], dtype=np.float32)
           for step, time in enumerate(timesteps)},
        "time_embedder.frequencies": np.exp(
            -np.float32(math.log(10000.0)) * np.arange(frequencies, dtype=np.float32) / frequencies
        ),
    }


def build_circuit(layers, rows, steps, shift, *, frequencies=128, timestep_scale=0.001, vision=None, unconditional_prefix_rows=None, guidance_interval=None, conditioned_action_rows=0, **geometry):
    if type(frequencies) is not int or not 1 <= frequencies <= 2048:
        raise ValueError("invalid number of timestep frequencies")
    if not math.isfinite(timestep_scale) or timestep_scale <= 0:
        raise ValueError("invalid timestep scale")
    sigmas, timesteps = fixed_schedule(steps, shift)
    guidance_steps = None
    if guidance_interval is not None:
        if unconditional_prefix_rows is None or len(guidance_interval) != 2 or any(
                type(n) is not int for n in guidance_interval):
            raise ValueError("guidance interval requires an unconditional prefix and two integer bounds")
        lower, upper = guidance_interval
        guidance_steps = tuple(i for i, t in enumerate(timesteps) if lower <= t <= upper)
        if not guidance_steps:
            raise ValueError("guidance interval does not contain a scheduled timestep")
    graph, config, schema = action_loop(layers, rows, sigmas, vision=vision,
                                        unconditional_prefix_rows=unconditional_prefix_rows,
                                        guidance_steps=guidance_steps, conditioned_action_rows=conditioned_action_rows,
                                        **geometry)
    width = config["embed_dim"]
    schema["time_embedder.frequencies"] = ([frequencies], "F32")
    for layer, inp in ((1, 2 * frequencies), (2, width)):
        schema[f"time_embedder.linear_{layer}.weight"] = ([width, inp], "F32")
        schema[f"time_embedder.linear_{layer}.bias"] = ([width], "F32")

    body = graph["block_types"]["block"]["body"]
    ops = body["ops"]
    dtypes = config["activation_buffer_dtypes"]
    buffers = graph["activation_buffers"]

    def add_buffer(name, channels, dtype="fp32"):
        buffers[name] = {"shape": [1, channels]}
        dtypes[name] = dtype

    for step, _ in enumerate(timesteps):
        scope = f"denoise_{step}."
        table_prefix = scope + "time_"
        position = f"time_embedder.step_{step}"
        schema[position] = ([1], "F32")
        sine, cosine, feature = (table_prefix + name for name in ("sin", "cos", "feature"))
        projected, activated, embedding = (table_prefix + name for name in ("projected", "silu", "fp32"))
        narrowed = scope + "timestep_embedding"
        for name, channels in ((sine, frequencies), (cosine, frequencies), (feature, 2 * frequencies),
                               (projected, width), (activated, width), (embedding, width)):
            add_buffer(name, channels)
        add_buffer(narrowed, width, "bf16")
        sine_op = {
            "id": table_prefix + "tables", "op": "sinusoidal_constant_tables_checked",
            "kernel": "sinusoidal_constant_tables_f32_checked", "returns_status": True,
            "graph_slots": {"inputs": {}, "outputs": {"sine": sine, "cosine": cosine}},
            "weight_refs": {"positions": position, "frequencies": "time_embedder.frequencies"},
            "params": {"R": 1, "C": frequencies, "scale": timestep_scale, "call_constants": {
                "sinusoid_position_elements": 1, "sinusoid_frequency_elements": frequencies,
                "sinusoid_sine_elements": frequencies, "sinusoid_cosine_elements": frequencies,
                "sinusoid_rows": 1, "sinusoid_columns": frequencies,
            }},
        }
        concat = {
            "id": feature, "op": "concat_feature_rows_checked", "kernel": "concat_feature_rows_checked_f32",
            "returns_status": True,
            "graph_slots": {"inputs": {"left": cosine, "right": sine}, "outputs": {"output": feature}},
            "params": {"R": 1, "L": frequencies, "C": frequencies, "J": 2 * frequencies, "call_constants": {
                "left_elements": frequencies, "right_elements": frequencies, "output_elements": 2 * frequencies,
                "rows": 1, "left_width": frequencies, "right_width": frequencies, "width": 2 * frequencies,
            }},
        }
        silu = {
            "id": activated, "op": "silu_strided_checked", "kernel": "silu_strided_f32_checked",
            "returns_status": True,
            "graph_slots": {"inputs": {"input": projected}, "outputs": {"output": activated}},
            "params": {"R": 1, "C": width, "call_constants": {
                "silu_input_elements": width, "silu_input_stride": width, "silu_output_elements": width,
                "silu_output_stride": width, "silu_rows": 1, "silu_columns": width,
            }},
        }
        cast = {
            "id": narrowed, "op": "cast_f32_bf16_checked", "kernel": "cast_f32_bf16_checked",
            "returns_status": True,
            "graph_slots": {"inputs": {"input": embedding}, "outputs": {"output": narrowed}},
            "params": {"N": width, "call_constants": {"count": width}},
        }
        index = next(i for i, op in enumerate(ops) if op["id"] == scope + "conditioned_actions")
        targets = [("conditioned_actions", "action_embedding", rows)]
        if vision is not None:
            targets.append(("conditioned_vision", "noisy_vision", vision[1]))
            del buffers[scope + "vision_timestep"], dtypes[scope + "vision_timestep"]
        guided = unconditional_prefix_rows is not None and (guidance_steps is None or step in guidance_steps)
        namespaces = ("", "unconditional.") if guided else ("",)
        for namespace in namespaces:
            target_scope = scope + namespace
            if namespace:
                del buffers[target_scope + "timestep_embedding"], dtypes[target_scope + "timestep_embedding"]
                if vision is not None:
                    del buffers[target_scope + "vision_timestep"], dtypes[target_scope + "vision_timestep"]
            for name, source, target_rows in targets:
                add = next(op for op in ops[index:] if op["id"] == target_scope + name)
                input_name = target_scope + source
                output_name = target_scope + name
                if conditioned_action_rows and name == "conditioned_actions":
                    state = target_scope + "state_embedding"
                    tail = target_scope + "noisy_embedding"
                    result = target_scope + "noisy_timed_embedding"
                    target_rows -= conditioned_action_rows
                    state_elements, tail_elements = conditioned_action_rows * width, target_rows * width
                    for buffer, count in ((state, conditioned_action_rows), (tail, target_rows), (result, target_rows)):
                        buffers[buffer] = {"shape": [count, width]}
                        dtypes[buffer] = "bf16"
                    at = ops.index(add)
                    ops[at:at] = [
                        slice_bf16(state, input_name, state_elements + tail_elements, 0, state_elements),
                        slice_bf16(tail, input_name, state_elements + tail_elements, state_elements, tail_elements),
                    ]
                    ops.insert(at + 3, concat_bf16(output_name, state, result, state_elements, tail_elements))
                    input_name = tail
                    add["id"] = result
                    add["graph_slots"]["outputs"] = {"out": result}
                add.update(op="broadcast_add_rows_bf16_checked", kernel="broadcast_add_rows_bf16_checked")
                add["graph_slots"]["inputs"] = {"input": input_name, "bias": narrowed}
                add["params"] = {"N": target_rows * width, "D": width, "call_constants": {
                    "elements": target_rows * width, "bias_elements": width,
                }}
        ops[index:index] = [
            sine_op, concat,
            linear(projected, feature, projected, 2 * frequencies, width, 1, "time_embedder.linear_1"),
            silu, linear(embedding, activated, embedding, width, width, 1, "time_embedder.linear_2"), cast,
        ]
    graph.setdefault("required_numerical_contracts", {})["linear_rows_checked"] = linear_fp64_contract()
    graph["name"] = f"{graph['name']}_native_timestep"
    graph["native_entry"]["function"] = "ck_" + graph["name"]
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, schema, timesteps
