"""Compose REKI's state and time encoders with the checked cached Euler schedule."""

import numpy as np

from version.v8.scripts.build_reki_cached_schedule_v8 import build_circuit as cached_schedule
from version.v8.scripts.checked_circuit_authoring_v8 import linear, select_ordered_bf16_avx2_panel, slice_bf16


STEP_POSITIONS = "conditioning.positions"
FREQUENCIES = "conditioning.frequencies"
STEP_SIZE = "conditioning.euler_step"
STATE_PROJECTION = "model.vlm_with_expert.state_mlps.single_arm_ee_euler.0"
EXPERT = "model.vlm_with_expert.action_expert"


def schedule_constants(steps, width, action_width):
    """Pack the fixed Euler positions and geometric inverse periods."""
    if (type(steps) is not int or not 2 <= steps <= 10 or type(width) is not int or width < 2 or width % 2
            or type(action_width) is not int or not 1 <= action_width <= 256):
        raise ValueError("invalid REKI timestep geometry")
    fraction = np.linspace(0.0, 1.0, width // 2, dtype=np.float64)
    periods = 0.004 * (4.0 / 0.004) ** fraction
    return {
        STEP_POSITIONS: (1.0 - np.arange(steps, dtype=np.float64) / steps).astype(np.float32),
        FREQUENCIES: (2.0 * np.pi / periods).astype(np.float32),
        STEP_SIZE: np.full(action_width, -1.0 / steps, dtype=np.float32),
    }


def modulation_weights(layers):
    """Relate each existing expert input port to the released dense projection."""
    norms = (
        ("self_attn", "input_layernorm"),
        ("cross_attn", "cross_attn_layernorm"),
        ("ff", "post_attention_layernorm"),
    )
    result = {
        f"layers.{layer}.{role}.modulation": f"{EXPERT}.layers.{layer}.{norm}.dense"
        for layer in range(layers) for role, norm in norms
    }
    result["final_modulation"] = EXPERT + ".norm.dense"
    return result


def build_circuit(steps, actions, *, panel_conditioning=False, **geometry):
    graph, config, weights = cached_schedule(steps, actions, **geometry)
    width = geometry["width"]
    if width % 2:
        raise ValueError("REKI time features require an even expert width")
    buffers = graph["activation_buffers"]
    dtypes = config["activation_buffer_dtypes"]
    bindings = graph["activation_bindings"]
    body = graph["block_types"]["block"]["body"]
    expert_ops = body["ops"]
    ops = body["ops"] = []

    def buffer(name, rows, channels, dtype="fp32"):
        buffers[name] = {"shape": [rows, channels]}
        dtypes[name] = dtype
        bindings[name] = name
        return name

    def emit(name, provider, inputs, constants, *, kernel=None, outputs=None, refs=None, **params):
        node = {
            "id": name, "op": provider, "kernel": kernel or provider, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": outputs or {"output": name}},
            "params": {**params, "call_constants": constants},
        }
        if refs:
            node["weight_refs"] = refs
        ops.append(node)
        return node

    def cast(name, source, rows, channels, *, narrow):
        dtype = "bf16" if narrow else "fp32"
        provider = "narrow_f32_bf16_checked" if narrow else "widen_bf16_checked"
        buffer(name, rows, channels, dtype)
        emit(name, provider, {"input": source}, {"elements": rows * channels}, N=rows * channels,
             outputs={"out": name})
        return name

    def project(name, source, rows, incoming, outgoing, prefix, *, bf16=False):
        dtype = "BF16" if bf16 else "F32"
        weights[prefix + ".weight"] = ([outgoing, incoming], dtype)
        weights[prefix + ".bias"] = ([outgoing], dtype)
        buffer(name, rows, outgoing, "bf16" if bf16 else "fp32")
        if not bf16:
            ops.append(linear(name, source, name, incoming, outgoing, rows, prefix))
            return name
        node = emit(name, "linear_rows_bias_bf16_checked", {"input": source}, {
            "input_elements": rows * incoming, "weight_elements": incoming * outgoing,
            "bias_elements": outgoing, "output_elements": rows * outgoing, "staged_elements": rows * outgoing,
            "rows": rows, "input_width": incoming, "output_width": outgoing,
        }, M=rows, K=incoming, N=outgoing, refs={"weight": prefix + ".weight", "bias": prefix + ".bias"})
        if panel_conditioning and rows > 1:
            ops[-1] = select_ordered_bf16_avx2_panel(node)
        return name

    def silu(name, source):
        buffer(name, steps, width)
        emit(name, "silu_strided_checked", {"input": source}, {
            "silu_input_elements": steps * width, "silu_input_stride": width,
            "silu_output_elements": steps * width, "silu_output_stride": width,
            "silu_rows": steps, "silu_columns": width,
        }, R=steps, C=width, kernel="silu_strided_f32_checked")
        return name

    buffer("conditioning.state", 1, 8, "bf16")
    projected = project("conditioning.state_linear", "external:conditioning.state", 1, 8, width,
                        STATE_PROJECTION, bf16=True)
    widened = cast("conditioning.state_wide", projected, 1, width, narrow=False)
    gelu = buffer("conditioning.state_gelu", 1, width)
    emit(gelu, "gelu", {"input": widened}, {
        "gelu_input_elements": width, "gelu_input_stride": width, "gelu_output_elements": width,
        "gelu_output_stride": width, "gelu_scratch_elements": width, "gelu_rows": 1, "gelu_channels": width,
    }, M=1, C=width, Q=width, kernel="gelu_rows_erf_checked_f32")
    rounded = cast("conditioning.state_rounded", gelu, 1, width, narrow=True)
    state = cast("conditioning.state_activated", rounded, 1, width, narrow=False)
    state = project("conditioning.state_bias", state, 1, width, width, "model.state_adaln_proj")

    half = width // 2
    weights[STEP_POSITIONS] = ([steps], "F32")
    weights[FREQUENCIES] = ([half], "F32")
    sine = buffer("conditioning.sine", steps, half)
    cosine = buffer("conditioning.cosine", steps, half)
    emit("conditioning.tables", "sinusoidal_constant_tables_checked", {}, {
        "sinusoid_position_elements": steps, "sinusoid_frequency_elements": half,
        "sinusoid_sine_elements": steps * half, "sinusoid_cosine_elements": steps * half,
        "sinusoid_rows": steps, "sinusoid_columns": half,
    }, R=steps, C=half, scale=1.0, outputs={"sine": sine, "cosine": cosine},
        refs={"positions": STEP_POSITIONS, "frequencies": FREQUENCIES},
        kernel="sinusoidal_constant_tables_f32_checked")
    size = steps * width
    features = buffer("conditioning.time_features", steps, width)
    emit(features, "concat_feature_rows_checked", {"left": sine, "right": cosine}, {
        "rows": steps, "left_width": half, "right_width": half, "width": width,
        "left_elements": steps * half, "right_elements": steps * half, "output_elements": size,
    }, R=steps, L=half, C=half, J=width, kernel="concat_feature_rows_checked_f32")
    features = project("conditioning.time_linear_1", features, steps, width, width, "model.time_mlp_in")
    features = silu("conditioning.time_silu_1", features)
    features = project("conditioning.time_linear_2", features, steps, width, width, "model.time_mlp_out")
    features = silu("conditioning.time_silu_2", features)
    combined = buffer("conditioning.combined", steps, width)
    emit(combined, "broadcast_add_rows_checked", {"left": features, "right": state}, {
        "left_elements": size, "right_elements": width, "output_elements": size,
        "scratch_elements": size, "rows": steps, "channels": width,
    }, R=steps, C=width, X=size, kernel="broadcast_add_rows_checked_f32")
    condition = cast("conditioning.bf16", combined, steps, width, narrow=True)

    produced = set()
    channels = 3 * width
    for port, prefix in modulation_weights(geometry["layers"]).items():
        projected = project("conditioning." + port, condition, steps, width, channels, prefix, bf16=True)
        for step in range(steps):
            target = f"step_{step}.{port}"
            if buffers[target]["shape"] != [3, width]:
                raise ValueError(f"unexpected REKI modulation geometry: {target}")
            ops.append(slice_bf16(target, projected, steps * channels, step * channels, channels))
            produced.add("external:" + target)
    for op in expert_ops:
        inputs = op["graph_slots"]["inputs"]
        op["graph_slots"]["inputs"] = {
            port: ref.removeprefix("external:") if ref in produced else ref for port, ref in inputs.items()
        }
    # Bind the integration coefficient to the same schedule as the time positions.
    action_width = buffers["latent"]["shape"][1]
    weights[STEP_SIZE] = ([action_width], "F32")
    for table in (buffers, dtypes, bindings):
        del table["dt"]
    count = actions * action_width
    for op in expert_ops:
        slots = op["graph_slots"]
        if slots["inputs"].get("gain") == "external:dt":
            op.update(op="channel_scale_rows_checked", kernel="channel_scale_rows_checked_f32",
                      weight_refs={"scale": STEP_SIZE}, params={"R": actions, "C": action_width, "call_constants": {
                          "rows": actions, "channels": action_width, "input_elements": count,
                          "input_stride": action_width, "scale_elements": action_width, "output_elements": count,
                          "output_stride": action_width,
                      }})
            slots["inputs"].pop("gain")
        ops.append(op)
    graph["name"] = "reki_conditioned_schedule"
    entry = graph["native_entry"]["function"] = "ck_reki_conditioned_schedule"
    graph["execution_exports"]["entries"]["schedule"] = entry
    return graph, config, weights
