"""Declare a checked flow UniPC circuit with explicit velocity and history edges."""

import math

import numpy as np


PROVIDER = "diffusion_flow_unipc_step_f32"


def fixed_schedule(steps, shift, *, training_steps=1000):
    """Static linear flow schedule, shifted before quantizing integer timesteps."""
    if type(steps) is not int or not 1 <= steps <= 1024:
        raise ValueError("invalid number of UniPC steps")
    if type(training_steps) is not int or not 2 <= training_steps <= (1 << 24):
        raise ValueError("invalid training schedule length")
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("invalid flow shift")
    sigma_max = float(np.float32(1.0 - 1.0 / training_steps))
    raw = np.linspace(sigma_max, 0.0, steps + 1)[:-1]
    shifted = shift * raw / (1 + (shift - 1) * raw)
    schedule = [*np.asarray(shifted, dtype=np.float32).tolist(), 0.0]
    if schedule[0] >= 1 or any(left <= right for left, right in zip(schedule, schedule[1:])):
        raise ValueError("shifted schedule exceeds FP32 range or resolution")
    return schedule, (shifted * training_steps).astype(np.int32).tolist()


def build_circuit(count, sigmas):
    """Unroll a static schedule. Each velocity is a distinct external tensor."""
    if type(count) is not int or not 1 <= count <= (1 << 20):
        raise ValueError("invalid latent size")
    with np.errstate(over="ignore", invalid="ignore"):
        sigmas = np.asarray(sigmas, dtype=np.float32).tolist()
    if (not isinstance(sigmas, list) or not 2 <= len(sigmas) <= 1025
            or any(not isinstance(s, float) or not math.isfinite(s) for s in sigmas)
            or sigmas[0] >= 1 or sigmas[-1] != 0
            or any(a <= b for a, b in zip(sigmas, sigmas[1:]))):
        raise ValueError("expected strictly descending FP32 sigmas ending at zero")
    buffers = {"initial": {"shape": [count]}}
    ops = []
    for step, (sigma, next_sigma) in enumerate(zip(sigmas, sigmas[1:])):
        prefix = f"step_{step}"
        velocity = f"{prefix}_velocity"
        outputs = {k: f"{prefix}_{k}" for k in ("next_latent", "corrected_sample", "clean")}
        for name in (velocity, *outputs.values()):
            buffers[name] = {"shape": [count]}
        initial = "external:initial"
        previous = f"step_{step - 1}"
        inputs = {
            "velocity": f"external:{velocity}",
            "latent": f"{previous}_next_latent" if step else initial,
            "last_sample": f"{previous}_corrected_sample" if step else initial,
            "last_clean": f"{previous}_clean" if step else initial,
            "older_clean": f"step_{step - 2}_clean" if step > 1 else initial,
        }
        ops.append(dict(id=prefix, op=PROVIDER, kernel=PROVIDER, returns_status=True,
                        graph_slots=dict(inputs=inputs, outputs=outputs),
                        params=dict(N=count, sigma=sigma, next_sigma=next_sigma,
                                    last_sigma=sigmas[step-1] if step else 0.0,
                                    older_sigma=sigmas[step-2] if step > 1 else 0.0,
                                    call_constants=dict(count=count, scratch_count=3*count, step=step))))
    return {
        "version": 3, "name": "flow_unipc", "family": "bounded_graph", "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": buffers, "activation_bindings": {name: name for name in buffers},
        "native_entry": {
            "function": "ck_flow_unipc",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["schedule"],
        "block_types": {"schedule": {
            "sequence": ["header", "body", "footer"], "header": [], "footer": [],
            "body": {"type": "dense", "ops": ops},
        }},
    }
