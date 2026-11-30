"""Check generated UniPC arithmetic, state dependencies and late rejection."""

import hashlib
import os
from pathlib import Path
import runpy
import subprocess

import numpy as np
import pytest

from version.v8.scripts.build_flow_unipc_v8 import build_circuit, fixed_schedule
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def compile_case(tmp_path, count, sigmas):
    graph = build_circuit(count, sigmas)
    config = dict(num_layers=1, embed_dim=count, num_heads=1, num_kv_heads=1,
                  head_dim=count, intermediate_size=count, context_length=1, max_seq_len=1)
    return compile_checked_weight_graph(tmp_path, graph, {}, {}, source_config=config)[:3]


@pytest.mark.parametrize("steps", [1, 4])
def test_constant_velocity_and_recovery(tmp_path, steps):
    count = 23
    sigmas, times = fixed_schedule(steps, 5.0)
    if steps == 4:
        assert times == [999, 937, 833, 624]
    run, arena, view = compile_case(tmp_path, count, sigmas)
    rng = np.random.default_rng(76)
    start = rng.normal(size=count).astype(np.float32)
    velocity = rng.normal(size=count).astype(np.float32)
    view("initial")[:] = start
    for step in range(steps):
        view(f"step_{step}_velocity")[:] = velocity
    assert run(arena, len(arena)) == 0
    for step in range(steps):
        np.testing.assert_allclose(view(f"step_{step}_next_latent"),
                                   start + (sigmas[step + 1] - sigmas[0]) * velocity, atol=8e-7)
    end = view(f"step_{steps-1}_next_latent")
    baseline = end.copy()
    view(f"step_{steps-1}_velocity")[-1] = np.nan
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(end, baseline)
    view(f"step_{steps-1}_velocity")[:] = velocity
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(end, baseline)


def test_recorded_unequal_velocity_trajectory(tmp_path):
    # Captured with the pinned FlowUniPCMultistepScheduler on FP32 CPU.
    sigmas, _ = fixed_schedule(4, 5.0)
    run, arena, view = compile_case(tmp_path, 4, sigmas)
    view("initial")[:] = [0.75, -0.25, 0.125, -0.5]
    velocities = [[0.2, -0.3, 0.1, 0.5], [-0.4, 0.1, -0.5, 0.8],
                  [0.9, 0.1, -0.2, -1.1], [0.3, -0.2, 0.5, 0.1]]
    expected = [
        [0.737493157, -0.231239676, 0.118746564, -0.531267166],
        [0.800707281, -0.256014079, 0.192381665, -0.625400245],
        [0.426191658, -0.276526868, 0.190531164, -0.123377874],
        [0.238785446, -0.151589394, -0.121812522, -0.185846612],
    ]
    for step, velocity in enumerate(velocities):
        view(f"step_{step}_velocity")[:] = velocity
    assert run(arena, len(arena)) == 0
    for step, target in enumerate(expected):
        np.testing.assert_allclose(view(f"step_{step}_next_latent"), target, rtol=3e-6, atol=2e-6)


def test_reject_invalid_schedules():
    for sigmas in ([1, 0], [0.9, 0.9, 0], [0.8, 0.1], [float("nan"), 0]):
        with pytest.raises(ValueError):
            build_circuit(17, sigmas)


def test_publisher_four_step_oracle(tmp_path):
    root = os.environ.get("CK_COSMOS_REFERENCE")
    if not root:
        pytest.skip("pinned NVIDIA source checkout is required")
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    source = Path(root) / "cosmos_framework/model/generator/diffusion/samplers/fm_solvers_unipc.py"
    assert subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip() == (
        "a3fb34690e157972a9d04244c11b16022c9d6479")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "03aef1959f273b704ca4954f69b2a34df0fdd412f6acc8ab91625eeed78cf4fe"
    scheduler_type = runpy.run_path(str(source))["FlowUniPCMultistepScheduler"]
    scheduler = scheduler_type()
    scheduler.set_timesteps(4, device="cpu", shift=5.0)
    sigmas, times = fixed_schedule(4, 5.0)
    np.testing.assert_array_equal(scheduler.sigmas.numpy(), sigmas)
    assert scheduler.timesteps.tolist() == times
    rng = torch.Generator().manual_seed(260)
    initial = torch.randn((1, 32, 64), generator=rng)
    latent = initial.clone()
    velocities = [torch.randn(initial.shape, generator=rng) * (0.2 + 0.1 * step) for step in range(4)]
    run, arena, view = compile_case(tmp_path, initial.numel(), sigmas)
    view("initial")[:] = initial.reshape(-1).numpy()
    for step, velocity in enumerate(velocities):
        view(f"step_{step}_velocity")[:] = velocity.reshape(-1).numpy()
    assert run(arena, len(arena)) == 0
    errors = {}
    for step, (velocity, timestep) in enumerate(zip(velocities, scheduler.timesteps, strict=True)):
        latent, clean = scheduler.step(velocity, timestep, latent, return_dict=False)
        for label, tensor in (("next_latent", latent), ("corrected_sample", scheduler.last_sample), ("clean", clean)):
            expected = tensor.reshape(-1).numpy()
            actual = view(f"step_{step}_{label}")
            np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-6)
            errors[f"{step}_{label}"] = float(np.max(np.abs(actual - expected)))
    print(errors)
