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


def compile_flux(tmp_path, two_pass):
    from version.v8.scripts.build_flux_action_sampler_v8 import build_circuit as build_flux

    graph, ticks = build_flux(23, 7, 4, 5.0, two_pass=two_pass)
    config = dict(num_layers=1, embed_dim=8, num_heads=1, num_kv_heads=1,
                  head_dim=8, intermediate_size=8, context_length=1, max_seq_len=1,
                  activation_buffer_dtypes=graph["activation_buffer_dtypes"])
    return ticks, compile_checked_weight_graph(tmp_path, graph, {}, {}, source_config=config)[:3]


@pytest.mark.parametrize("two_pass", [False, True])
def test_flux_generated_joint_replay(tmp_path, two_pass):
    ticks, (run, arena, view) = compile_flux(tmp_path, two_pass)
    assert ticks == [999, 937, 833, 624]
    sigmas, _ = fixed_schedule(4, 5.0)
    expected_velocity = {"video": -1.0 if two_pass else 0.5, "action": 0.0 if two_pass else 0.25}

    for stream, positive, negative, scale in (("video", 0x3f00, 0x3f80, 4), ("action", 0x3e80, 0x4380, 1)):
        view(f"{stream}.initial")[:] = np.linspace(-0.5, 0.5, len(view(f"{stream}.initial")), dtype=np.float32)
        if two_pass:
            view(f"{stream}.guidance_scale")[:] = scale
        for step in range(4):
            view(f"{stream}.step_{step}_conditional", np.uint16)[:] = positive
            if two_pass:
                view(f"{stream}.step_{step}_unconditional", np.uint16)[:] = negative

    def check_trajectory():
        for stream, expected in expected_velocity.items():
            for step in range(4):
                np.testing.assert_array_equal(view(f"{stream}.step_{step}_velocity"), expected)
                np.testing.assert_allclose(view(f"{stream}.step_{step}_next_latent"),
                                           view(f"{stream}.initial") + (sigmas[step + 1] - sigmas[0]) * expected,
                                           rtol=3e-6, atol=2e-6)

    assert run(arena, len(arena)) == 0
    check_trajectory()
    bad = view("action.step_3_conditional", np.uint16)
    final_action = view("action.step_3_next_latent")
    previous = final_action.copy()
    bad[-1] = 0x7fc0
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(final_action, previous)
    bad[-1] = 0x3e80
    assert run(arena, len(arena)) == 0
    check_trajectory()


@pytest.mark.parametrize("two_pass", [False, True])
def test_flux_publisher_joint_oracle(tmp_path, two_pass):
    source = os.environ.get("CK_FLUX_ACTION_SAMPLER_SOURCE")
    if not source:
        pytest.skip("pinned Black Forest Labs sampler source is required")
    torch = pytest.importorskip("torch")
    assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == "93855fe06f89d55551ec7601342f4c7ee4bca40ff037648f04a1259e7a113613"
    publisher = runpy.run_path(source)
    ticks, (run, arena, view) = compile_flux(tmp_path, two_pass)
    sigmas, _ = fixed_schedule(4, 5.0)
    ref_sigmas, ref_ticks = publisher["cosmos_unipc_schedule"](4, 5.0)
    np.testing.assert_array_equal(ref_sigmas.numpy(), sigmas)
    assert ref_ticks.tolist() == ticks

    rng = torch.Generator().manual_seed(714)
    scales = {"video": 3.25, "action": 1.0}
    initial = {stream: torch.randn(count, generator=rng) for stream, count in (("video", 23), ("action", 7))}
    predictions = [
        {name: torch.randn((2, value.numel()), generator=rng).bfloat16() for name, value in initial.items()}
        for _ in ticks
    ]
    if two_pass:
        predictions[0]["action"][:, 0] = torch.tensor([256.0, 0.25], dtype=torch.bfloat16)
    for name, values in initial.items():
        view(f"{name}.initial")[:] = values.numpy()
        if two_pass:
            view(f"{name}.guidance_scale")[:] = scales[name]
        for step, prediction in enumerate(predictions):
            if two_pass:
                view(f"{name}.step_{step}_unconditional", np.uint16)[:] = prediction[name][0].view(torch.uint16)
            view(f"{name}.step_{step}_conditional", np.uint16)[:] = prediction[name][1].view(torch.uint16)

    assert run(arena, len(arena)) == 0
    error = 0.0

    def oracle_velocity(samples, tick):
        nonlocal error
        step = ticks.index(int(tick))
        for name, values in samples.items():
            native = view(f"{name}.step_{step - 1}_next_latent" if step else f"{name}.initial")
            np.testing.assert_allclose(native, values.numpy(), atol=2e-6, rtol=3e-6)
            error = max(error, float(np.max(np.abs(native - values.numpy()))))
        if two_pass:
            def predict_branch(ctx, **kwargs):
                return {name: pair[int(ctx.item())] for name, pair in predictions[step].items()}

            labels = [(torch.tensor([[i]]), torch.zeros((1, 1))) for i in range(2)]
            outputs = publisher["cfg_two_pass"](predict_branch, samples, {}, {}, *labels, scales)
        else:
            outputs = {name: pair[1] for name, pair in predictions[step].items()}
        outputs = {name: velocity.float() for name, velocity in outputs.items()}
        for name, velocity in outputs.items():
            np.testing.assert_array_equal(view(f"{name}.step_{step}_velocity"), velocity.numpy())
        return outputs

    result = publisher["cosmos_unipc_order2"](initial, oracle_velocity, n_steps=4, shift=5.0)
    for stream, values in result.items():
        actual = view(f"{stream}.step_3_next_latent")
        np.testing.assert_allclose(actual, values.numpy(), atol=2e-6, rtol=3e-6)
        error = max(error, float(np.max(np.abs(actual - values.numpy()))))
    print(f"FLUX joint sampler max absolute error: {error:.9g}")
