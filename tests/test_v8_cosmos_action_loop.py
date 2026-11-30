"""Exercise a full generated denoising loop with typed feedback and frozen prefix."""

import hashlib
import json
import os
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_cosmos_action_velocity import load_released_layer_zero
from tests.test_v8_cosmos_generator_block import bits, fixture_positions, reference_block, reference_norm
from version.v8.scripts.build_cosmos_action_loop_v8 import build_circuit
from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED
from version.v8.scripts.build_flow_unipc_v8 import fixed_schedule
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def test_generated_action_loop(tmp_path):
    torch = pytest.importorskip("torch")
    geometry = dict(width=18, heads=4, kv_heads=2, dim=6, inner=19, prefix_rows=3, axis_pairs=(1, 1))
    rows, width, banks, depth = 5, 7, 3, 3
    sigmas, _ = fixed_schedule(4, 5.0)
    graph, config, schema = build_circuit(depth, rows, sigmas, action_width=width, banks=banks, **geometry)
    rng = torch.Generator().manual_seed(673)

    def random(shape, scale):
        return (torch.randn(shape, generator=rng) * scale).bfloat16()

    weights = {name: random(shape, 0.15) for name, (shape, dtype) in schema.items() if dtype == "BF16"}
    weights["readout.weight"].zero_()
    inv = 1 / 100000000.0 ** (torch.arange(0, geometry["dim"], 2).float() / geometry["dim"])
    raw = {name: bits(torch, value) for name, value in weights.items()}
    raw["inv_freq"] = inv.numpy()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)

    def bind_bf16(name, value):
        view(name, np.uint16)[:] = bits(torch, value)

    initial = torch.randn((rows, width), generator=rng) * 0.5
    view("initial")[:] = initial.numpy()
    ids = torch.arange(rows, dtype=torch.int32) % banks
    view("domains", np.int32)[:] = ids.numpy()
    position = fixture_positions(torch, geometry["prefix_rows"], rows, True)
    view("positions", np.int32)[:] = position.numpy()
    memory = geometry["prefix_rows"] + rows
    view("ranges", np.int32)[:] = [0, memory, memory, memory]
    caches = []
    for layer in range(depth):
        shape = (geometry["prefix_rows"], geometry["kv_heads"], geometry["dim"])
        kv = [random(shape, 0.2) for _ in range(2)]
        caches.append(kv)
        for role, values in zip(("key", "value"), kv, strict=True):
            bind_bf16(f"layer_{layer}.prefix_{role}", values.reshape(shape[0], -1))
    for step in range(4):
        bind_bf16(f"denoise_{step}.timestep_embedding", random((rows, geometry["width"]), 0.1))
    assert run(arena, len(arena)) == 0
    velocity = weights["readout.bias"][ids].float().numpy()
    result = view("step_3_next_latent").reshape(rows, width)
    np.testing.assert_allclose(result, initial.numpy() - sigmas[0] * velocity, atol=2e-7)
    for step in range(4):
        np.testing.assert_array_equal(view(f"step_{step}_velocity").reshape(rows, width), velocity)
        latent = initial.numpy() if not step else view(f"step_{step-1}_next_latent").reshape(rows, width)
        np.testing.assert_array_equal(view(f"denoise_{step}.actions", np.uint16),
                                      bits(torch, torch.from_numpy(latent.copy()).bfloat16()))
    baseline = result.copy()
    for invalid in (0xFFFFFFFF, 0x7F7FFFFF):
        view("initial").view(np.uint32)[-1, -1] = invalid
        assert run(arena, len(arena)) == -3
        np.testing.assert_array_equal(result, baseline)
        view("initial")[:] = initial.numpy()
    last_timestep = view("denoise_3.timestep_embedding", np.uint16)
    saved = last_timestep[-1, -1]
    last_timestep[-1, -1] = 0x7FC1
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(result, baseline)
    last_timestep[-1, -1] = saved
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(result, baseline)
    for layer, (key, value) in enumerate(caches):
        for role, expected in (("key", key), ("value", value)):
            np.testing.assert_array_equal(view(f"layer_{layer}.prefix_{role}", np.uint16),
                                          bits(torch, expected.reshape(geometry["prefix_rows"], -1)))

    # Change the model readout weights in its checked arena. The generated
    # sampler must now feed back changing velocities through the same graph.
    layout = json.loads((tmp_path / "layout.json").read_text())
    output_weight = next(w for w in layout["memory"]["weights"]["entries"] if w["name"] == "readout.weight")
    readout = random(schema["readout.weight"][0], 0.1)
    weights["readout.weight"] = readout
    np.ndarray(readout.shape, np.uint16, buffer=arena, offset=output_weight["abs_offset"])[:] = bits(torch, readout)
    assert run(arena, len(arena)) == 0
    assert not np.array_equal(result, baseline)
    assert not np.array_equal(view("step_0_velocity"), view("step_3_velocity"))


@pytest.mark.parametrize("released", [False, True])
def test_publisher_connected_action_loop(tmp_path, released):
    directory = os.environ.get("CK_COSMOS_GENERATOR_WEIGHT_DIR")
    if released and not directory:
        pytest.skip("pinned Cosmos generator weights are required")
    root = os.environ.get("CK_COSMOS_REFERENCE")
    if not root:
        pytest.skip("pinned NVIDIA source checkout is required")
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    source = Path(root) / "cosmos_framework/model/generator/diffusion/samplers/fm_solvers_unipc.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "03aef1959f273b704ca4954f69b2a34df0fdd412f6acc8ab91625eeed78cf4fe"
    scheduler_type = runpy.run_path(str(source))["FlowUniPCMultistepScheduler"]
    scheduler = scheduler_type()
    scheduler.set_timesteps(4, device="cpu", shift=5.0)
    isolated = scheduler_type()
    isolated.set_timesteps(4, device="cpu", shift=5.0)
    sigmas, _ = fixed_schedule(4, 5.0)
    geometry = dict(width=18, heads=4, kv_heads=2, dim=6, inner=19, prefix_rows=2)
    rows, action_width, banks = 3, 7, 3
    if released:
        geometry = dict(width=2048, heads=16, kv_heads=8, dim=128, inner=9216,
                        prefix_rows=2, axis_pairs=(20, 20))
        rows, action_width, banks = 32, 64, 32
    graph, config, schema = build_circuit(1, rows, sigmas, action_width=action_width, banks=banks, **geometry)
    rng = torch.Generator().manual_seed(218)

    def random(shape, scale):
        return (torch.randn(shape, generator=rng) * scale).bfloat16()

    weights = (load_released_layer_zero(torch, directory, schema) if released else
               {name: random(shape, 0.1) for name, (shape, dtype) in schema.items() if dtype == "BF16"})
    inv = 1 / 100000000.0 ** (torch.arange(0, geometry["dim"], 2).float() / geometry["dim"])
    raw = {name: bits(torch, value) for name, value in weights.items()}
    raw["inv_freq"] = inv.numpy()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config,
        target_isa=os.environ.get("CK_COSMOS_ACTION_LOOP_ISA", "portable"))
    state = torch.randn((rows, action_width), generator=rng) * 0.2
    view("initial")[:] = state.numpy()
    ids = torch.arange(rows, dtype=torch.int32) % banks
    view("domains", np.int32)[:] = ids.numpy()
    position = fixture_positions(torch, 2, rows, released)
    view("positions", np.int32)[:] = position.numpy()
    view("ranges", np.int32)[:] = [0, 2 + rows, 2 + rows, 2 + rows]
    key, value = (random((2, geometry["kv_heads"], geometry["dim"]), 0.2) for _ in range(2))
    view("prefix_key", np.uint16)[:] = bits(torch, key.reshape(2, -1))
    view("prefix_value", np.uint16)[:] = bits(torch, value.reshape(2, -1))
    times = [random((rows, geometry["width"]), 0.1) for _ in range(4)]
    for step, hidden_timestep in enumerate(times):
        view(f"denoise_{step}.timestep_embedding", np.uint16)[:] = bits(torch, hidden_timestep)
    assert run(arena, len(arena)) == 0
    start = perf_counter()
    assert run(arena, len(arena)) == 0
    native_seconds = perf_counter() - start

    def project(name, x):
        return (torch.bmm(x.unsqueeze(1), weights[name + ".weight"][ids]).squeeze(1)
                + weights[name + ".bias"][ids])

    errors = []
    velocity_errors = []
    same_latent_velocity_errors = []
    isolated_errors = []
    isolated_state = state.clone()
    block = dict((name, weights[name]) for name in PUBLISHED)
    block["inv_freq"] = inv
    def oracle_velocity(latent, hidden_timestep):
        hidden = project("ingress", latent.bfloat16()) + weights["modality_bias"] + hidden_timestep
        hidden = reference_block(torch, hidden, key, value, position, dict(rows=rows, **geometry), block)["output"]
        return project("readout", reference_norm(torch, hidden, weights["norm_moe_gen.weight"])).float()

    for step, (timestep, hidden_timestep) in enumerate(zip(scheduler.timesteps, times, strict=True)):
        velocity = oracle_velocity(state, hidden_timestep)
        incoming = view("initial") if not step else view(f"step_{step-1}_next_latent").reshape(rows, action_width)
        same_latent_velocity = oracle_velocity(torch.from_numpy(incoming.copy()), hidden_timestep)
        state = scheduler.step(velocity[None], timestep, state[None], return_dict=False)[0][0]
        native = view(f"step_{step}_next_latent").reshape(rows, action_width)
        native_velocity = view(f"step_{step}_velocity").reshape(rows, action_width)
        isolated_state = isolated.step(torch.from_numpy(native_velocity.copy())[None],
                                       timestep, isolated_state[None], return_dict=False)[0][0]
        errors.append(float(np.abs(native - state.numpy()).max()))
        velocity_errors.append(float(np.abs(native_velocity - velocity.numpy()).max()))
        same_latent_velocity_errors.append(float(np.abs(native_velocity - same_latent_velocity.numpy()).max()))
        isolated_errors.append(float(np.abs(native - isolated_state.numpy()).max()))
    print(dict(released=released, latent_max_abs=errors, velocity_max_abs=velocity_errors,
               same_latent_velocity_max_abs=same_latent_velocity_errors,
               same_velocity_sampler_max_abs=isolated_errors, native_seconds=native_seconds), flush=True)
    assert max(isolated_errors) <= 2e-6, isolated_errors
    limit = 2e-3 if released else 8e-4
    assert max(errors) <= limit, errors
