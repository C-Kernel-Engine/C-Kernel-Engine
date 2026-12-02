"""Check separate conditioning states and generated FP32 guidance for both solvers."""

import hashlib
import os
from pathlib import Path
import runpy

import numpy as np
import pytest

from tests.test_v8_cosmos_generator_block import bits, fixture_positions
from version.v8.scripts.build_cosmos_native_timestep_v8 import (
    PUBLISHED_TIMESTEP_WEIGHTS, build_circuit, timestep_artifact,
)
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def bf16_view(torch, view, name):
    return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)


@pytest.mark.parametrize(("released", "interval"), [(False, None), (False, (960, 1001)), (True, (960, 1001))])
def test_generated_joint_guidance(tmp_path, released, interval):
    reference = os.environ.get("CK_COSMOS_REFERENCE")
    directory = os.environ.get("CK_COSMOS_GENERATOR_WEIGHT_DIR")
    if released and (not directory or not reference):
        pytest.skip("pinned Cosmos weights and scheduler source are required")
    torch = pytest.importorskip("torch")
    width, heads, kv, dim, inner, banks, action_width, patch, freq, axes = (
        (2048, 16, 8, 128, 9216, 32, 64, 192, 128, (20, 20)) if released else
        (18, 4, 2, 6, 19, 3, 7, 8, 8, (1, 1)))
    rows, noisy_rows = 4, 2
    layer, context, negative = 1, 3, 2
    total = 1 + noisy_rows + rows
    graph, cfg, schema, times = build_circuit(
        layer, rows, 4, 5.0, width=width, heads=heads, kv_heads=kv, dim=dim, inner=inner,
        banks=banks, action_width=action_width, prefix_rows=context, axis_pairs=axes,
        unconditional_prefix_rows=negative, vision=(1, noisy_rows, patch), frequencies=freq, guidance_interval=interval,
    )
    gen = torch.Generator().manual_seed(145)

    def values(shape):
        return torch.randn(shape, generator=gen) * 0.2

    if released:
        import json

        from tests.test_v8_cosmos_action_velocity import load_released_layer_zero
        from tests.test_v8_cosmos_native_timestep import load_timestep_weights
        safe_open = pytest.importorskip("safetensors").safe_open
        weights = load_released_layer_zero(torch, directory, schema)
        directory = Path(directory)
        names = json.loads((directory / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        for name in ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias"):
            with safe_open(directory / names[name], framework="pt", device="cpu") as shard:
                weights[name] = shard.get_tensor(name)
        learned = load_timestep_weights(directory)
        pytest.importorskip("diffusers")
        source = Path(reference) / "cosmos_framework/model/generator/diffusion/samplers/fm_solvers_unipc.py"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == "03aef1959f273b704ca4954f69b2a34df0fdd412f6acc8ab91625eeed78cf4fe"
        scheduler = runpy.run_path(str(source))["FlowUniPCMultistepScheduler"]
        schedulers = {"": scheduler(), "vision.": scheduler()}
        for instance in schedulers.values():
            instance.set_timesteps(4, device="cpu", shift=5.0)
    else:
        weights = {n: values(shape).bfloat16() for n, (shape, dtype) in schema.items() if dtype == "BF16"}
        learned = {n: values(schema[n][0]).numpy() for n in PUBLISHED_TIMESTEP_WEIGHTS}

    raw = {n: bits(torch, value) for n, value in weights.items()}
    raw.update(timestep_artifact(times, freq, learned))
    raw["inv_freq"] = (1 / 100000000.0 ** (torch.arange(0, dim, 2).float() / dim)).numpy()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=cfg)
    for namespace, prefix in (("", context), ("unconditional.", negative)):
        view(namespace + "positions", np.int32)[:] = fixture_positions(torch, prefix, total, True).numpy()
        view(namespace + "ranges", np.int32)[:] = [0, prefix + total, prefix + total, prefix + total]
        for label in ("key", "value"):
            view(namespace + "prefix_" + label, np.uint16)[:] = bits(torch, values((prefix, kv * dim)).bfloat16())
    view("domains", np.int32)[:] = np.arange(rows) % banks
    view("clean_vision", np.uint16)[:] = bits(torch, values((1, width)).bfloat16())
    states = {"": values((rows, action_width)), "vision.": values((noisy_rows, patch))}
    for key, val in states.items():
        view(key + "initial")[:] = val.numpy()
    view("guidance_scale")[:] = 3.0
    assert run(arena, len(arena)) == 0
    for step in range(4):
        scope = f"denoise_{step}."
        for ns, field in (("", "velocity"), ("vision.", "vision_velocity")):
            cond = bf16_view(torch, view, scope + field)
            if interval is None or interval[0] <= times[step] <= interval[1]:
                uncond = bf16_view(torch, view, scope + "unconditional." + field)
                assert torch.any(cond != uncond)
                expected = (uncond + 3.0 * (cond - uncond)).float().numpy().ravel()
            else:
                assert scope + "unconditional." + field not in graph["activation_buffers"]
                expected = cond.float().numpy().ravel()
            np.testing.assert_array_equal(view(f"{ns}step_{step}_velocity"), expected)
            if released:
                proposed = torch.from_numpy(expected.copy()).reshape_as(states[ns])
                states[ns] = schedulers[ns].step(
                    proposed[None], schedulers[ns].timesteps[step], states[ns][None], return_dict=False,
                )[0][0]
                np.testing.assert_allclose(view(f"{ns}step_{step}_next_latent"), states[ns].numpy().ravel(),
                                           atol=5e-6, rtol=5e-6)
    finals = {n: view(n).copy() for n in ("step_3_next_latent", "vision.step_3_next_latent")}
    view("guidance_scale")[:] = np.nan
    assert run(arena, len(arena)) != 0
    for name, expected in finals.items():
        np.testing.assert_array_equal(view(name), expected)
    view("guidance_scale")[:] = 1.0
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("step_3_velocity"), bf16_view(torch, view, "denoise_3.velocity").float().numpy().ravel())
    assert any(np.any(view(name) != expected) for name, expected in finals.items())
    view("guidance_scale")[:] = 3.0
    assert run(arena, len(arena)) == 0
    for name, expected in finals.items():
        np.testing.assert_array_equal(view(name), expected)


@pytest.mark.parametrize("held", [0, 1, 2])
def test_generated_negative_text_drives_guided_policy(tmp_path, held):
    from version.v8.scripts.build_cosmos_und_prefix_v8 import build_circuit as policy

    torch = pytest.importorskip("torch")
    graph, config, schema, times = policy(
        2, 3, 4, 2, 1.0, width=18, heads=4, kv_heads=2, dim=6, inner=19, axis_pairs=(1, 1),
        action_width=7, raw_action_width=3, banks=3, vision=(1, 2, 8), frequencies=8, vocabulary=13,
        unconditional_prefix_rows=2, native_unconditional=True, conditioned_action_rows=held,
    )
    rng = torch.Generator().manual_seed(930)

    def value(shape):
        return torch.randn(shape, generator=rng) * 0.2

    weights = {name: value(shape).bfloat16() for name, (shape, dtype) in schema.items() if dtype == "BF16"}
    raw = {name: bits(torch, w) for name, w in weights.items()}
    raw.update(timestep_artifact(times, 8, {
        name: value(schema[name][0]).numpy() for name in PUBLISHED_TIMESTEP_WEIGHTS
    }))
    raw["inv_freq"] = np.array([1, 0.01, 0.0001], dtype=np.float32)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)
    for ns, ids in (("", [1, 6, 8]), ("unconditional.", [2, 3])):
        count = len(ids)
        view(ns + "und.token_ids", np.int32)[:] = ids
        view(ns + "und.positions", np.int32)[:] = np.arange(count)[:, None]
        for row in range(count):
            view(ns + "und.ranges", np.int32)[row] = [0, row + 1, row + 1, row + 1]
        view(ns + "positions", np.int32)[:] = fixture_positions(torch, count, 7, True).numpy()
        view(ns + "ranges", np.int32)[:] = [0, 7 + count, 7 + count, 7 + count]
    view("guidance_scale")[:] = 3.0
    view("domains", np.int32)[:] = [1, 2, 1, 2]
    view("clean_vision", np.uint16)[:] = bits(torch, value((1, 18)).bfloat16())
    view("initial")[:] = value((4 - held, 3)).numpy()
    if held:
        state = value((held, 3))
        view("action_state")[:] = state.numpy()
        padded_state = torch.nn.functional.pad(state, (0, 4)).bfloat16()
    view("vision.initial")[:] = value((2, 8)).numpy()
    assert run(arena, len(arena)) == 0
    for step in range(2):
        scope = f"denoise_{step}."
        if held:
            torch.testing.assert_close(bf16_view(torch, view, scope + "actions")[:held], padded_state, atol=0, rtol=0)
            for branch in ("", "unconditional."):
                field = scope + branch
                base = bf16_view(torch, view, field + "action_embedding")
                result = bf16_view(torch, view, field + "conditioned_actions")
                timestep = bf16_view(torch, view, scope + "timestep_embedding")
                torch.testing.assert_close(result[:held], base[:held], atol=0, rtol=0)
                torch.testing.assert_close(result[held:], base[held:] + timestep, atol=0, rtol=0)
        conditional = bf16_view(torch, view, scope + "velocity").reshape(4, 7)[held:]
        unconditional = bf16_view(torch, view, scope + "unconditional.velocity").reshape(4, 7)[held:]
        guided = (unconditional + 3.0 * (conditional - unconditional)).float().numpy()
        masked = view(f"step_{step}_velocity").reshape(4 - held, 7)
        np.testing.assert_array_equal(masked[:, :3], guided[:, :3])
        np.testing.assert_array_equal(masked[:, 3:], 0)
        np.testing.assert_array_equal(view(f"step_{step}_next_latent").reshape(4 - held, 7)[:, 3:], 0)
    np.testing.assert_array_equal(view("action_output"), view("step_1_next_latent").reshape(4 - held, 7)[:, :3])
    cond = view("denoise_0.velocity", np.uint16).copy()
    uncond = view("denoise_0.unconditional.velocity", np.uint16).copy()
    saved = {name: view(name).copy() for name in ("step_1_next_latent", "vision.step_1_next_latent")}
    view("unconditional.und.token_ids", np.int32)[:] = [7, 9]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("denoise_0.velocity", np.uint16), cond)
    assert np.any(view("denoise_0.unconditional.velocity", np.uint16) != uncond)
    assert all(np.any(view(name) != baseline) for name, baseline in saved.items())
    view("unconditional.und.token_ids", np.int32)[:] = [2, 3]
    assert run(arena, len(arena)) == 0
    for name, baseline in saved.items():
        np.testing.assert_array_equal(view(name), baseline)
    if held:
        view("action_state")[:] = -state.numpy()
        assert run(arena, len(arena)) == 0
        assert np.any(view("step_1_next_latent") != saved["step_1_next_latent"])
        view("action_state")[:] = state.numpy()
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(view("step_1_next_latent"), saved["step_1_next_latent"])
        view("action_state")[0, 0] = np.nan
        assert run(arena, len(arena)) != 0
        for name, baseline in saved.items():
            np.testing.assert_array_equal(view(name), baseline)
