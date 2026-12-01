"""Exercise generated joint vision and action sampling with distinct UniPC histories."""

import hashlib
import json
import os
from pathlib import Path
import runpy

import numpy as np
import pytest

from tests.test_v8_cosmos_generator_block import bits, fixture_positions, reference_block, reference_norm
from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED
from version.v8.scripts.build_cosmos_native_timestep_v8 import (
    PUBLISHED_TIMESTEP_WEIGHTS, build_circuit, timestep_artifact,
)
from version.v8.scripts.build_flow_unipc_v8 import fixed_schedule
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.parametrize("released", [False, True])
def test_joint_flow_with_generated_timestep(tmp_path, released):
    root = os.environ.get("CK_COSMOS_REFERENCE")
    directory = os.environ.get("CK_COSMOS_GENERATOR_WEIGHT_DIR")
    if released and (not root or not directory):
        pytest.skip("pinned Cosmos weights and scheduler source are required")
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F

    width, dim, heads, kv, inner, patch, action_width, banks, frequencies, axes = (
        (2048, 128, 16, 8, 9216, 192, 64, 32, 128, (20, 20)) if released else
        (18, 6, 4, 2, 19, 8, 7, 3, 8, (1, 1)))
    action_rows, noisy_rows, clean_rows, prefix = 4, 2, 1, 3
    total = action_rows + noisy_rows + clean_rows
    geometry = dict(width=width, heads=heads, kv_heads=kv, dim=dim, inner=inner, prefix_rows=prefix, axis_pairs=axes)
    graph, config, schema, times = build_circuit(
        1, action_rows, 4, 5.0, frequencies=frequencies, vision=(clean_rows, noisy_rows, patch),
        action_width=action_width, banks=banks, **geometry,
    )
    rng = torch.Generator().manual_seed(623)

    def random(shape, scale=0.15):
        return torch.randn(shape, generator=rng) * scale

    if released:
        from tests.test_v8_cosmos_action_velocity import load_released_layer_zero
        from tests.test_v8_cosmos_native_timestep import load_timestep_weights
        safe_open = pytest.importorskip("safetensors").safe_open
        weights = load_released_layer_zero(torch, directory, schema)
        directory = Path(directory)
        index = json.loads((directory / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        for name in ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias"):
            with safe_open(directory / index[name], framework="pt", device="cpu") as shard:
                weights[name] = shard.get_tensor(name)
        learned = load_timestep_weights(directory)
    else:
        weights = {name: random(shape).bfloat16() for name, (shape, dtype) in schema.items() if dtype == "BF16"}
        weights["readout.weight"].zero_()
        weights["proj_out.weight"].zero_()
        learned = {name: random(schema[name][0], 0.1).numpy() for name in PUBLISHED_TIMESTEP_WEIGHTS}

    inv = 1 / 100000000.0 ** (torch.arange(0, dim, 2).float() / dim)
    raw = {name: bits(torch, value) for name, value in weights.items()}
    raw.update(timestep_artifact(times, frequencies, learned))
    raw["inv_freq"] = inv.numpy()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)
    action = random((action_rows, action_width))
    vision = random((noisy_rows, patch))
    clean = random((clean_rows, width)).bfloat16()
    ids = torch.arange(action_rows, dtype=torch.int32) % banks
    positions = fixture_positions(torch, prefix, total, True)
    k, v = (random((prefix, kv, dim)).bfloat16() for _ in range(2))
    for name, value in (("prefix_key", k.reshape(prefix, -1)), ("prefix_value", v.reshape(prefix, -1)),
                        ("clean_vision", clean)):
        view(name, np.uint16)[:] = bits(torch, value)
    view("initial")[:] = action.numpy()
    view("vision.initial")[:] = vision.numpy()
    view("domains", np.int32)[:] = ids.numpy()
    view("positions", np.int32)[:] = positions.numpy()
    view("ranges", np.int32)[:] = [0, prefix + total, prefix + total, prefix + total]
    assert run(arena, len(arena)) == 0
    sigmas, _ = fixed_schedule(4, 5.0)

    def linear(name, value):
        return F.linear(value.double(), weights[name + ".weight"].double(),
                        weights[name + ".bias"].double()).float().bfloat16()

    def indexed(name, value):
        product = torch.bmm(value.unsqueeze(1).double(), weights[name + ".weight"][ids].double())
        return product.squeeze(1).float().bfloat16() + weights[name + ".bias"][ids]

    def time_linear(layer, x):
        prefix = f"time_embedder.linear_{layer}"
        return F.linear(x, torch.from_numpy(learned[prefix + ".weight"]), torch.from_numpy(learned[prefix + ".bias"]))

    if released:
        pytest.importorskip("diffusers")
        source = Path(root) / "cosmos_framework/model/generator/diffusion/samplers/fm_solvers_unipc.py"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == "03aef1959f273b704ca4954f69b2a34df0fdd412f6acc8ab91625eeed78cf4fe"
        scheduler_type = runpy.run_path(str(source))["FlowUniPCMultistepScheduler"]
        schedulers = [scheduler_type(), scheduler_type()]
        for scheduler in schedulers:
            scheduler.set_timesteps(4, device="cpu", shift=5.0)
    block = {key: weights[key] for key in PUBLISHED}
    block["inv_freq"] = inv
    errors = {"action": [], "vision": []}
    t_freq = torch.exp(-np.log(10000) * torch.arange(frequencies, dtype=torch.float32) / frequencies)
    for step, time in enumerate(times):
        scope = f"denoise_{step}."
        a = view("initial") if step == 0 else view(f"step_{step-1}_next_latent").reshape(action.shape)
        z = view("vision.initial") if step == 0 else view(f"vision.step_{step-1}_next_latent").reshape(vision.shape)
        for name, value in (("actions", a), ("noisy_vision_patches", z)):
            np.testing.assert_array_equal(view(scope + name, np.uint16), bits(torch, torch.from_numpy(value.copy()).bfloat16()))
        phase = time * 0.001 * t_freq
        time_row = time_linear(2, F.silu(time_linear(1, torch.cat((phase.cos(), phase.sin()))[None]))).bfloat16()
        np.testing.assert_array_equal(view(scope + "timestep_embedding", np.uint16), bits(torch, time_row))
        if released:
            av = indexed("ingress", action.bfloat16()) + weights["modality_bias"] + time_row
            vis = linear("proj_in", vision.bfloat16()) + time_row
            hidden = reference_block(torch, torch.cat((clean, vis, av)), k, v, positions,
                                     dict(rows=total, **geometry), block)["output"]
            hidden = reference_norm(torch, hidden, weights["norm_moe_gen.weight"])
            for label, state, velocity, scheduler, ns in (
                ("action", action, indexed("readout", hidden[-action_rows:]), schedulers[0], ""),
                ("vision", vision, linear("proj_out", hidden[clean_rows:clean_rows+noisy_rows]), schedulers[1], "vision."),
            ):
                state = scheduler.step(velocity[None].float(), scheduler.timesteps[step], state[None],
                                       return_dict=False)[0][0]
                native = view(f"{ns}step_{step}_next_latent").reshape(state.shape)
                errors[label].append(float(np.abs(native - state.numpy()).max()))
                np.testing.assert_allclose(native, state.numpy(), atol=0.015, rtol=0.025)
                if label == "action":
                    action = state
                else:
                    vision = state
        else:
            for namespace, initial, velocity in (
                ("", action, weights["readout.bias"][ids]), ("vision.", vision, weights["proj_out.bias"]),
            ):
                expected = initial + (sigmas[step + 1] - sigmas[0]) * velocity.float()
                actual = view(f"{namespace}step_{step}_next_latent").reshape(initial.shape)
                np.testing.assert_allclose(actual, expected.numpy(), rtol=2e-6, atol=3e-7)
    finals = {name: view(name).copy() for name in ("step_3_next_latent", "vision.step_3_next_latent")}
    view("vision.initial")[-1, -1] = np.nan
    assert run(arena, len(arena)) == -3
    for name, expected in finals.items():
        np.testing.assert_array_equal(view(name), expected)
    print(errors)
