"""Replay generated timestep features and their schedule-bound action flow."""

import hashlib
import json
import math
import os
from pathlib import Path
import runpy

import numpy as np
import pytest

from tests.test_v8_cosmos_action_velocity import load_released_layer_zero
from tests.test_v8_cosmos_generator_block import bits, fixture_positions, reference_block, reference_norm
from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED
from version.v8.scripts.build_cosmos_native_timestep_v8 import (
    PUBLISHED_TIMESTEP_WEIGHTS, build_circuit, timestep_artifact,
)
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


TIMESTEP_HASHES = {
    "time_embedder.linear_1.bias": "398d19d8d59a5e783eddeb0c838236e85d06ee4fac46f3dac60c994f0a082ec3",
    "time_embedder.linear_1.weight": "db1d7bb3334c9e4d1e6ce3e26087065417f92179890d1a65d8fe119076d4eb79",
    "time_embedder.linear_2.bias": "49bc9008860eac0381b2b003cd21893c3dc63a1455701575dd79375387bbdd60",
    "time_embedder.linear_2.weight": "e21a27d962a6ff82b424f5689d9dc698cc1c35627ff0fde8063696e0d278ee9a",
}


def load_timestep_weights(directory):
    safe_open = pytest.importorskip("safetensors").safe_open
    path = Path(directory)
    index_path = path / "diffusion_pytorch_model.safetensors.index.json"
    assert hashlib.sha256(index_path.read_bytes()).hexdigest() == (
        "504ed8bf62349b2d0b6a8923a76157b670585da026d00d4d82a667ab02d3afda")
    index = json.loads(index_path.read_text())["weight_map"]
    result = {}
    for name, external in PUBLISHED_TIMESTEP_WEIGHTS.items():
        with safe_open(path / index[external], framework="np") as source:
            value = source.get_tensor(external)
            assert hashlib.sha256(value.tobytes()).hexdigest() == TIMESTEP_HASHES[name]
            result[name] = value
    return result


@pytest.mark.parametrize("released", [False, True])
def test_native_timestep_action_loop(tmp_path, released):
    directory = os.environ.get("CK_COSMOS_GENERATOR_WEIGHT_DIR")
    publisher = os.environ.get("CK_COSMOS_REFERENCE")
    if released and (not directory or not publisher):
        pytest.skip("pinned Cosmos weights and scheduler source are required")
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F

    rows, width, action_width, banks, frequencies = (32, 2048, 64, 32, 128) if released else (5, 18, 7, 3, 8)
    dim = 128 if released else 6
    geometry = dict(width=width, heads=16 if released else 4, kv_heads=8 if released else 2,
                    dim=dim, inner=9216 if released else 19, prefix_rows=2,
                    axis_pairs=(20, 20) if released else (1, 1))
    graph, config, schema, times = build_circuit(1, rows, 4, 5.0, frequencies=frequencies,
                                                action_width=action_width, banks=banks, **geometry)
    assert times == [999, 937, 833, 624]
    rng = torch.Generator().manual_seed(221)

    def value(shape, scale):
        return torch.randn(shape, generator=rng) * scale

    if released:
        weights = load_released_layer_zero(torch, directory, schema)
        learned_time = load_timestep_weights(directory)
    else:
        weights = {name: value(shape, 0.1).bfloat16() for name, (shape, kind) in schema.items() if kind == "BF16"}
        weights["readout.weight"].zero_()
        learned_time = {name: value(schema[name][0], 0.1).numpy() for name in PUBLISHED_TIMESTEP_WEIGHTS}

    inv = 1 / 100000000.0 ** (torch.arange(0, dim, 2).float() / dim)
    raw = {name: bits(torch, tensor) for name, tensor in weights.items()}
    raw.update(timestep_artifact(times, frequencies, learned_time))
    raw["inv_freq"] = inv.numpy()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)
    initial = value((rows, action_width), 0.2)
    view("initial")[:] = initial.numpy()
    ids = torch.arange(rows, dtype=torch.int32) % banks
    view("domains", np.int32)[:] = ids.numpy()
    positions = fixture_positions(torch, 2, rows, True)
    view("positions", np.int32)[:] = positions.numpy()
    view("ranges", np.int32)[:] = [0, rows + 2, rows + 2, rows + 2]
    key, val = (value((2, geometry["kv_heads"], dim), 0.2).bfloat16() for _ in range(2))
    for name, tensor in (("prefix_key", key), ("prefix_value", val)):
        view(name, np.uint16)[:] = bits(torch, tensor.reshape(2, -1))
    assert run(arena, len(arena)) == 0

    def time_linear(layer, x):
        prefix = f"time_embedder.linear_{layer}"
        return F.linear(x, torch.from_numpy(learned_time[prefix + ".weight"]),
                        torch.from_numpy(learned_time[prefix + ".bias"]))

    freqs = torch.exp(-math.log(10000.0) * torch.arange(frequencies, dtype=torch.float32) / frequencies)
    expected_time = []
    time_errors = []
    differing_bf16 = []
    for step, scalar in enumerate(times):
        phase = (torch.tensor(scalar, dtype=torch.float32) * 0.001) * freqs
        feature = torch.cat((phase.cos(), phase.sin()))[None]
        expected = time_linear(2, F.silu(time_linear(1, feature)))
        expected_time.append(expected.bfloat16())
        actual = view(f"denoise_{step}.time_fp32")
        time_errors.append(float(np.abs(actual - expected.numpy()).max()))
        different = np.count_nonzero(view(f"denoise_{step}.timestep_embedding", np.uint16) != bits(torch, expected.bfloat16()))
        differing_bf16.append(int(different))
        narrowed = view(f"denoise_{step}.timestep_embedding", np.uint16)
        embedded = torch.from_numpy(view(f"denoise_{step}.action_embedding", np.uint16).copy()).view(torch.bfloat16)
        broadcast = embedded + torch.from_numpy(narrowed.copy()).view(torch.bfloat16)
        np.testing.assert_array_equal(view(f"denoise_{step}.conditioned_actions", np.uint16), bits(torch, broadcast))

    assert max(time_errors) <= 3e-5, time_errors
    if not released:
        from version.v8.scripts.build_flow_unipc_v8 import fixed_schedule

        sigmas, _ = fixed_schedule(4, 5.0)
        expected = initial - sigmas[0] * weights["readout.bias"][ids].float()
        np.testing.assert_allclose(view("step_3_next_latent"), expected.numpy().reshape(-1), atol=2e-7)
        return

    pytest.importorskip("diffusers")
    source = Path(publisher) / "cosmos_framework/model/generator/diffusion/samplers/fm_solvers_unipc.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "03aef1959f273b704ca4954f69b2a34df0fdd412f6acc8ab91625eeed78cf4fe"
    scheduler = runpy.run_path(str(source))["FlowUniPCMultistepScheduler"]()
    scheduler.set_timesteps(4, device="cpu", shift=5.0)
    block = {name: weights[name] for name in PUBLISHED}
    block["inv_freq"] = inv

    def project(name, x):
        return (torch.bmm(x.unsqueeze(1), weights[name + ".weight"][ids]).squeeze(1) +
                weights[name + ".bias"][ids])

    state = initial
    errors = []
    for step, timestep in enumerate(scheduler.timesteps):
        hidden = project("ingress", state.bfloat16()) + weights["modality_bias"] + expected_time[step]
        hidden = reference_block(torch, hidden, key, val, positions, dict(rows=rows, **geometry), block)["output"]
        velocity = project("readout", reference_norm(torch, hidden, weights["norm_moe_gen.weight"])).float()
        state = scheduler.step(velocity[None], timestep, state[None], return_dict=False)[0][0]
        errors.append(float(np.abs(view(f"step_{step}_next_latent") - state.numpy().reshape(-1)).max()))
    print(dict(fp32_timestep_max_abs=time_errors, differing_bf16=differing_bf16,
               latent_max_abs=errors), flush=True)
    assert max(errors) <= 0.002, errors
