"""Compare mixed Cosmos GEN rows and both velocity readouts with PyTorch."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_cosmos_generator_block import bits, fixture_positions, reference_block, reference_norm
from version.v8.scripts.build_cosmos_action_velocity_v8 import build_circuit
from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def run_case(tmp_path, torch, depth, action_rows, action_width, banks, vision, geometry, *, release=None):
    from torch.nn import functional as F

    clean_rows, noisy_rows, patch_width = vision
    graph, config, schema = build_circuit(depth, action_rows, action_width=action_width, banks=banks,
                                          vision=vision, **geometry)
    width, prefix, kv_heads, dim = (geometry[k] for k in ("width", "prefix_rows", "kv_heads", "dim"))
    total = clean_rows + noisy_rows + action_rows
    rng = torch.Generator().manual_seed(62)

    def random(shape, scale=0.15):
        return (torch.randn(shape, generator=rng) * scale).bfloat16()

    if release is None:
        weights = {name: random(shape) for name, (shape, dtype) in schema.items() if dtype == "BF16"}
    else:
        from tests.test_v8_cosmos_action_velocity import load_released_layer_zero
        safe_open = pytest.importorskip("safetensors").safe_open
        weights = load_released_layer_zero(torch, release, schema)
        directory = Path(release)
        locations = json.loads((directory / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        for name in ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias"):
            with safe_open(directory / locations[name], framework="pt", device="cpu") as file:
                weights[name] = file.get_tensor(name)
    inv = 1 / 100000000.0 ** (torch.arange(0, dim, 2).float() / dim)
    raw = {name: bits(torch, value) for name, value in weights.items()}
    raw["inv_freq"] = inv.numpy()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)

    def assign(name, value):
        view(name, np.uint16)[:] = bits(torch, value)

    def observed(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    def linear(name, value):
        return F.linear(value.double(), weights[f"{name}.weight"].double(),
                        weights[f"{name}.bias"].double()).float().bfloat16()

    ids = torch.arange(action_rows, dtype=torch.int32) % banks

    def indexed(name, value):
        output = torch.bmm(value.unsqueeze(1).double(), weights[f"{name}.weight"][ids].double())
        return output.squeeze(1).float().bfloat16() + weights[f"{name}.bias"][ids]

    inputs = dict(clean_vision=random((clean_rows, width)), noisy_vision_patches=random((noisy_rows, patch_width)),
                  vision_timestep=random((noisy_rows, width), 0.1), actions=random((action_rows, action_width)),
                  timestep_embedding=random((action_rows, width), 0.1))
    for name, value in inputs.items():
        assign(name, value)
    p = fixture_positions(torch, prefix, total, True)
    view("positions", np.int32)[:] = p.numpy()
    view("domains", np.int32)[:] = ids.numpy()
    view("ranges", np.int32)[:] = [0, prefix + total, prefix + total, prefix + total]
    vision_input = linear("proj_in", inputs["noisy_vision_patches"]) + inputs["vision_timestep"]
    action_input = (indexed("ingress", inputs["actions"]) + weights["modality_bias"]) + inputs["timestep_embedding"]
    joint = torch.cat((inputs["clean_vision"], vision_input, action_input))
    x = joint
    for i in range(depth):
        ns = f"layer_{i}." if depth > 1 else ""
        k, v = (random((prefix, kv_heads, dim)) for _ in range(2))
        assign(ns + "prefix_key", k.reshape(prefix, -1))
        assign(ns + "prefix_value", v.reshape(prefix, -1))
        layer = {key: weights[ns + key] for key in PUBLISHED}
        layer["inv_freq"] = inv
        x = reference_block(torch, x, k, v, p, dict(rows=total, **geometry), layer)["output"]
    x = reference_norm(torch, x, weights["norm_moe_gen.weight"])
    expected_vision = linear("proj_out", x[clean_rows:clean_rows + noisy_rows])
    expected_action = indexed("readout", x[-action_rows:])
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(bits(torch, observed("joint_input")), bits(torch, joint))
    torch.testing.assert_close(observed("vision_velocity"), expected_vision, atol=0.002, rtol=0.012)
    torch.testing.assert_close(observed("velocity"), expected_action, atol=0.002, rtol=0.012)
    baseline = {name: view(name, np.uint16).copy() for name in ("vision_velocity", "velocity")}
    assign("clean_vision", -inputs["clean_vision"])
    assert run(arena, len(arena)) == 0
    for name, original in baseline.items():
        assert np.any(view(name, np.uint16) != original)
    assign("clean_vision", inputs["clean_vision"])
    assert run(arena, len(arena)) == 0
    for name, original in baseline.items():
        np.testing.assert_array_equal(view(name, np.uint16), original)

    return {name: float((observed(name).float() - expected.float()).abs().max())
            for name, expected in (("vision_velocity", expected_vision), ("velocity", expected_action))}


def test_generated_joint_vision_and_action_velocity(tmp_path):
    torch = pytest.importorskip("torch")
    geometry = dict(width=18, heads=4, kv_heads=2, dim=6, inner=19, prefix_rows=3, axis_pairs=(1, 1))
    run_case(tmp_path, torch, 2, 5, 7, 3, (2, 3, 8), geometry)


def test_released_joint_vision_and_action_velocity(tmp_path):
    release = os.environ.get("CK_COSMOS_GENERATOR_WEIGHT_DIR")
    if not release:
        pytest.skip("pinned Cosmos generator weights are required")
    torch = pytest.importorskip("torch")
    geometry = dict(width=2048, heads=16, kv_heads=8, dim=128, inner=9216, prefix_rows=3, axis_pairs=(20, 20))
    print(run_case(tmp_path, torch, 1, 4, 64, 32, (1, 2, 192), geometry, release=release), flush=True)
