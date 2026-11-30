"""Generated action ingress, stacked GEN transformer and final velocity readout."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_cosmos_generator_block import bits, fixture_positions, reference_block, reference_norm
from version.v8.scripts.build_cosmos_action_velocity_v8 import build_circuit
from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def run_case(folder, torch, depth, rows, action_width, banks, geometry, weights, schema):
    graph, config, _ = build_circuit(depth, rows, action_width=action_width, banks=banks, **geometry)
    width, prefix, kv_heads, dim = (geometry[k] for k in ("width", "prefix_rows", "kv_heads", "dim"))
    rng = torch.Generator().manual_seed(391)

    def random(shape, scale):
        return (torch.randn(shape, generator=rng) * scale).bfloat16()

    actions = random((rows, action_width), 0.2)
    time = random((1, width), 0.1).expand(rows, -1).contiguous()
    positions = fixture_positions(torch, prefix, rows, "axis_pairs" in geometry)
    ids = torch.arange(rows, dtype=torch.int32) % banks
    inv = 1 / 100000000.0 ** (torch.arange(0, dim, 2).float() / dim)
    raw = {key: bits(torch, value) for key, value in weights.items()}
    raw["inv_freq"] = inv.numpy()
    run, arena, view, _ = compile_checked_weight_graph(folder, graph, raw, schema, source_config=config)

    def native(name, dtype=np.uint16):
        return view(name, dtype)

    def observed(name):
        return (native(name).astype(np.uint32) << 16).view(np.float32)

    def project(name, values, *, exact_reduction=False):
        banked = weights[name + ".weight"][ids]
        left = values.unsqueeze(1)
        if exact_reduction:
            dot = torch.bmm(left.double(), banked.double()).float().bfloat16()
        else:
            dot = torch.bmm(left, banked)
        return dot.squeeze(1) + weights[name + ".bias"][ids]

    native("actions")[:] = bits(torch, actions)
    native("timestep_embedding")[:] = bits(torch, time)
    native("positions", np.int32)[:] = positions.numpy()
    native("domains", np.int32)[:] = ids.numpy()
    native("ranges", np.int32)[:] = [0, prefix + rows, prefix + rows, prefix + rows]

    embedded = project("ingress", actions) + weights["modality_bias"]
    hidden = embedded + time
    caches = []
    for index in range(depth):
        ns = f"layer_{index}." if depth > 1 else ""
        key = random((prefix, kv_heads, dim), 0.18)
        value = random((prefix, kv_heads, dim), 0.18)
        for name, tensor in (("prefix_key", key), ("prefix_value", value)):
            source = bits(torch, tensor.reshape(prefix, -1))
            native(ns + name)[:] = source
            caches.append((ns + name, source))
        block = {key: weights[ns + key] for key in PUBLISHED}
        block["inv_freq"] = inv
        hidden = reference_block(torch, hidden, key, value, positions,
                                 dict(rows=rows, **geometry), block)["output"]
    reference = project("readout", reference_norm(torch, hidden, weights["norm_moe_gen.weight"]))
    assert run(arena, len(arena)) == 0
    exact_embedding = project("ingress", actions, exact_reduction=True) + weights["modality_bias"]
    np.testing.assert_array_equal(native("action_embedding"), bits(torch, exact_embedding))
    np.testing.assert_allclose(observed("action_embedding"), embedded.float().numpy(), rtol=0, atol=1e-4)
    np.testing.assert_allclose(observed("velocity"), reference.float().numpy(), atol=0.021, rtol=0.04)
    baseline = native("velocity").copy()
    max_abs = float(np.max(np.abs(observed("velocity") - reference.float().numpy())))
    native("domains", np.int32)[-1] = banks
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(native("velocity"), baseline)
    native("domains", np.int32)[:] = ids.numpy()
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(native("velocity"), baseline)
    for name, expected in caches:
        np.testing.assert_array_equal(native(name), expected)
    return max_abs


def test_generated_three_layer_action_velocity(tmp_path):
    torch = pytest.importorskip("torch")
    geometry = dict(width=18, heads=4, kv_heads=2, dim=6, inner=19, prefix_rows=3, axis_pairs=(1, 1))
    depth, rows, action_width, banks = 3, 5, 7, 3
    _, _, schema = build_circuit(depth, rows, action_width=action_width, banks=banks, **geometry)
    rng = torch.Generator().manual_seed(62)
    weights = {name: (torch.randn(shape, generator=rng) * 0.15).bfloat16()
               for name, (shape, dtype) in schema.items() if dtype == "BF16"}
    assert run_case(tmp_path, torch, depth, rows, action_width, banks, geometry, weights, schema) < 0.002


def load_released_layer_zero(torch, directory, schema):
    import json

    safe_open = pytest.importorskip("safetensors").safe_open
    path = Path(directory)
    index_path = path / "diffusion_pytorch_model.safetensors.index.json"
    assert hashlib.sha256(index_path.read_bytes()).hexdigest() == (
        "504ed8bf62349b2d0b6a8923a76157b670585da026d00d4d82a667ab02d3afda")
    index = json.loads(index_path.read_text())["weight_map"]
    published = {name: "layers.0." + value for name, value in PUBLISHED.items()}
    published.update({
        "ingress.weight": "action_proj_in.fc.weight", "ingress.bias": "action_proj_in.bias.weight",
        "readout.weight": "action_proj_out.fc.weight", "readout.bias": "action_proj_out.bias.weight",
        "modality_bias": "action_modality_embed", "norm_moe_gen.weight": "norm_moe_gen.weight",
    })
    hashes = {
        "diffusion_pytorch_model-00001-of-00002.safetensors": "99b0ff1f9dbdcb497fac16cbc0ebe33dee19653b4c182fa0d474433dcc845206",
        "diffusion_pytorch_model-00002-of-00002.safetensors": "1842fefdacd0dcbb8ab543b59848a0b696e0c9634676bc76db9e0c971fe328d5",
    }
    weights = {}
    for shard in sorted({index[key] for key in published.values()}):
        with (path / shard).open("rb") as artifact:
            assert hashlib.file_digest(artifact, "sha256").hexdigest() == hashes[shard], shard
        with safe_open(path / shard, framework="pt", device="cpu") as source:
            for name, key in published.items():
                if index[key] == shard:
                    weights[name] = source.get_tensor(key).reshape(schema[name][0])
    return weights


def test_released_action_velocity_boundary(tmp_path):
    directory = os.environ.get("CK_COSMOS_GENERATOR_WEIGHT_DIR")
    if not directory:
        pytest.skip("pinned Cosmos generator weights are required")
    torch = pytest.importorskip("torch")
    geometry = dict(width=2048, heads=16, kv_heads=8, dim=128, inner=9216, prefix_rows=3, axis_pairs=(20, 20))
    depth, rows, action_width, banks = 1, 32, 64, 32
    _, _, schema = build_circuit(depth, rows, action_width=action_width, banks=banks, **geometry)
    weights = load_released_layer_zero(torch, directory, schema)
    error = run_case(tmp_path, torch, depth, rows, action_width, banks, geometry, weights, schema)
    print(f"released action velocity max absolute error {error:.8g}")
