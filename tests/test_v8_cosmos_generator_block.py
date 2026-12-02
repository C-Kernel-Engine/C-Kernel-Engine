"""Compare the checked GEN transformer block against BF16 PyTorch math."""

import hashlib
import os
from time import perf_counter

import numpy as np
import pytest

from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED, build_circuit, build_stack
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def bits(torch, value):
    return value.contiguous().view(torch.uint16).numpy()


def reference_norm(torch, value, weight):
    value = value.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5) * weight.float()).bfloat16()


def fixture_positions(torch, prefix, rows, three_axis):
    positions = torch.arange(prefix, prefix + rows, dtype=torch.int32)
    if three_axis:
        return torch.stack((positions + 13, 2 * positions + 1400, 3 * positions + 15000), dim=-1)
    return positions


def reference_block(torch, x, prefix_key, prefix_value, positions, geometry, weights):
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    rows, heads, kv_heads, dim = (geometry[name] for name in ("rows", "heads", "kv_heads", "dim"))

    def norm(value, key):
        return reference_norm(torch, value, weights[key])

    def project(value, key):
        return F.linear(value, weights[key + "_proj.weight"])

    def rotate(value):
        if positions.ndim == 1:
            theta = positions[:, None].float() * weights["inv_freq"]
        else:
            theta = positions[:, :1].float() * weights["inv_freq"]
            for axis, pairs in enumerate(geometry["axis_pairs"], start=1):
                channels = slice(axis, 3 * pairs, 3)
                theta[:, channels] = positions[:, axis:axis + 1].float() * weights["inv_freq"][channels]
        c = theta.cos().repeat(1, 2).bfloat16()[:, None]
        s = theta.sin().repeat(1, 2).bfloat16()[:, None]
        a, b = value.chunk(2, dim=-1)
        return value * c + torch.cat((-b, a), dim=-1) * s

    h = norm(x, "input_layernorm.weight")
    q_projected = project(h, "q")
    k_projected = project(h, "k")
    q = norm(q_projected.reshape(rows, heads, dim), "q_norm.weight")
    k = norm(k_projected.reshape(rows, kv_heads, dim), "k_norm.weight")
    v = project(h, "v").reshape(rows, kv_heads, dim)
    qr, kr = rotate(q), rotate(k)
    key = torch.cat((prefix_key, kr)).repeat_interleave(heads // kv_heads, dim=1)
    value = torch.cat((prefix_value, v)).repeat_interleave(heads // kv_heads, dim=1)
    with sdpa_kernel(SDPBackend.MATH):
        attended = F.scaled_dot_product_attention(qr.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1))
    ctx = attended.transpose(0, 1).reshape(rows, heads * dim)
    residual = x + project(ctx, "o")
    up = project(norm(residual, "post_attention_layernorm.weight"), "up")
    activated = F.relu(up).square()
    return {"normalized": h, "q": q_projected, "k": k_projected, "v": v.reshape(rows, -1),
            "q_norm": q.reshape(rows, -1), "k_norm": k.reshape(rows, -1),
            "q_rotary": qr.reshape(rows, -1), "k_rotary": kr.reshape(rows, -1),
            "context": ctx, "relu2": activated, "output": residual + project(activated, "down")}


def run_case(folder, torch, geometry, weights):
    graph, config, schema = build_circuit(**geometry)
    rows, width, heads, kv_heads, dim, prefix = (
        geometry[name] for name in ("rows", "width", "heads", "kv_heads", "dim", "prefix_rows")
    )
    rng = torch.Generator().manual_seed(573)
    x = (torch.randn((rows, width), generator=rng) * 0.25).bfloat16()
    prefix_key = (torch.randn((prefix, kv_heads, dim), generator=rng) * 0.2).bfloat16()
    prefix_value = (torch.randn((prefix, kv_heads, dim), generator=rng) * 0.2).bfloat16()
    positions = fixture_positions(torch, prefix, rows, "axis_pairs" in geometry)
    position_type = np.int32
    if geometry.get("position_dtype") == "fp32":
        positions = positions.float()
        positions[:, 0] += torch.linspace(0.25, 0.75, rows)
        position_type = np.float32
    weights["inv_freq"] = 1 / 100000000.0 ** (torch.arange(0, dim, 2).float() / dim)
    raw = {name: value.numpy() if name == "inv_freq" else bits(torch, value) for name, value in weights.items()}
    run, arena, view, _ = compile_checked_weight_graph(folder, graph, raw, schema, source_config=config)
    view("input", np.uint16)[:] = bits(torch, x)
    view("positions", position_type)[:] = positions.numpy()
    view("prefix_key", np.uint16)[:] = bits(torch, prefix_key.reshape(prefix, -1))
    view("prefix_value", np.uint16)[:] = bits(torch, prefix_value.reshape(prefix, -1))
    memory = prefix + rows
    visibility = view("ranges", np.int32)
    visibility[:] = [0, memory, memory, memory]
    assert run(arena, len(arena)) == 0
    start = perf_counter()
    assert run(arena, len(arena)) == 0
    native_time = perf_counter() - start

    def oracle():
        return reference_block(torch, x, prefix_key, prefix_value, positions, geometry, weights)

    oracle()
    start = perf_counter()
    expected = oracle()
    torch_time = perf_counter() - start
    metrics = {}
    for name, value in expected.items():
        actual = (view(name, np.uint16).astype(np.uint32) << 16).view(np.float32)
        diff = actual.astype(np.float64) - value.float().numpy()
        metrics[name] = (float(np.abs(diff).max()), float(np.sqrt(np.mean(diff ** 2))))
        np.testing.assert_allclose(actual, value.float().numpy(), rtol=0.05, atol=0.012, err_msg=name)

    result = view("output", np.uint16)
    baseline = result.copy()
    visibility[:] = [prefix, memory, memory, memory]
    assert run(arena, len(arena)) == 0
    assert np.any(result != baseline)
    restricted = result.copy()
    visibility[0, 1] = memory + 1
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(result, restricted)
    visibility[:] = [0, memory, memory, memory]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(result, baseline)
    np.testing.assert_array_equal(view("prefix_key", np.uint16), bits(torch, prefix_key.reshape(prefix, -1)))
    np.testing.assert_array_equal(view("prefix_value", np.uint16), bits(torch, prefix_value.reshape(prefix, -1)))
    if positions.ndim == 2:
        bound_positions = view("positions", position_type)
        axis1 = np.arange(dim // 2) % 3 == 1
        axis1[geometry["axis_pairs"][0] * 3:] = False
        lanes = np.tile(axis1, 2)
        query = view("q_rotary", np.uint16).reshape(rows, heads, dim)
        original_query = query.copy()
        if position_type == np.float32:
            bound_positions[:] = positions.trunc().numpy()
            assert run(arena, len(arena)) == 0
            assert np.any(query != original_query)
            bound_positions[:] = positions.numpy()
        bound_positions[:, 1] += 53
        assert run(arena, len(arena)) == 0
        assert np.any(query[..., lanes] != original_query[..., lanes])
        np.testing.assert_array_equal(query[..., ~lanes], original_query[..., ~lanes])
        after_axis_change = result.copy()
        invalid = (-1, np.nan, np.inf) if position_type == np.float32 else (-1,)
        for position in invalid:
            bound_positions[-1, 2] = position
            assert run(arena, len(arena)) != 0
            np.testing.assert_array_equal(result, after_axis_change)
        bound_positions[:] = positions.numpy()
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(result, baseline)
    return metrics, native_time, torch_time


@pytest.mark.parametrize(("axis_pairs", "dtype"), [(None, "i32"), ((1, 1), "i32"), ((1, 1), "fp32")])
def test_generated_generator_block(tmp_path, axis_pairs, dtype):
    torch = pytest.importorskip("torch")
    geometry = dict(rows=4, width=15, heads=4, kv_heads=2, dim=6, inner=19, prefix_rows=3, position_dtype=dtype)
    if axis_pairs:
        geometry["axis_pairs"] = axis_pairs
    _, _, schema = build_circuit(**geometry)
    rng = torch.Generator().manual_seed(44)
    weights = {name: (torch.randn(shape, generator=rng) * 0.2).bfloat16()
               for name, (shape, dtype) in schema.items() if dtype == "BF16"}
    metrics, _, _ = run_case(tmp_path, torch, geometry, weights)
    assert metrics["normalized"] == (0.0, 0.0)


@pytest.mark.parametrize(("axis_pairs", "position_dtype"), [(None, "i32"), ((20, 20), "i32"), ((20, 20), "fp32")])
def test_released_cosmos_generator_block(tmp_path, axis_pairs, position_dtype):
    archive = os.environ.get("CK_COSMOS_LAYER_ZERO")
    if not archive:
        pytest.skip("pinned Cosmos layer-zero tensor archive is required")
    torch = pytest.importorskip("torch")
    digests = dict(zip(PUBLISHED, (
        "5108e62593080ef2cee17c65d1c18520c71c46188931c4d858ae76478038afc3",
        "464320b60fbbfc189fd68d5c0468b4e5a9283b301739b1a7b9f9d8efb3c85caf",
        "bb1176ad9b7d2f7e8d1f4aab21fc529bec43dc8a49a2f5f41d7d15e0b796bcc9",
        "c157ce9b8a7470436249e74fcccf1bd113d63f0ac9833c8c3d8eaa0af92dc030",
        "05d515156d756cc991a527820c63a290075981222f18e14dd40396ad72c799da",
        "0d864fb96398a069fde7256742f77f61a1fa80b25bbc6b8beaabf7c4454df71e",
        "3c75a872359ef7928bbc1a9b28bfad52030c0d9e8ff0bb2b56b8ce7504bb390a",
        "3e9ae2f3414d3ec7e48c5356b7b98fd4b7594a1c30bb4b0233fdce1f050eae50",
        "ecd0003b2eb4191a79cee07e8be563ecfebeed109193729c4d89eca9dbb9d73f",
        "086877bd7a82e4aafe8cb6807054fd14bf3c99cff4b9d9137afc014c6ac8976b",
    ), strict=True))
    geometry = dict(rows=4, width=2048, heads=16, kv_heads=8, dim=128, inner=9216,
                    prefix_rows=3, position_dtype=position_dtype)
    if axis_pairs:
        geometry["axis_pairs"] = axis_pairs
    weights = {}
    with np.load(archive, allow_pickle=False) as data:
        for name, published in PUBLISHED.items():
            arr = data["layers.0." + published]
            assert arr.dtype == np.uint16
            assert hashlib.sha256(arr.tobytes()).hexdigest() == digests[name]
            weights[name] = torch.from_numpy(arr.copy()).view(torch.bfloat16)
    metrics, native, oracle = run_case(tmp_path, torch, geometry, weights)
    print(dict(axis_pairs=axis_pairs, metrics=metrics, native_seconds=native, torch_seconds=oracle), flush=True)


def run_stack(folder, torch, layers, geometry, blocks, *, diagnose=False):
    graph, config, schema = build_stack(layers, **geometry)
    rows, width, dim, kv_heads, prefix = (
        geometry[name] for name in ("rows", "width", "dim", "kv_heads", "prefix_rows")
    )
    rng = torch.Generator().manual_seed(993)
    x = (torch.randn((rows, width), generator=rng) * 0.25).bfloat16()
    positions = fixture_positions(torch, prefix, rows, "axis_pairs" in geometry)
    inv = 1 / 100000000.0 ** (torch.arange(0, dim, 2).float() / dim)
    packed = {"inv_freq": inv.numpy()}
    for index, weights in enumerate(blocks):
        packed.update({f"layer_{index}.{k}": bits(torch, t) for k, t in weights.items()})
    run, arena, view, _ = compile_checked_weight_graph(folder, graph, packed, schema, source_config=config)
    view("input", np.uint16)[:] = bits(torch, x)
    view("positions", np.int32)[:] = positions.numpy()
    memory = prefix + rows
    view("ranges", np.int32)[:] = [0, memory, memory, memory]
    caches = []
    for index in range(layers):
        kv = [(torch.randn((prefix, kv_heads, dim), generator=rng) * 0.2).bfloat16() for _ in range(2)]
        for name, data in zip(("key", "value"), kv, strict=True):
            view(f"layer_{index}.prefix_{name}", np.uint16)[:] = bits(torch, data.reshape(prefix, -1))
        caches.append(kv)
    assert run(arena, len(arena)) == 0
    start = perf_counter()
    assert run(arena, len(arena)) == 0
    native = perf_counter() - start
    def oracle_stack():
        expected = []
        state = x
        for weights, (key, value) in zip(blocks, caches, strict=True):
            state = reference_block(torch, state, key, value, positions, geometry, {**weights, "inv_freq": inv})["output"]
            expected.append(state)
        return expected

    oracle_stack()
    start = perf_counter()
    expected = oracle_stack()
    oracle_time = perf_counter() - start

    def native_tensor(layer, name, shape):
        copy = view(f"layer_{layer}.{name}", np.uint16).copy().reshape(shape)
        return torch.from_numpy(copy).view(torch.bfloat16)

    def error(actual, reference):
        delta = (actual.float() - reference.float()).double()
        return float(delta.abs().max()), float(delta.square().mean().sqrt())

    metrics = []
    for index, value in enumerate(expected):
        metrics.append(error(native_tensor(index, "output", value.shape), value))
    if diagnose:
        for index in range(layers):
            state = x if not index else native_tensor(index - 1, "output", x.shape)
            key, value = caches[index]
            expected = reference_block(torch, state, key, value, positions, geometry,
                                       {**blocks[index], "inv_freq": inv})
            stages = {name: error(native_tensor(index, name, tensor.shape), tensor)
                      for name, tensor in expected.items()}
            isolated_norm = {}
            for name in ("q", "k"):
                projected = native_tensor(index, name, (rows, -1, dim))
                reference = reference_norm(torch, projected, blocks[index][name + "_norm.weight"])
                isolated_norm[name] = error(native_tensor(index, name + "_norm", projected.shape), reference)
            print(dict(layer=index + 1, same_block_input_errors=stages,
                       same_projection_input_norm_errors=isolated_norm), flush=True)
    return metrics, native, oracle_time


def test_generated_three_layer_stack(tmp_path):
    torch = pytest.importorskip("torch")
    geometry = dict(rows=4, width=18, heads=4, kv_heads=2, dim=6, inner=19, prefix_rows=3)
    _, _, schema = build_circuit(**geometry)
    rng = torch.Generator().manual_seed(32)
    blocks = [
        {name: (torch.randn(shape, generator=rng) * 0.16).bfloat16()
         for name, (shape, dtype) in schema.items() if dtype == "BF16"}
        for _ in range(3)
    ]
    metrics, _, _ = run_stack(tmp_path, torch, 3, geometry, blocks)
    assert all(max_abs <= 0.014 and rmse <= 0.0025 for max_abs, rmse in metrics), metrics


@pytest.mark.parametrize("axis_pairs", [None, (20, 20)])
def test_released_28_layer_cosmos_generator(tmp_path, axis_pairs):
    import json
    from pathlib import Path

    folder = os.environ.get("CK_COSMOS_GENERATOR_WEIGHT_DIR")
    if not folder:
        pytest.skip("pinned Cosmos generator weight directory is required")
    torch = pytest.importorskip("torch")
    safe_open = pytest.importorskip("safetensors").safe_open

    folder = Path(folder)
    hashes = {
        "config.json": "9d8f50a1d9ddef654c02980918e855ae116e2765e2bea718794e0f6d14a3615f",
        "diffusion_pytorch_model.safetensors.index.json":
            "504ed8bf62349b2d0b6a8923a76157b670585da026d00d4d82a667ab02d3afda",
        "diffusion_pytorch_model-00001-of-00002.safetensors":
            "99b0ff1f9dbdcb497fac16cbc0ebe33dee19653b4c182fa0d474433dcc845206",
        "diffusion_pytorch_model-00002-of-00002.safetensors":
            "1842fefdacd0dcbb8ab543b59848a0b696e0c9634676bc76db9e0c971fe328d5",
    }
    for filename, digest in hashes.items():
        with (folder / filename).open("rb") as artifact:
            assert hashlib.file_digest(artifact, "sha256").hexdigest() == digest, filename
    config = json.loads((folder / "config.json").read_text())
    assert config["backbone_type"] == "cosmos3_edge_nemotron_dense" and config["num_hidden_layers"] == 28
    index = json.loads((folder / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    geometry = dict(rows=2, width=2048, heads=16, kv_heads=8, dim=128, inner=9216, prefix_rows=2)
    if axis_pairs:
        geometry["axis_pairs"] = axis_pairs
    blocks = [{} for _ in range(28)]
    for shard in set(index.values()):
        with safe_open(folder / shard, framework="pt", device="cpu") as source:
            for layer, weights in enumerate(blocks):
                for name, published in PUBLISHED.items():
                    key = f"layers.{layer}.{published}"
                    if index[key] == shard:
                        weights[name] = source.get_tensor(key)
    metrics, native, oracle = run_stack(tmp_path, torch, 28, geometry, blocks, diagnose=True)
    print(dict(axis_pairs=axis_pairs, layer_errors=metrics, native_seconds=native, torch_seconds=oracle), flush=True)
    assert metrics[-1][0] <= 0.25 and metrics[-1][1] <= 0.02, metrics
