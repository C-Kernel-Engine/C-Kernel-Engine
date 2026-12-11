"""Check the connected generated Nemotron-H MoE block using packed weights."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_routed_relu2_iq4_nl import unpack
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.nemotron_iq4_moe_block_v8 import GGUFError, MoEBlock, build_block, read_block


def decode_q8(packed, shape):
    blocks = packed.reshape(-1, 34)
    scales = blocks[:, :2].copy().view("<f2").astype(np.float32)
    return (scales * blocks[:, 2:].view(np.int8)).reshape(shape)


def dot(x, weight):
    return (x.astype(np.float64) @ weight.astype(np.float64).T).astype(np.float32)


def check_block(folder, m, weights, x, *, require_bias_effect=False):
    graph, config, schema = build_block(len(x), m)
    folder.mkdir()
    run, arena, view, _ = compile_checked_weight_graph(
        folder, graph, weights, schema, source_config=config,
    )
    get = lambda suffix: weights["blk.1." + suffix]
    view("hidden")[:] = x
    assert run(arena, len(arena)) == 0

    wide = x.astype(np.float64)
    norm = (wide / np.sqrt(np.mean(wide * wide, axis=1, keepdims=True) + m.epsilon)
            * get("attn_norm.weight")).astype(np.float32)
    logits = dot(norm, get("ffn_gate_inp.weight"))
    scores = (1 / (1 + np.exp(-logits.astype(np.float64)))).astype(np.float32)
    corrected = scores + get("exp_probs_b.bias")
    ids = np.argsort(-corrected, axis=1, kind="stable")[:, :m.top_k]
    if require_bias_effect:
        unbiased = np.argsort(-scores, axis=1, kind="stable")[:, :m.top_k]
        assert np.any(np.sort(unbiased, axis=1) != np.sort(ids, axis=1))
    routes = np.take_along_axis(scores, ids, axis=1)
    routes = routes / routes.sum(axis=1, keepdims=True) * np.float32(m.scale)

    routed = np.zeros_like(x)
    for row, selected in enumerate(ids):
        for e, coefficient in zip(selected, routes[row]):
            offset = int(e) * m.width * m.inner // 32 * 18
            count = m.width * m.inner // 32 * 18
            up = unpack(get("ffn_up_exps.weight")[offset:offset + count], (m.inner, m.width))
            down = unpack(get("ffn_down_exps.weight")[offset:offset + count], (m.width, m.inner))
            activation = np.square(np.maximum(dot(norm[row], up), 0))
            routed[row] += coefficient * dot(activation, down)

    up = decode_q8(get("ffn_up_shexp.weight"), (m.shared, m.width))
    down = decode_q8(get("ffn_down_shexp.weight"), (m.width, m.shared))
    shared_up = dot(norm, up)
    activation = np.square(np.maximum(shared_up, 0))
    shared = dot(activation, down)
    block = (routed + shared) + x
    np.testing.assert_array_equal(view("indices", np.int32), ids)
    for name, expected in {
        "moe_norm": norm, "logits": logits, "route_weights": routes, "routed": routed,
        "shared_up": shared_up, "shared_activation": activation, "shared": shared, "block_out": block,
    }.items():
        actual = view(name)
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=5e-5, err_msg=name)
        print(f"{name}: max_abs={np.max(np.abs(actual - expected)):.9g}")
    assert np.any(shared) and np.any(routed)
    assert np.max(np.abs(block - x)) > 1e-4
    return view("block_out").copy()


@pytest.mark.parametrize("rows", [1, 2])
def test_generated_nemotron_iq4_moe_block(rows, tmp_path):
    rng = np.random.default_rng(128)
    geometry = MoEBlock(64, 32, 96, 8, 6, 2.5, 1e-5)
    weights = {}
    for name, (shape, storage) in geometry.declarations(1).items():
        if storage == "F32":
            weights[name] = rng.normal(0.1, 0.2, shape).astype("f4")
        else:
            block_bytes = 18 if storage == "IQ4_NL" else 34
            blocks = rng.integers(0, 256, (int(np.prod(shape)) // 32, block_bytes), dtype=np.uint8)
            blocks[:, :2] = np.array([0.00048828125], dtype="<f2").view(np.uint8)
            weights[name] = blocks.ravel()
    weights["blk.1.exp_probs_b.bias"] = np.linspace(-0.8, 0.8, 8, dtype=np.float32)
    x = rng.normal(0, 0.1, (rows, geometry.width)).astype(np.float32)
    check_block(tmp_path / "build", geometry, weights, x, require_bias_effect=True)


def test_released_nemotron_iq4_moe_block(tmp_path):
    directory = os.environ.get("CK_NEMOTRON35_IQ4_BLOCK")
    if not directory:
        pytest.skip("CK_NEMOTRON35_IQ4_BLOCK is not configured")
    root = Path(directory)
    payload = root / "iq4-block1.bin"
    with payload.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "1826d696ac3dff7e0f6b98ac4612f82011f693a410cf8b5c8d0b69b65b8347b8"
        )
    header = root / "IQ4_NL.header"
    start = 1458470368
    with pytest.raises(GGUFError, match="truncated payload span"):
        read_block(header, payload=payload, payload_start=start + 1)
    geometry, weights = read_block(header, payload=payload, payload_start=start)
    assert (geometry.width, geometry.inner, geometry.shared, geometry.experts, geometry.top_k) == (
        2688, 1856, 3712, 128, 6,
    )
    x = np.random.default_rng(503).normal(0, 0.1, (1, geometry.width)).astype(np.float32)
    check_block(tmp_path / "build", geometry, weights, x)
