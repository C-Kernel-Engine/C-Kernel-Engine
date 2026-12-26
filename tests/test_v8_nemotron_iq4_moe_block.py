"""Check the connected generated Nemotron-H MoE block using packed weights."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_routed_relu2_iq4_nl import CODEBOOK, unpack
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.nemotron_iq4_moe_block_v8 import GGUFError, MoEBlock, build_block, read_block


def decode_q8(packed, shape):
    blocks = packed.reshape(-1, 34)
    scales = blocks[:, :2].copy().view("<f2").astype(np.float32)
    return (scales * blocks[:, 2:].view(np.int8)).reshape(shape)


def dot(x, weight):
    return (x.astype(np.float64) @ weight.astype(np.float64).T).astype(np.float32)


def q8_blocks(x):
    blocks = x.reshape(-1, 32)
    peak = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scale = (peak / np.float32(127)).astype(np.float16).astype(np.float32)
    inverse = np.divide(np.float32(127), peak, out=np.zeros_like(peak), where=scale != 0)
    codes = np.clip(np.rint(blocks * inverse), -127, 127).astype(np.int8)
    return codes, scale


def quantized_rows(x):
    codes, scale = q8_blocks(x)
    return (codes * scale).reshape(x.shape)


def iq4_q8_projection(x, weight, shape):
    codes, scale = q8_blocks(x)
    blocks = weight.reshape(shape[0], shape[1] // 32, 18)
    wscale = blocks[..., :2].copy().view("<f2")[..., 0].astype(np.float32)
    nibbles = blocks[..., 2:]
    table = np.asarray(CODEBOOK, dtype=np.int32)
    decoded = table[np.concatenate((nibbles & 15, nibbles >> 4), axis=-1)]
    dots = np.sum(decoded * codes, axis=-1, dtype=np.int32).astype(np.float32)
    return np.cumsum(dots * (wscale * scale[:, 0]), axis=1, dtype=np.float32)[:, -1]


def check_block(folder, m, weights, x, *, require_bias_effect=False, q8_activations=False):
    graph, config, schema = build_block(len(x), m, q8_activations=q8_activations)
    prepare = quantized_rows if q8_activations else lambda y: y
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
    order = np.argsort(-corrected, axis=1, kind="stable")
    ids = order[:, :m.top_k]
    if m.top_k < corrected.shape[1]:
        ranked = np.take_along_axis(corrected, order, axis=1)
        margin = ranked[:, m.top_k - 1] - ranked[:, m.top_k]
        print(f"minimum corrected top-k margin={margin.min():.9g}")
    if require_bias_effect:
        unbiased = np.argsort(-scores, axis=1, kind="stable")[:, :m.top_k]
        assert np.any(np.sort(unbiased, axis=1) != np.sort(ids, axis=1))
    routes = np.take_along_axis(scores, ids, axis=1)
    routes = routes / routes.sum(axis=1, keepdims=True) * np.float32(m.scale)

    projection_input = norm
    if q8_activations:
        # Check the norm independently, then give both projection paths identical inputs.
        # A last-bit change in the norm can move an input across a quantizer midpoint.
        np.testing.assert_allclose(view("moe_norm"), norm, atol=2e-5, rtol=5e-5)
        projection_input = view("moe_norm").copy()
    routed = np.zeros_like(x)
    for row, selected in enumerate(ids):
        for e, coefficient in zip(selected, routes[row]):
            offset = int(e) * m.width * m.inner // 32 * 18
            count = m.width * m.inner // 32 * 18
            up = get("ffn_up_exps.weight")[offset:offset + count]
            down = get("ffn_down_exps.weight")[offset:offset + count]
            up_shape, down_shape = (m.inner, m.width), (m.width, m.inner)
            if q8_activations:
                expand = iq4_q8_projection(projection_input[row], up, up_shape)
                activation = np.square(np.maximum(expand, 0))
                contracted = iq4_q8_projection(activation, down, down_shape)
            else:
                expand = dot(projection_input[row], unpack(up, up_shape))
                activation = np.square(np.maximum(expand, 0))
                contracted = dot(activation, unpack(down, down_shape))
            routed[row] += coefficient * contracted

    up = decode_q8(get("ffn_up_shexp.weight"), (m.shared, m.width))
    down = decode_q8(get("ffn_down_shexp.weight"), (m.width, m.shared))
    shared_up = dot(prepare(projection_input), up)
    activation = np.square(np.maximum(shared_up, 0))
    shared_input = view("shared_activation").copy() if q8_activations else activation
    shared = dot(prepare(shared_input), down)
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


def synthetic_block(rows):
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
    return geometry, weights, x


@pytest.mark.parametrize("rows", [1, 2])
def test_generated_nemotron_iq4_moe_block(rows, tmp_path):
    check_block(tmp_path / "build", *synthetic_block(rows), require_bias_effect=True)


def test_generated_nemotron_iq4_moe_q8_activations(tmp_path):
    fixture = synthetic_block(2)
    plain = check_block(tmp_path / "fp32", *fixture, require_bias_effect=True)
    packed = check_block(tmp_path / "q8", *fixture, require_bias_effect=True, q8_activations=True)
    assert not np.allclose(packed, plain, atol=2e-5, rtol=5e-5)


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
    check_block(tmp_path / "q8", geometry, weights, x, q8_activations=True)


def test_router_cutoff_and_fixed_expert_replay(tmp_path):
    """Perturb a gate just across top-k, then pin selection via correction bias.

    The selector ranks corrected probabilities but mixes original probabilities.
    Keeping the changed expert outside the fixed set isolates the routing effect.
    All three executions use the same packed experts and generated block.
    """
    m, weights, x = synthetic_block(1)
    gate = weights["blk.1.ffn_gate_inp.weight"]
    bias = weights["blk.1.exp_probs_b.bias"]
    gate.fill(0)
    bias[:] = [0.2, 0.18, 0.16, 0.14, 0.12, 0, -1e-6, -0.1]
    baseline = check_block(tmp_path / "base", m, weights, x)
    # Change only expert 6. Choose a well-conditioned component of the
    # independent RMS-normalized input to give a positive 8e-6 gate logit.
    wide = x[0].astype(np.float64)
    normalized = wide / np.sqrt(np.mean(wide ** 2) + m.epsilon) * weights["blk.1.attn_norm.weight"]
    column = np.argmax(np.abs(normalized))
    gate[6, column] = 8e-6 / normalized[column]
    natural = check_block(tmp_path / "natural", m, weights, x)
    assert not np.array_equal(baseline, natural)
    bias[6] = -0.1
    fixed = check_block(tmp_path / "fixed", m, weights, x)
    np.testing.assert_array_equal(fixed, baseline)
