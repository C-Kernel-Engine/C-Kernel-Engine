"""Small generated encoder against independent dense patch and rotary math."""

import json
import math

import numpy as np
import pytest

from tests.vision_checkpoint_xray import certify, check_fault, check_rmsnorm_reductions, checkpoint_fixture

from version.v8.scripts.build_pixtral_encoder_v8 import patch_encoder
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def test_grid_encoder(tmp_path):
    g = patch_encoder(8, 12, 2, 16, 2, 24, 1, 12, 2, 1e-5)
    rng = np.random.default_rng(91)
    weights, loader = checkpoint_fixture(tmp_path, g, "pixtral", rng, dict(C=16, M=2, P=2, D=8, T=24, W=6))
    fn, arena, view, loaded = compile_checked_weight_graph(tmp_path, g.circuit, None, g.weights, weight_loader=loader)
    x = rng.integers(0, 256, size=(8, 12, 3)).astype("f")
    view("input")[:] = x.reshape(-1, 3)
    assert fn(arena, len(arena)) == 0
    check_rmsnorm_reductions(tmp_path, view, weights.__getitem__, 1e-5, 1)
    # In a copied view, model the old FP32 accumulator on identical inputs.
    raw = view("embedded")
    total = np.add.accumulate(raw * raw, axis=1, dtype=np.float32)[:, -1:]
    inverse = np.float32(1) / np.sqrt(total / np.float32(raw.shape[1]) + np.float32(1e-5))
    alternate = (raw * inverse) * weights["v.pre_ln.weight"]

    def alternate_view(name):
        return alternate if name == "pre" else view(name)

    with pytest.raises(AssertionError, match="pre: RMSNorm differs"):
        check_rmsnorm_reductions(tmp_path, alternate_view, weights.__getitem__, 1e-5, 1)
    w = {key: a.astype("d") for key, a in weights.items()}

    def windows(a):
        return np.stack(
            [a[y : y + 2, x : x + 2].ravel() for y in range(0, len(a), 2) for x in range(0, a.shape[1], 2)]
        )

    def norm(a, key):
        return a * w[key + ".weight"] / np.sqrt(np.mean(a * a, axis=1, keepdims=True) + 1e-5)

    def linear(a, key):
        return a @ w["v.blk.0." + key + ".weight"].T

    def heads(a):
        return a.reshape(24, 2, 8).transpose(1, 0, 2)

    def rotate(a):
        phase = np.concatenate([np.outer(w[k + ".positions"], w[k + ".frequencies"]) for k in "yx"], axis=1)
        z = heads(a)
        pair = (z[..., ::2] + 1j * z[..., 1::2]) * np.exp(1j * phase)
        return np.stack((pair.real, pair.imag), -1).reshape(z.shape)

    patches = windows(x @ w["rgb.weight"].T + w["rgb.bias"])
    pre = norm(patches @ w["v.patch_embd.weight"].T, "v.pre_ln")
    u = norm(pre, "v.blk.0.ln1")
    q, k = (rotate(linear(u, "attn_" + role)) for role in "qk")
    scores = q @ k.transpose(0, 2, 1) / math.sqrt(8)
    att = np.exp(scores - scores.max(axis=-1, keepdims=True))
    ctx = att / att.sum(axis=-1, keepdims=True) @ heads(linear(u, "attn_v"))
    skip = pre + linear(ctx.transpose(1, 0, 2).reshape(24, 16), "attn_out")
    u = norm(skip, "v.blk.0.ln2")
    gate = linear(u, "ffn_gate")
    post = norm(skip + linear(gate / (1 + np.exp(-gate)) * linear(u, "ffn_up"), "ffn_down"), "mm.input_norm")
    hidden = windows(post.reshape(4, 6, 16)) @ w["mm.patch_merger.weight"].T @ w["mm.1.weight"].T
    out = (hidden * (1 + np.vectorize(math.erf)(hidden / math.sqrt(2))) / 2) @ w["mm.2.weight"].T
    expected = np.insert(out, 3, w["v.token_embd.img_break"], axis=0)
    certify(tmp_path, loaded, view, {
        "normalized": (x @ w["rgb.weight"].T + w["rgb.bias"]).reshape(-1, 3),
        "embedded": patches @ w["v.patch_embd.weight"].T, "pre": pre,
        "block0_q_rot": q.transpose(1, 0, 2).reshape(24, 16),
        "block0_context": ctx.transpose(1, 0, 2).reshape(24, 16),
        "post": post, "projected": out, "output": expected,
    }, 2e-5)
    np.testing.assert_allclose(view("output"), expected, atol=2e-5, rtol=2e-5)
    check_fault(tmp_path, "block0_q_rot", "rope_pairwise_rows_f32_checked")
    assert loaded is not None
    assert json.loads((tmp_path / "execution-bindings.json").read_text())["ports"]["output"]["shape"] == [
        7,
        12,
    ]


@pytest.mark.parametrize("height", [0, 7, 10, 516])
def test_incomplete_geometry(height):
    with pytest.raises(ValueError):
        patch_encoder(height, 8, 2, 8, 2, 16, 1, 12, 2, 1e-5)


def test_reject_nonlocal_and_malformed_image():
    from server.session_image import ImageEncoder, image_parts
    from types import SimpleNamespace

    for url in ("https://example.invalid/image", "data:image/x-portable-pixmap;base64,?"):
        with pytest.raises(ValueError):
            image_parts([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "hi"}])
    spec = SimpleNamespace(size=(1, 1), input={"elements": 3})
    for payload in (b"P6\n1 1\n255\n12", b"P6\n2 1\n255\n123", b"P6\n1 1\n255\n1234"):
        with pytest.raises(ValueError):
            ImageEncoder.encode(spec, payload)
