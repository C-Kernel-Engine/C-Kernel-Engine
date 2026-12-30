"""Generated tensor blocks vs independent NumPy formulas, without model downloads."""

import copy
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from version.v8.dsl_compiler.tensor_blocks import expand
from version.v8.scripts.run_tensor_blocks_v8 import (
    compile_blocks,
    read_weights,
    read_pcm,
)
from version.v8.scripts.strict_json_v8 import load_unique_json
from version.v8.scripts.tzf_weights_v8 import load_tzf

V8 = Path(__file__).resolve().parents[1] / "version/v8"
CIRCUIT = V8 / "circuits/zipformer_1s.json"
WAV = V8 / "test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav"


def close(actual, expected):
    np.testing.assert_allclose(
        actual, np.asarray(expected).reshape(-1), rtol=2e-5, atol=2e-5
    )


def test_generated_sequence(tmp_path):
    doc = load_unique_json(CIRCUIT)
    rng = np.random.default_rng(42)
    w = {}
    for key, (storage, n) in doc["tensor_storage"].items():
        if key in doc["zero_weights"]:
            w[key] = np.zeros(n, "f")
        elif storage == "i8":
            w[key] = rng.integers(-128, 128, n, dtype=np.int8)
        else:
            w[key] = rng.uniform(-0.02, 0.02, n).astype("f")
            if key.endswith(":scale"):
                w[key] = np.abs(w[key]) * 0.1
    # Force repeated non-blank outputs to exercise all symbol slots.
    w["joiner.output_linear.bias"][7] = 100
    observe = "conv0 s0 point hidden pre_norm norm pos0 z00q z00p z00probs z00a1in z00a1hidden z00c1in z00c1gate z00c1depth z00f2 z00mid skip1 pooled1 joint0 joiner0".split()
    fn, arena, v, _ = compile_blocks(tmp_path, doc, w, observe=observe)
    v("pcm")[:] = read_pcm(WAV, 16000, 16000)
    assert fn(arena, len(arena)) == 0
    assert np.all(v("tokens") == 7)
    close(v("joiner0"), np.tanh(v("joint0")))
    for src, dst, shift, offset in [
        ("conv0", "s0", 1, 0.3132617),
        ("point", "hidden", 4, 0.035),
    ]:
        x = v(src)
        close(v(dst), np.logaddexp(x - shift, 0) - 0.08 * x - offset)
    x = v("pre_norm").reshape(-1, 192)
    bias = w["encoder_embed.out_norm.bias"]
    close(
        v("norm"),
        x
        * np.exp(w["encoder_embed.out_norm.log_scale"])
        / np.sqrt(((x - bias) ** 2).mean(1, keepdims=True)),
    )
    rows = np.arange(-45, 46)[:, None]
    theta = np.arctan(
        np.sign(rows) * np.sqrt(48) * np.log1p(abs(rows) / np.sqrt(48)) * 2 * np.pi / 48
    )
    z = np.exp(1j * theta * np.arange(1, 25))
    pos = np.stack([z.real, z.imag], axis=-1).reshape(91, 48)
    pos[:, -1] = 1
    close(v("pos0"), pos)
    key = "encoder.encoders.0.layers.0."
    # Padded 48-column position projection and a full three-group projection.
    for source, dst, stem, width in [
        ("pos0", "z00p", "linear_pos", 48),
        ("embedding", "z00q", "in_proj", 192),
    ]:
        base = key + "self_attn_weights." + stem
        codes = w[base + ".weight:codes"].view(np.uint8)
        q = (
            np.stack([codes % 16, codes // 16], axis=-1).reshape(-1, 64).astype(float)
            - 8
        )
        dense = (q * w[base + ".weight:scale"][:, None]).reshape(
            -1, 64 * ((width + 63) // 64)
        )
        close(
            v(dst),
            v(source).reshape(-1, width) @ dense[:, :width].T
            + w.get(base + ".bias", 0),
        )
    q, k, p = np.split(v("z00q").reshape(46, 272), [128, 256], axis=1)
    scores = np.einsum("ihd,jhd->hij", q.reshape(46, 4, 32), k.reshape(46, 4, 32))
    idx = 45 + np.arange(46)[None, :] - np.arange(46)[:, None]
    scores += np.einsum(
        "ihd,ijhd->hij", p.reshape(46, 4, 4), v("z00p").reshape(91, 4, 4)[idx]
    )
    probs = np.exp(scores - scores.max(2, keepdims=True))
    probs /= probs.sum(2, keepdims=True)
    close(v("z00probs"), probs)
    close(
        v("z00a1hidden"),
        np.einsum("hij,jhd->ihd", probs, v("z00a1in").reshape(46, 4, 12)),
    )
    x, g = np.split(v("z00c1in").reshape(46, -1), 2, axis=1)
    y = x / (1 + np.exp(-g))
    close(v("z00c1gate"), y)
    base = key + "conv_module1.depthwise_conv."

    def conv(prefix, size, pad):
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(y, (pad, (0, 0))), size, axis=0
        )
        return (windows * w[base + prefix + ".weight"].reshape(192, size)).sum(-1) + w[
            base + prefix + ".bias"
        ]

    gain = w[base + "chunkwise_conv_scale"].reshape(2, 192, 31)
    factor = np.ones_like(y)
    factor[:31] += gain[0].T
    factor[-31:] += gain[1].T
    close(
        v("z00c1depth"),
        conv("causal_conv", 16, (15, 0))
        + factor * conv("chunkwise_conv", 31, (15, 15)),
    )
    a = v("embedding").reshape(46, 192)
    close(
        v("z00mid"),
        a + (v("z00f2").reshape(46, 192) - a) * w[key + "bypass_mid.bypass_scale"],
    )
    x = np.pad(v("stack0").reshape(46, 192), ((0, 0), (0, 64)))
    close(v("skip1"), x)
    q = np.exp(w["encoder.encoders.1.downsample.bias"])
    close(v("pooled1"), np.einsum("ijk,j->ik", x.reshape(23, 2, 256), q / q.sum()))
    assert fn(arena, len(arena) - 1) != 0
    v("pcm")[-1] = np.nan
    assert fn(arena, len(arena)) != 0


def test_invalid_blocks():
    doc = load_unique_json(CIRCUIT)
    for field, value in [
        ("entry", "absent"),
        ("tensor_blocks_version", 2),
        ("outputs", ["missing"]),
    ]:
        with pytest.raises((KeyError, ValueError)):
            expand(dict(doc, **{field: value}))
    invalid = copy.deepcopy(doc)
    invalid["block_types"]["encoder"]["instructions"] = [dict(use="encoder", bind={})]
    with pytest.raises(ValueError, match="recursive"):
        expand(invalid)
    doc["tensor_storage"]["encoder_embed.conv.0.weight"] = ["i8", 72]
    with pytest.raises(ValueError, match="invalid storage"):
        expand(doc)


def test_bad_archive():
    empty = b"TZF3" + bytes(16)
    for bad in (
        b"",
        b"TZF7",
        empty[:-1],
        empty + b"x",
        b"TZF3" + struct.pack("<I", 2**31),
    ):
        with pytest.raises(ValueError):
            load_tzf(bad)


def test_published_sequence(tmp_path):
    archive = os.getenv("CK_TZF3_ARCHIVE")
    if not archive:
        pytest.skip("CK_TZF3_ARCHIVE not configured")
    doc = load_unique_json(CIRCUIT)
    weights, _ = read_weights(doc, Path(archive))
    fn, arena, v, _ = compile_blocks(tmp_path, doc, weights)
    # Upstream encode_full + greedy search on independent one-second windows.
    expected = [
        [],
        [122, 481, 63, 255, 89, 321, 1008, 195, 5],
        [164, 632, 53, 88, 251, 1000, 995, 993, 1012, 5],
        [99, 193, 488, 828, 5],
        [],
        [197, 93, 61, 976, 127, 353],
    ]
    for i, ids in enumerate(expected):
        v("pcm")[:] = read_pcm(WAV, 16000, i * 16000)
        assert fn(arena, len(arena)) == 0
        actual = v("tokens")
        assert actual[actual != 0].tolist() == ids
