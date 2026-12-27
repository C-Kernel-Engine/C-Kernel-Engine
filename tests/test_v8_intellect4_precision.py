"""Production projection sizes with synthetic GGUF blocks and MX cache oracles."""

import json
import os

import numpy as np
import pytest

from tests.test_v8_intellect4_expert import block, REFERENCE
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.intellect4_precision import bank_graph, packed_layouts, attention_graph, ROLES

LAYOUTS = dict(packed_layouts())


def sample(fmt):
    if fmt == "q8_0":
        codes = np.arange(-16, 16, dtype=np.int8)
        return np.tile(np.r_[np.uint8([0, 36]), codes.view(np.uint8)], 8), np.tile(codes / 64.0, 8)
    if fmt == "q6_k":
        # Zero low and high planes decode to -32 before the signed scale.
        scales = np.arange(-8, 8, dtype=np.int8)
        return np.r_[np.zeros(192, np.uint8), scales.view(np.uint8), np.uint8([0, 36])], np.repeat(
            -scales.astype(float) / 2, 16
        )
    return block(fmt), np.array(json.loads(REFERENCE.read_text())[fmt])


def test_packed_inventory():
    assert len(LAYOUTS) == 10
    for profile, layers in LAYOUTS.items():
        for i in range(43):
            _, _, schema = bank_graph(profile, i, slots=256)
            assert len(schema) == 8
    assert LAYOUTS["IQ2_XS"][11][3:] == ("q6_k", "q8_0", "q8_0")


@pytest.mark.parametrize("profile,layer", [(name, 0) for name in LAYOUTS] + [("IQ2_XS", 11)])
def test_packed_bank(tmp_path, profile, layer):
    width, inner = (
        (4096, 2048)
        if profile == "IQ2_XS" or os.environ.get("CK_INTELLECT4_FULL") == "1"
        else (256, 256)
    )
    resident = 256 if profile == "Q4_K_M" and width == 256 else 6
    graph, config, schema = bank_graph(profile, layer, width=width, inner=inner, vocab=2, slots=resident)
    gate, selection, *matrices = schema
    ids = np.array([255, 31, 105, 8, 0, 93], np.int32)
    slots = ids if resident == 256 else np.array([2, 0, 3, 5, 1, 4])
    rng = np.random.default_rng(29)
    x = rng.normal(size=width).astype(np.float32) / 16
    weights = {gate: np.zeros((256, width), np.float32)}
    weights[gate][ids, 0] = np.arange(6) * 3
    if layer < 3:
        weights[selection] = np.stack((ids[::-1], ids))
    else:
        bias = np.full(256, -10, np.float32)
        bias[ids] = np.arange(6, 0, -1)
        weights[selection] = bias
    rows = {}
    for role, key, fmt in zip(ROLES, matrices, LAYOUTS[profile][layer]):
        packed, dense = sample(fmt)
        k, n = (inner, width) if role.endswith("down") else (width, inner)
        count = 1 if role.startswith("shared") else resident
        # Alternate two row patterns independently for each slot and projection.
        pattern = rng.integers(0, 2, (count, n))
        variants = np.array([np.zeros_like(packed), packed])
        weights[key] = np.repeat(variants[pattern], k // 256, axis=-2).ravel().view(np.int8)
        rows[role] = (np.tile(dense, k // 256), pattern)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, schema, source_config=config
    )
    view("hidden")[:] = x
    view("lookup", "int32").fill(-1)
    view("lookup", "int32")[ids] = slots
    if layer < 3:
        view("tokens", "int32")[0] = 1
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("indices", "int32")[0], ids)
    scores = np.sqrt(np.logaddexp(0, weights[gate][ids] @ x))
    routes = scores / scores.sum() * 1.5

    def project(role, slot, v):
        row, patterns = rows[role]
        return (row @ v.astype(float) * patterns[slot]).astype(np.float32)

    expected = np.zeros(width, np.float32)
    for i, slot in enumerate([*slots, 0]):
        prefix = "" if i < 6 else "shared_"
        g = np.minimum(project(prefix + "gate", slot, x), 10)
        u = np.clip(project(prefix + "up", slot, x), -10, 10)
        with np.errstate(over="ignore"):
            a = g / (1 + np.exp(-g)) * u
        if i < 6:
            a *= routes[i]
        expected += project(prefix + "down", slot, a)
    assert np.isfinite(expected).all() and np.any(expected)
    np.testing.assert_allclose(view("output")[0], expected, atol=2e-5, rtol=1e-5)
    for bad in (-1, resident, slots[1]):
        view("lookup", "int32")[ids[0]] = bad
        view("output").fill(-42)
        assert run(arena, len(arena)) != 0
        assert np.all(view("output") == -42)


def bf16(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)


def mx(x, fp4=False):
    # Nearest point on an enumerated positive lattice, ties to even.
    group = 32 if fp4 else 64
    shape = x.shape
    blocks = bf16(x).reshape(-1, group)
    if fp4:
        levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    else:
        levels = np.array(
            [i * 2.0**-9 for i in range(8)]
            + [(1 + i / 8) * 2.0**e for e in range(-6, 9) for i in range(8) if (e, i) != (8, 7)]
        )
    peak = np.maximum(np.max(abs(blocks), axis=1, keepdims=True), 6 * 2.0**-126 if fp4 else 1e-4)
    scale = 2.0 ** np.ceil(np.log2(peak.astype(float) / levels[-1]))
    z = abs(blocks) / scale
    hi = np.minimum(len(levels) - 1, np.searchsorted(levels, z))
    lo = np.maximum(0, hi - 1)
    delta = (levels[hi] - z) - (z - levels[lo])
    code = np.where((delta < 0) | ((delta == 0) & (hi % 2 == 0)), hi, lo)
    return bf16(np.copysign(levels[code] * scale, blocks).reshape(shape))


def index_round(x):
    h = np.array([[1]])
    for _ in range(7):
        h = np.kron(h, [[1, 1], [1, -1]])
    return mx(bf16(x) @ h / np.sqrt(128), True)


def normalized(x):
    return (x / np.sqrt(np.mean(x.astype(float) ** 2) + 1e-6)).astype(np.float32)


@pytest.mark.parametrize("ratio", [0, 4, 128])
def test_mx_cache(tmp_path, ratio):
    graph, config, schema = attention_graph(ratio, 2053)
    params = np.ones(schema["params"][0], np.float32)
    # Null phase isolates quantization from the rotation parity suite.
    params[:32] = 0
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, dict(params=params), schema, source_config=config
    )
    rng = np.random.default_rng(314)
    x = rng.normal(size=512).astype(np.float32)
    view("features")[0, :512] = x
    local = bf16(normalized(x))
    local[:448] = mx(local[:448])
    width = 640 if ratio == 4 else 512
    # Identical rows yield exact weighted means for the first complete group.
    values = rng.normal(size=width).astype(np.float32)
    if ratio:
        offset = 512 + (640 if ratio == 4 else 0)
        view("features")[0, offset : offset + width] = values
    for i in range(ratio or 1):
        view("position", "int32")[0] = i
        assert run(arena, len(arena)) == 0
        view("cache")[:] = view("candidate")
        np.testing.assert_array_equal(view("cache")[1 + 512 * i : 1 + 512 * (i + 1)], local)
    if ratio:
        history = view("cache")[65537:]
        expected = bf16(normalized(values[:512]))
        expected[:448] = mx(expected[:448])
        np.testing.assert_array_equal(history[:512], expected)
        if ratio == 4:
            np.testing.assert_array_equal(history[512:640], index_round(normalized(values[512:])))
    view("features")[0, 0] = np.inf
    assert run(arena, len(arena)) != 0


def test_mx_index_cutoff(tmp_path):
    graph, config, schema = attention_graph(4, 2053)
    params = np.ones(schema["params"][0], np.float32)
    params[:96] = 0
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, dict(params=params), schema, source_config=config
    )
    rng = np.random.default_rng(0)
    view("position", "int32")[0] = 2052
    view("cache")[0] = 2052
    history = view("cache")[65537 : 65537 + 640 * 513].reshape(513, 640)
    raw = rng.normal(size=(513, 128)).astype(np.float32)
    iq = rng.normal(size=(64, 128)).astype(np.float32)
    view("queries")[0, 32768:] = iq.ravel()
    view("features")[0, -64:] = rng.normal(size=64)
    weights = view("features")[0, -64:].astype(float)
    history[:, 512:] = index_round(raw)
    scores = np.maximum(0, index_round(iq).astype(float) @ history[:, 512:].T)
    dropped = np.argmin(weights @ scores)
    assert dropped != np.argmin(weights @ np.maximum(0, iq.astype(float) @ raw.T))
    history[dropped, :512] = 1
    # With zero attention queries a mistakenly retained row contributes 1/641.
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), 0)
    history[dropped, :512] = 0
    history[(dropped + 1) % 513, :512] = 1
    assert run(arena, len(arena)) == 0
    np.testing.assert_allclose(view("output"), 1 / 641, atol=1e-9)


@pytest.fixture(scope="module")
def native_bpe():
    import subprocess
    from pathlib import Path
    from version.v8.scripts import true_bpe_v8

    subprocess.run(
        ["make", "build/libckernel_tokenizer.so"], cwd=Path(__file__).resolve().parents[1], check=True
    )
    return true_bpe_v8


def test_cjk_triples(native_bpe, tmp_path):
    control = "<｜begin▁of▁sentence｜>"
    # Include tempting merges across forbidden boundaries.
    merges = [
        ("1", "2"),
        ("12", "3"),
        ("123", "4"),
        ("_", "a"),
        ("_a", "1"),
        ("ä", "½"),
        ("ä½", "ł"),
        ("ä½ł", "a"),
    ]
    vocab = {
        name: i
        for i, name in enumerate(
            ["1", "2", "3", "4", "_", "a", "ä", "½", "ł"] + [a + b for a, b in merges], 10
        )
    }
    tok = native_bpe.ByteBPE(
        dict(
            added_tokens=[dict(content=control, id=0, special=True)],
            model=dict(vocab=vocab, merges=merges),
        ),
        cjk_triples=True,
    )
    s = control + "_a1234你a"
    ids = tok.encode(s).ids
    assert ids == [0] + [vocab[t] for t in ("_a", "123", "4", "ä½ł", "a")]
    assert tok.decode(ids, False) == s
    assert tok.decode(ids) == "_a1234你a"
    bad = tmp_path / "tokenizer.json"
    bad.write_bytes(b"{}")
    with pytest.raises(ValueError, match="unverified"):
        native_bpe.intellect4_tokenizer(bad)


@pytest.mark.skipif(not os.getenv("CK_INTELLECT4_TOKENIZER"), reason="requires pinned tokenizer.json")
def test_publisher_tokenizer(native_bpe):
    import random
    from tokenizers import Tokenizer

    path = os.environ["CK_INTELLECT4_TOKENIZER"]
    tok = native_bpe.intellect4_tokenizer(path)
    oracle = Tokenizer.from_file(path)
    rng = random.Random(44)
    parts = [
        "🚀",
        "🇺🇳",
        "\r\n",
        "你好",
        "こんにちは",
        "ΐ",
        "\u0301",
        "a",
        "x",
        "ABC",
        "अ",
        "١",
        "1",
        "३",
        " ",
        "  ",
        "\n",
        "\t",
        "'s",
        "-",
        ".",
        "_",
        "$aZ",
        "@zΩ",
        "\u200d",
        "🔥",
        "🔧",
    ]
    controls = [item.content for item in oracle.get_added_tokens_decoder().values()]
    assert len(controls) == 1283
    for s in (
        controls
        + ["<｜begin▁of▁sentence｜>Hello<｜end▁of▁sentence｜>"]
        + ["".join(rng.choices(parts, k=30)) for _ in range(1000)]
    ):
        ids = tok.encode(s).ids
        assert ids == oracle.encode(s).ids
        assert tok.decode(ids, False) == s
