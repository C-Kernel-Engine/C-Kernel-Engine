"""Muse Glimmer 1.5 direct GGUF decoder contracts."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import run_muse_glimmer_gguf_v8 as muse


def test_greedy_consumes_prompt_once_and_stops_on_eot():
    calls = []

    def step(token, logits=True):
        calls.append((token, logits))
        return np.eye(5)[token[-1] + 1] if logits else None

    assert muse.generate(SimpleNamespace(step=step), [0, 1, 2], 10, {4}) == [3, 4]
    assert calls == [([0, 1, 2], True), ([3], True)]


def test_chat_uses_embedded_template_and_preserves_user_content():
    pytest.importorskip("jinja2")
    source = (
        "{{ current_date }} {{ reasoning_effort }} {{ messages[0].content }}"
        "{% if messages[0].role == 'assistant' %}{%- generation %}unused"
        "{%- endgeneration %}{% endif %}{% if add_generation_prompt %}!{% endif %}"
    )
    assert muse.chat_prompt(source, "{{ x }}", "low", "2026-12-27") == "2026-12-27 low {{ x }}!"


def test_mismatched_gguf_rejected_before_native_calls():
    field = SimpleNamespace(contents=lambda: "llama")
    reader = SimpleNamespace(fields={"general.architecture": field})
    with pytest.raises(ValueError, match="muse-glimmer"):
        muse.Decoder(reader, None, 2)


@pytest.fixture
def decoder():
    engine = muse.ROOT / "build/libckernel_engine.so"
    if not engine.exists():
        pytest.skip("requires built CKE")
    obj = muse.Decoder.__new__(muse.Decoder)
    obj.lib = muse.bind_engine(engine)
    return obj


@pytest.mark.parametrize("rows", [1, 7])
def test_q4k_projection_uses_shared_q8k_input(decoder, rows):
    # Two Q4_K rows. Each block has d=1, dmin=0 and all eight scales=1.
    blocks = np.zeros((2, 144), dtype=np.uint8)
    blocks[:, :2] = [0, 60]
    blocks[:, 4:8] = 1
    blocks[:, 12:16] = 1
    blocks[0, 16:] = 0x11
    blocks[1, 16:] = 0x22
    decoder.kinds = {"a": "Q4_K", "b": "Q4_K"}
    decoder.w = {"a": blocks, "b": blocks[::-1].copy()}
    a, b = decoder.project(np.ones((rows, 256), np.float32), "a", "b")
    np.testing.assert_allclose(a, [[256, 512]] * rows, rtol=1e-5)
    np.testing.assert_allclose(b, [[512, 256]] * rows, rtol=1e-5)


@pytest.mark.parametrize("sliding", [True, False])
def test_gated_attention_and_cache_wrap(decoder, sliding):
    rng = np.random.default_rng(12)
    decoder.eps = 1e-5
    decoder.sliding = [sliding]
    decoder.cache = [np.empty((2, 2, 2 if sliding else 3, 128), np.float32)]
    decoder.w = {
        "blk.0.attn_q_norm": np.full(128, 3.87, np.float32),
        "blk.0.attn_k_norm": np.ones(128, np.float32),
    }
    theta = np.arange(3)[:, None] * 500000.0 ** (-np.arange(64) / 64)
    decoder.rope = np.array([np.cos(theta), np.sin(theta)], np.float32)

    def reference(x, scale):
        x = x.reshape(-1, 128).astype(np.float64)
        x *= scale / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + decoder.eps)
        if sliding:
            pairs = x[:, ::2] + 1j * x[:, 1::2]
            rotated = pairs * np.exp(1j * theta[decoder.pos])
            x[:, ::2], x[:, 1::2] = rotated.real, rotated.imag
        return x

    keys, values = [], []
    for pos in range(3):
        decoder.pos = pos
        q, k, v, gate = [rng.standard_normal(n).astype(np.float32) for n in (4096, 256, 256, 4096)]
        projections = [q[None], k[None], v[None], gate[None]]
        decoder.project = lambda x, *names, outputs=projections: [x] if len(names) == 1 else outputs
        actual = decoder.attention(0, None)[0]
        keys.append(reference(k, 1))
        values.append(v.reshape(2, 128))
        start = max(0, pos - 1) if sliding else 0
        query = reference(q, 3.87).reshape(2, 16, 128)
        scores = np.einsum("hgd,thd->hgt", query, keys[start:]) / np.sqrt(128)
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        expected = np.einsum("hgt,thd->hgd", probs, values[start:]).ravel()
        expected /= 1 + np.exp(-gate)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("size", [256, 257, 512])
def test_prompt_batch_boundary(size):
    calls = []

    def step(tokens, logits=True):
        calls.append((tokens, logits))
        return np.array([1.0, 0.0]) if logits else None

    ids = list(range(size))
    assert muse.generate(SimpleNamespace(step=step), ids, 1, set()) == [0]
    assert [t for chunk, _ in calls for t in chunk] == ids
    assert all(0 < len(chunk) <= 256 for chunk, _ in calls)
    assert [logits for _, logits in calls] == [False] * (len(calls) - 1) + [True]


@pytest.mark.skipif(not os.getenv("CK_MUSE15_GGUF"), reason="requires 1.5 UD-Q4_K_XL GGUF")
def test_full_muse15_greedy_against_llama():
    import gguf

    reader = gguf.GGUFReader(os.environ["CK_MUSE15_GGUF"])
    engine = muse.bind_engine(muse.ROOT / "build/libckernel_engine.so")
    # Fixed benchmark trajectory from llama.cpp c0c90515ab6c on Ryzen, FP32 KV.
    ids = [200000, *range(951, 982)]
    expected = [368, 629, 220, 29, 26, 14588, 368, 954, 12048]
    decoder = muse.Decoder(reader, engine, 512)
    assert muse.generate(decoder, ids, len(expected), {200001, 200008}) == expected

    # BOS + "The capital of France is". Two CPU builds of the same oracle
    # differ at decision six. Require an entire recorded sequence, never
    # a mix of the two. The benchmark compares against a live local reference.
    ids = [200000, 954, 7963, 323, 11698, 373]
    oracle_sequences = (
        [13796, 26, 589, 7963, 323, 11698, 373, 13796],  # AVX2
        [13796, 26, 589, 7963, 323, 26049, 373, 30827],  # Ryzen 9950X3D
    )
    decoder = muse.Decoder(reader, engine, len(ids) + 7)
    assert muse.generate(decoder, ids, 8, {200001, 200008}) in oracle_sequences


@pytest.mark.parametrize("kind", sorted(muse.PROJECTIONS))
@pytest.mark.parametrize("rows", [1, 4])
def test_projection_against_dequantized_gguf(decoder, kind, rows):
    gguf = pytest.importorskip("gguf")
    rng = np.random.default_rng(71)
    width, channels = 512, 64
    qtype = gguf.GGMLQuantizationType[kind]
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    data = rng.integers(0, 256, (channels, width // block, size), dtype=np.uint8)
    if kind == "BF16":
        values = rng.standard_normal((channels, width)).astype(np.float32)
        data = gguf.quantize(values, qtype)
    elif kind == "NVFP4":
        data[:, :, :4] &= 63
    else:
        offset = size - 2 if kind in {"Q6_K", "Q3_K"} else 0
        if kind == "Q2_K":
            offset = 80
            data[:, :, 82:84] = [0, 48]
        if kind == "IQ1_M":
            data[:, :, 49:56:2] &= 15
            data[:, :, 53] |= 64
            data[:, :, 55] |= 48
        data[:, :, offset : offset + 2] = [0, 52]
        if kind in ("Q4_K", "Q5_K"):
            data[:, :, 2:4] = [0, 48]
        if kind == "Q8_0":
            data[data == 128] = 129
    w = data.reshape(channels, -1)
    decoder.w = {"w": w}
    decoder.kinds = {"w": kind}
    decoder.scales = {"w": 0.5}
    x = rng.standard_normal((rows, width)).astype(np.float32)
    (actual,) = decoder.project(x, "w")
    expected = x @ gguf.dequantize(w, qtype).T
    if kind == "NVFP4":
        expected *= 0.5
    # Activation rounding (Q8_K or Q8_0) differs from the FP32 reference.
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.018


@pytest.mark.parametrize("kind", ["IQ2_S", "IQ2_XXS", "IQ3_S", "IQ3_XXS"])
def test_iq_batch_matches_individual_rows(decoder, kind):
    gguf = pytest.importorskip("gguf")
    rng = np.random.default_rng(319)
    block, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[kind]]
    w = rng.integers(0, 256, (17, 5, size), dtype=np.uint8)
    w[:, :, :2] = rng.uniform(0.001, 0.07, (17, 5, 1)).astype("<f2").view(np.uint8)
    decoder.w = {"w": w.reshape(17, -1)}
    decoder.kinds = {"w": kind}
    decoder.scales = {"w": 1.0}
    x = rng.standard_normal((35, 5 * block), dtype=np.float32)
    (batch,) = decoder.project(x, "w")
    single = np.vstack([decoder.project(row[None], "w")[0] for row in x])
    np.testing.assert_array_equal(batch.view("u4"), single.view("u4"))


@pytest.mark.parametrize("kind", ["IQ2_XXS", "IQ3_XXS"])
def test_full_muse15_iq_greedy(kind):
    path = os.getenv("CK_MUSE15_" + kind)
    if not path:
        pytest.skip("requires " + kind + " checkpoint")
    import gguf

    engine = muse.bind_engine(muse.ROOT / "build/libckernel_engine.so")
    reader = gguf.GGUFReader(path)
    for prompt, expected in (
        ([200000, *range(951, 982)], [26, 220, 29, 26, 220, 29, 26, 220, 29]),
        ([200000, 954, 7963, 323, 11698, 373], [13796, 26, 589, 7963, 323, 11698, 373, 13796]),
    ):
        decoder = muse.Decoder(reader, engine, 512)
        assert muse.generate(decoder, prompt, len(expected), {200001, 200008}) == expected


def test_lowbit_gate_contract():
    pytest.importorskip("gguf")
    from benchmarks.plan_lowbit_prefill import KINDS, WIDTHS, compare, lowbit_panel

    def fixture():
        runs = {}
        for family, width in WIDTHS.items():
            for kind in KINDS:
                plan = lowbit_panel(kind, 32, 64, width)
                runs[f"{family}/{kind}"] = dict(plan=plan, samples_ms=[1]*5,
                                                 median_ms=1, output_sha256="a"*64)
        return {"host": "fixture", "runs": runs}

    assert lowbit_panel("IQ3_S", 32, 64, 4096)["vnni_candidate_tile"] == [32, 4]
    assert lowbit_panel("IQ2_S", 1, 64, 4096)["vnni_candidate_tile"] is None
    with pytest.raises(ValueError):
        lowbit_panel("IQ3_S", 32, 64, 4095)
    before, after = fixture(), fixture()
    assert not compare(before, after, .15)
    row = after["runs"]["muse/IQ2_S"]
    row.update(samples_ms=[2]*5, median_ms=2)
    assert len(compare(before, after, .15)) == 1
    row.update(samples_ms=[float("nan")]*5)
    with pytest.raises(ValueError):
        compare(before, after, .15)
    after["runs"].pop("gemma3/IQ2_S")
    with pytest.raises(ValueError):
        compare(before, after, .15)
