"""Muse Glimmer 1.5 direct GGUF decoder contracts."""

import os
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import run_muse_glimmer_gguf_v8 as muse


@pytest.fixture(scope="module", autouse=True)
def native_sampler():
    # Even the synthetic decoders exercise the real feedback loop.
    subprocess.run(["make", "build/libck_session_v8.so"], cwd=muse.ROOT, check=True)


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
    from benchmarks.plan_lowbit_prefill import compare, geometries, lowbit_panel

    def fixture():
        runs = {}
        for name, kind, m, n, k in geometries():
            runs[name] = dict(plan=lowbit_panel(kind, m, n, k), samples_ms=[1]*5,
                              median_ms=1, output_sha256="a"*64)
        return {"host": "fixture", "runs": runs}

    assert lowbit_panel("IQ3_S", 32, 64, 4096)["vnni_candidate_tile"] == [32, 4]
    assert lowbit_panel("IQ2_S", 1, 64, 4096)["vnni_candidate_tile"] is None
    with pytest.raises(ValueError):
        lowbit_panel("IQ3_S", 32, 64, 4095)
    before, after = fixture(), fixture()
    assert not compare(before, after, .15)
    assert len(before["runs"]) == 100
    for case in (before, after):
        case["runs"]["nemotron9_attn_out/IQ3_S/m33"]["plan"]["shape"][0] = 32
    with pytest.raises(ValueError, match="changed projection"):
        compare(before, after, .15)
    before, after = fixture(), fixture()
    row = after["runs"]["muse/IQ2_S"]
    row.update(samples_ms=[2]*5, median_ms=2)
    assert len(compare(before, after, .15)) == 1
    row.update(samples_ms=[float("nan")]*5)
    with pytest.raises(ValueError):
        compare(before, after, .15)
    after["runs"].pop("gemma3/IQ2_S")
    with pytest.raises(ValueError):
        compare(before, after, .15)


@pytest.mark.parametrize("capacity,start,rows,heads,kv_heads", [
    (80, 0, 67, 32, 2), (75, 70, 11, 12, 3), (67, 159, 71, 32, 2),
    (1, 3, 9, 8, 8), (2048, 2047, 3, 32, 2),
])
def test_parallel_ring_matches_serial_heads(decoder, capacity, start, rows, heads, kv_heads):
    import ctypes as ct

    rng = np.random.default_rng(2304)
    dim = 128
    q = rng.standard_normal((rows, heads, dim), dtype=np.float32)
    k, v = rng.standard_normal((2, rows, kv_heads, dim), dtype=np.float32)
    keys, values = rng.standard_normal((2, kv_heads, capacity, dim), dtype=np.float32)
    ref_k, ref_v = keys.copy(), values.copy()
    actual = np.full_like(q, np.nan)
    expected = np.empty_like(q)
    serial = decoder.lib.attention_forward_decode_head_major_gqa_flash
    serial.argtypes = [ct.c_void_p]*4 + [ct.c_int]*6
    serial.restype = None
    for j in range(rows):
        slot = (start+j) % capacity
        ref_k[:, slot] = k[j]
        ref_v[:, slot] = v[j]
        serial(q[j].ctypes.data, ref_k.ctypes.data, ref_v.ctypes.data,
               expected[j].ctypes.data, heads, kv_heads, min(start+j+1, capacity),
               capacity, dim, dim)
    decoder.lib.attention_gqa_ring_append_f32(
        q.ctypes.data, k.ctypes.data, v.ctypes.data, keys.ctypes.data, values.ctypes.data,
        actual.ctypes.data, rows, heads, kv_heads, dim, start, capacity)
    for a, b in ((keys, ref_k), (values, ref_v), (actual, expected)):
        np.testing.assert_array_equal(a.view("u4"), b.view("u4"))


def test_ring_planner_counts_visible_keys():
    from version.v8.scripts.performance_planner_v8 import gqa_ring_plan

    for pos in (0, 1792, 2047, 2048, 4096):
        plan = gqa_ring_plan(256, 32, 2, 128, pos, 2048)
        assert plan["query_key_pairs"] == 32 * sum(min(pos+j+1, 2048) for j in range(256))
        assert plan["cache_bytes"] == 4 * 1024**2
        assert plan["overwrite_barriers"] == min(256, max(0, pos+256-2048))
    with pytest.raises(ValueError):
        gqa_ring_plan(1, 7, 2, 128, 0, 2048)


@pytest.mark.skipif(not os.getenv("CK_MUSE15_ROLLOVER"), reason="requires 1.5 UD-Q4_K_XL GGUF")
def test_real_muse15_retrieval_across_window():
    import gguf

    ids = (muse.ROOT / "tests/fixtures/muse15/rollover.ids").read_text().split()
    assert len(ids) == 2304
    lib = muse.bind_engine(muse.ROOT / "build/libckernel_engine.so")
    reader = gguf.GGUFReader(os.environ["CK_MUSE15_ROLLOVER"])
    decoder = muse.Decoder(reader, lib, 2560)
    # Match the live benchmark up to and including the first special token.
    expected = [8233, 2995, 1273, 220, 32415, 30, 26, 200007]
    assert muse.generate(decoder, list(map(int, ids)), len(expected), set()) == expected


def test_muse_quality_requires_each_step_and_greedy_agreement():
    from benchmarks.bench_muse_glimmer_gguf import quality

    ref = np.tile([1., .999], (9, 1))
    assert quality(ref, ref)["passed"]
    changed = ref.copy()
    changed[-1] *= 1.02
    result = quality(changed, ref)
    assert result["top1"] == 9 and not result["passed"]
    changed[-1] = ref[-1, ::-1]
    result = quality(changed, ref)
    assert result["top1"] == 8 and not result["passed"]
    for invalid in (ref[:-1], np.zeros_like(ref), np.full_like(ref, np.nan)):
        with pytest.raises(ValueError):
            quality(ref, invalid)


def test_muse_benchmark_rejects_drift_after_warmup(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from benchmarks import bench_muse_glimmer_gguf as bench

    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=lambda path: None))
    monkeypatch.setattr(bench, "bind_engine", lambda path: None)
    model = tmp_path / "model"
    model.write_bytes(b"model")
    library = tmp_path / "lib.so"
    library.write_bytes(b"library")
    database = tmp_path / "measurements.sqlite3"
    scores = np.tile(np.array([1., 2.], np.float32), (9, 1))
    ref = tmp_path / "ref"
    ref.write_text(("1 " * 9 + "pp 32 tg 8\n") * 2)
    path = tmp_path / "logits"
    scores.tofile(path)
    monkeypatch.setattr(sys, "argv", ["benchmark", str(ref), "--trials", "1",
                                      "--database", str(tmp_path / "test.sqlite"), "--library", str(ref),
                                      "--reference", str(ref), "--reference-logits", str(path),
                                      "--reference-engine", "ik", "--require-quality"])
    steps = iter([*scores, *(scores * 2)])
    monkeypatch.setattr(bench, "Decoder", lambda *args, **kwargs: SimpleNamespace(step=lambda ids: next(steps)))
    with pytest.raises(SystemExit, match="repeatability"):
        bench.main()
    report = json.loads(capsys.readouterr().out)
    assert report["ik_warm_median"]["request_seconds"] == 2
    assert report["warmup_quality"]["passed"] and not report["repeatable"]


def test_muse_planner_archive_keeps_failed_gates_and_all_requests():
    import json
    import statistics

    evidence = json.loads((muse.ROOT / "docs/notes/artifacts/muse15_planner_ryzen.json").read_text())
    for run in evidence["runs"].values():
        rows = run["samples"]
        assert len(rows) == 12
        seconds = [32 / row["pp"] + 8 / row["tg"] for row in rows]
        assert run["summary"]["total"] == pytest.approx(statistics.median(seconds))
        if "scheduler" in run:
            counters = [r["scheduler"] for r in rows]
            delays = sum(r["wait_ns"] > .05 * (r["cpu_ns"] + r["wait_ns"]) for r in counters)
            assert run["scheduler"]["delayed"] == delays
    quality = evidence["quality"]
    assert quality["budget"] == .01
    checks = [quality[key] for key in ("cke_vs_llama", "cke_vs_ik")]
    assert all(len(c["relative_l2"]) == 9 and c["top1"] == 9 for c in checks)
    assert any(max(c["relative_l2"]) > quality["budget"] for c in checks)
    assert quality["qualified"] is False


def test_short_q4_attention_rounds_kv_and_preserves_causal_prefix(decoder):
    decoder._bind_replay_q4(decoder.lib)
    rng = np.random.default_rng(923)
    q, k, v, gate = [rng.standard_normal((5, width)).astype(np.float32)
                     for width in (4096, 256, 256, 4096)]
    decoder.cache = [np.full((2, 2, 9, 128), np.nan, np.float32)]
    for start, stop in [(0, 4), (4, 5)]:
        decoder.pos = start
        got = decoder._replay_attention(0, *(x[start:stop] for x in (q, k, v, gate)))
        for i in range(start, stop):
            keys, values = [x[:i+1].reshape(-1, 2, 128).astype(np.float16).astype(np.float32)
                            for x in (k, v)]
            scores = np.einsum("hgd,thd->hgt", q[i].reshape(2, 16, 128), keys) / np.sqrt(128)
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            weights /= weights.sum(axis=-1, keepdims=True)
            expected = np.einsum("hgt,thd->hgd", weights, values).ravel()
            expected *= 1 / (1 + np.exp(-gate[i]))
            np.testing.assert_allclose(got[i-start], expected, atol=3e-6, rtol=3e-6)
    np.testing.assert_array_equal(decoder.cache[0][1, :, :5], v.reshape(5, 2, 128).transpose(1, 0, 2))
    assert np.isnan(decoder.cache[0][:, :, 5:]).all()


def test_q4_rejects_unverified_geometry(monkeypatch):
    monkeypatch.setattr(muse, "check_weights", lambda _: ({"context_length": 131072}, {"output": "Q4_K"}, {}, {}))
    with pytest.raises(ValueError, match="11008"):
        muse.Decoder(None, None, 11009, match_q4=True)
    monkeypatch.setattr(muse, "check_weights", lambda _: ({"context_length": 1024}, {"output": "Q5_K"}, {}, {}))
    with pytest.raises(ValueError, match="Q4_K"):
        muse.Decoder(None, None, 512, match_q4=True)


def test_muse_pair_alternates_order_and_separates_hashes(monkeypatch, capsys, tmp_path):
    import json
    import sys
    from benchmarks import bench_muse_glimmer_gguf as bench

    order = []

    def decoder(*args, match_q4):
        order.append(match_q4)
        return SimpleNamespace(step=lambda ids: np.array([0., 1. + match_q4], np.float32))

    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=lambda path: None))
    monkeypatch.setattr(bench, "bind_engine", lambda path: None)
    model = tmp_path / "model"
    model.write_bytes(b"model")
    library = tmp_path / "lib.so"
    library.write_bytes(b"library")
    database = tmp_path / "measurements.sqlite3"
    monkeypatch.setattr(bench, "Decoder", decoder)
    counters = iter({1: (i * 90, i * 10)} for i in range(12))
    monkeypatch.setattr(bench, "scheduler_counts", lambda: next(counters))
    monkeypatch.setattr(sys, "argv", ["benchmark", str(model), "--trials", "2",
                                      "--database", str(database), "--library", str(library),
                                      "--match-q4", "--pair-default"])
    bench.main()
    report = json.loads(capsys.readouterr().out)
    assert order == [True, False, False, True, True, False]
    assert report["repeatable"] and report["default_repeatable"] and report["paired_ids_match"]
    assert report["cke"][1]["sha256"] != report["default"][1]["sha256"]
    assert report["cke"][2]["wait_share"] == pytest.approx(.1)
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(database)) as conn:
        for key in report["trials"].values():
            payload, = conn.execute("SELECT payload FROM runtime_trials_v1 WHERE id=?", (key,)).fetchone()
            trial = json.loads(payload)
            assert trial["context"]["engine"] == bench.ledger.fingerprint(library)
            assert trial["context"]["match_q4"] and trial["context"]["paired"]
            assert trial["evidence"]["default"] == report["default"]
            assert len(trial["samples_seconds"]["cke"]) == 2
            assert not trial["verified"]


def test_muse_dual_references_preserve_ik_disagreement(tmp_path):
    from benchmarks import bench_muse_glimmer_gguf as bench

    llama, ik = tmp_path / "llama", tmp_path / "ik"
    llama.write_text(("1 " * 9 + "pp 32 tg 8\n") * 2)
    ik.write_text(("2 " * 9 + "pp 64 tg 16\n") * 2)
    rows = [dict(ids=[1] * 9, pp=32, tg=8)] * 2
    report, keys, match = bench.record(
        rows, {"llama.cpp": llama, "ik_llama.cpp": ik}, llama, [1] * 32,
        tmp_path / "measurements.sqlite3", library=ik)
    assert not match and set(keys) == {"pp", "tg"}
    assert report["llama"] == rows and report["ik_llama.cpp"][0]["ids"] == [2] * 9


def test_short_q4_archived_replay_separates_reference_verdicts():
    import json
    import statistics

    data = json.loads((muse.ROOT / "docs/notes/artifacts/muse15_short_q4.json").read_text())
    summary = data["summary"]
    errors = summary["new"]["relative_l2"]
    assert len(errors["llama"]) == 9 and max(errors["llama"]) < .01
    assert max(errors["ik"]) > .01
    assert len(data["extra_prompts"]) == 2
    for example in data["extra_prompts"]:
        assert len(example["prompt"]) == 32
        assert example["ids"] == example["reference_ids"]
        assert len(example["l2"]) == 9 and max(example["l2"]) < .01
    for key in ("base", "new"):
        rows = [x for x in data["samples"] if x["mode"] == key]
        assert [x["pair"] for x in rows] == list(range(12))
        total = statistics.median(32 / x["pp"] + 8 / x["tg"] for x in rows)
        assert total == pytest.approx(summary[key]["medians"]["total"])


@pytest.mark.parametrize("total", [63, 64, 65, 255, 256, 257, 2047, 2048, 2049, 2304, 10585, 10586])
def test_q4_window_and_global_append(decoder, total):
    decoder._bind_replay_q4(decoder.lib)
    rng = np.random.default_rng(total)
    past = 10585 if total == 10586 else (total - 1) // 256 * 256
    rows = total - past
    q = rng.standard_normal((rows, 4096), dtype=np.float32)
    kv = rng.standard_normal((2, total, 2, 128), dtype=np.float32)
    decoder.pos = past
    for capacity in {min(total + 1, 2048), total + 1}:
        cache = np.full((2, 2, capacity, 128), np.nan, np.float32)
        cache[:, :, :min(past, capacity)] = kv[:, max(0, past-capacity):past].swapaxes(1, 2)
        decoder.cache = [cache]
        got = decoder._replay_attention(0, q, *kv[:, past:], np.zeros_like(q))
        assert np.isfinite(got).all()
        np.testing.assert_array_equal(cache[:, :, :min(total, capacity)],
                                      kv[:, max(0, total-capacity):].swapaxes(1, 2))
        for i in {0, rows // 2, rows - 1}:
            end = past + i + 1
            k, v = kv[:, max(0, end-capacity):end].astype(np.float16).astype(np.float64)
            for h in (0, 17, 31):
                scores = k[:, h//16] @ q[i].reshape(32, 128)[h] / np.sqrt(128.)
                probs = np.exp(scores - scores.max())
                expected = (probs / probs.sum()) @ v[:, h//16]
                np.testing.assert_allclose(got[i].reshape(32, 128)[h] * 2, expected,
                                           atol=4e-6, rtol=5e-6)


def test_q4_x8_gemv_order_matches_metadata(decoder):
    import ctypes as ct
    lib = decoder.lib
    if not lib.ck_q4k_packed_vnni_x8_available():
        pytest.skip("requires VNNI x8")
    ptr, integer = ct.c_void_p, ct.c_int

    def invoke(name, args, ints):
        fn = getattr(lib, name)
        fn.argtypes = [ptr]*len(args) + [integer]*len(ints)
        fn.restype = None
        fn(*(a.ctypes.data if a is not None else None for a in args), *ints)

    rng = np.random.default_rng(1944)
    for n, k in [(17, 1024), (512, 6656)]:
        w = rng.integers(256, size=(n, k//256, 144), dtype=np.uint8)
        w[:, :, :4] = [0, 44, 0, 42]
        x = rng.standard_normal(k, dtype=np.float32)
        packed = np.empty(k//256 * 292, np.uint8)
        invoke("quantize_batch_q8_k", [x, packed], [1, k])
        results = []
        for layout in ("meta", "vnni"):
            size = getattr(lib, f"q4_k_packed_{layout}_x8_block_size")
            size.restype = ct.c_size_t
            panel = np.empty(((n+7)//8)*(k//256)*size(), np.uint8)
            invoke(f"pack_q4_k_to_packed_{layout}_x8", [w, panel], [n, k])
            y = np.full(n+1, np.nan, np.float32)
            if layout == "meta":
                invoke("gemm_nt_q4_k_packed_meta_x8_q8_k_gemv_order",
                       [packed, panel, None, y], [1, n, k])
            else:
                invoke("ck_q4_vnni_x8_decode", [packed, panel, y], [n, k])
            assert np.isfinite(y[:n]).all() and np.isnan(y[n])
            results.append(y[:n])
        np.testing.assert_array_equal(*results)

def test_fixed_history_reports_independent_reference_failures(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from benchmarks import bench_muse_glimmer_gguf as bench
    ids = tmp_path / "ids"
    ids.write_text(" ".join(map(str, range(265))))
    ref = tmp_path / "ref"
    ref.write_text(("1 " * 9 + "pp 32 tg 8\n") * 2)
    scores = np.tile(np.array([1., 2.], np.float32), (9, 1))
    scores.tofile(tmp_path / "llama")
    (scores * 2).tofile(tmp_path / "ik")
    calls = []

    def step(batch, logits=True):
        calls.append((len(batch), batch[0], logits))
        return scores[0]

    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=lambda path: None))
    monkeypatch.setattr(bench, "bind_engine", lambda path: None)
    monkeypatch.setattr(bench, "Decoder", lambda *a, **kw: SimpleNamespace(step=step))
    monkeypatch.setattr(sys, "argv", ["bench", __file__, "--library", __file__,
        "--prompt-ids", str(ids), "--fixed-history", "--match-q4", "--trials", "1",
        "--reference", str(ref), "--ik-reference", str(ref), "--require-quality",
        "--database", str(tmp_path / "ledger"), "--reference-logits", str(tmp_path / "llama"),
        "--ik-logits", str(tmp_path / "ik")])
    with monkeypatch.context() as partial:
        partial.setattr(sys, "argv", sys.argv[:-2])
        with pytest.raises(SystemExit) as missing:
            bench.main()
        assert missing.value.code == 2
        assert "--ik-logits" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="quality"):
        bench.main()
    report = json.loads(capsys.readouterr().out)
    assert calls == ([(256, 0, False)] + [(1, i, True) for i in range(256, 265)]) * 2
    assert report["quality_by_engine"]["llama"]["passed"]
    assert not report["quality_by_engine"]["ik"]["passed"]
    assert report["top1_match"] and not report["joint_quality"] and not report["greedy_history"]


@pytest.mark.parametrize("temporary", [False, True])
def test_x8_tail_reuses_panel_without_repacking(decoder, temporary, monkeypatch):
    import ctypes as ct
    lib = decoder.lib
    if not lib.ck_q4k_packed_vnni_x8_available() or int(os.getenv("CK_NUM_THREADS", "2")) < 2:
        pytest.skip("requires threaded VNNI x8")
    monkeypatch.setenv("CK_DISABLE_Q4K_AVX512_X16_PREFILL", "1")
    monkeypatch.setenv("CK_EXPERIMENTAL_TRANSIENT_Q4_TAIL", "1")
    monkeypatch.setenv("CK_EXPERIMENTAL_TRANSIENT_Q4_X8", str(int(temporary)))
    counter = lib.ck_q4k_transient_tail_releases
    counter.restype = ct.c_size_t
    reused = lib.ck_q4k_reused_tail_rows
    reused.restype = ct.c_size_t
    clear = lib.ck_parallel_prefill_release_transient_caches
    clear.restype = None
    rng = np.random.default_rng(1945)
    w = rng.integers(256, size=(520, 4, 144), dtype=np.uint8)
    w[:, :, :4] = [0, 44, 0, 42]
    activations = rng.standard_normal((89, 1024), dtype=np.float32)
    decoder.w, decoder.kinds = {"w": w}, {"w": "Q4_K"}
    decoder.match_q4 = True
    decoder._bind_replay_q4(lib)
    clear()
    try:
        for rows in (16, 17, 18, 19, 89):
            before = counter()
            initial_rows = reused()
            monkeypatch.setenv("CK_EXPERIMENTAL_Q4_X8_TAIL_REUSE", "0")
            (ref,) = decoder.project(activations[:rows], "w")
            expected = before + int(rows % 4 != 0)
            assert counter() == expected
            monkeypatch.setenv("CK_EXPERIMENTAL_Q4_X8_TAIL_REUSE", "1")
            (candidate,) = decoder.project(activations[:rows], "w")
            np.testing.assert_array_equal(candidate, ref)
            assert reused() - initial_rows == rows % 4
            assert counter() == expected
    finally:
        clear()


def _gated_fixture(path, defect):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(path, "muse-glimmer")
    writer.add_block_count(4)
    writer.add_context_length(512)
    writer.add_embedding_length(512)
    writer.add_feed_forward_length(512)
    writer.add_head_count(4)
    writer.add_head_count_kv(2)
    writer.add_key_length(64)
    writer.add_value_length(64)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_freq_base(500000.)
    writer.add_sliding_window(128)
    writer.add_array("muse-glimmer.attention.sliding_window_pattern",
                     [True, True, True, defect == "pattern"])
    writer.add_float32("muse-glimmer.final_logit_softcapping", 30.)
    writer.add_float32("muse-glimmer.logit_scale", 0.25)
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list([str(i) for i in range(256)])

    def matrix(name, rows, cols):
        writer.add_tensor(name + ".weight", np.zeros((rows, cols // 256 * 144), np.uint8),
                          raw_dtype=gguf.GGMLQuantizationType.Q4_K)

    matrix("token_embd", 256, 512)
    matrix("output", 256, 512)
    writer.add_tensor("output_norm.weight", np.ones(512, np.float32))
    for i in range(4):
        prefix = f"blk.{i}."
        for norm in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffn_norm",
                     "attn_q_norm", "attn_k_norm"):
            n = 64 if norm in ("attn_q_norm", "attn_k_norm") else 512
            writer.add_tensor(prefix + norm + ".weight", np.ones(n, np.float32))
        matrix(prefix + "attn_q", 256, 512)
        if i or defect != "missing":
            matrix(prefix + "attn_gate", 512 if defect == "shape" else 256, 512)
        matrix(prefix + "attn_k", 128, 512)
        matrix(prefix + "attn_v", 128, 512)
        matrix(prefix + "attn_output", 512, 256)
        for name in ("ffn_gate", "ffn_up", "ffn_down"):
            matrix(prefix + name, 512, 512)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize("defect", ["", "missing", "shape", "pattern"])
def test_gated_gguf_conversion(tmp_path, defect):
    import json
    import sys

    path = tmp_path / "tiny.gguf"
    manifest = tmp_path / "weights_manifest.json"
    _gated_fixture(path, defect)
    result = subprocess.run([
        sys.executable, muse.ROOT / "version/v8/scripts/convert_gguf_to_bump_v8.py",
        "--gguf", path, "--output", tmp_path / "weights.bump", "--manifest-out", manifest,
    ], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if defect:
        assert result.returncode != 0
        expected = "attention pattern" if defect == "pattern" else "attn_gate.weight"
        assert expected in result.stdout, result.stdout
        assert not manifest.exists()
        return
    assert result.returncode == 0, result.stdout
    data = json.loads(manifest.read_text())
    assert data["template"]["name"] == "gated_gqa_gguf"
    assert data["config"]["layer_sliding_window"] == [128, 128, 128, 0]
    assert data["config"]["layer_rotary_dim"] == [64, 64, 64, 0]
    assert data["config"]["attn_out_dim"] == 256
    assert data["config"]["post_norm_eps"] == 1e-8
    for i in range(4):
        layer = data["quant_summary"][f"layer.{i}"]
        assert layer["mla_gate_proj"] == layer["wq"] == "q4_k"
