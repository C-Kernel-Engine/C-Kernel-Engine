"""No network or publisher data needed for the X-Ray precision regression."""
import numpy as np
import pytest

from version.v8.scripts import deit_tiny_v8 as deit
from benchmarks import xray_precision_sensitivity_v8 as xr
from version.v8.scripts.checked_circuit_authoring_v8 import Graph
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def test_deit_template_and_checkpoint_identity(tmp_path):
    graph = deit.graph()
    assert graph.buffers["output"]["shape"] == [1, 1000]
    assert graph.buffers["position"]["shape"] == [197, 192]
    assert sum(op["kernel"].startswith("layernorm") for op in graph.ops) == 25
    assert sum(op["kernel"].startswith("linear_rows_panel") for op in graph.ops) == 73
    assert graph.weights["blocks.11.attn.q.weight"][0] == [6, 2, 192, 16]
    path = tmp_path / "bad.safetensors"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="expected timm"):
        xr.load_weights(path, graph.weights)


def test_generated_intervention_and_restoration(tmp_path):
    g = Graph("precision_probe", 2, 2, 1, 4)
    g.project("state", "external:input", 2, 2, "a")
    g.project("output", "state", 2, 2, "b")
    g.finish()
    weights = {name: np.eye(2, dtype=np.float32) if name.endswith("weight")
               else np.zeros(2, dtype=np.float32) for name in g.weights}
    data = np.array([[-90, .25], [.75, 100]], dtype=np.float32)
    for restore in [(), ("state",)]:
        trial = xr.intervene(g, {"state": (.5, 128)}, restore)
        folder = tmp_path / str(len(restore))
        folder.mkdir()
        fn, arena, view, lib = compile_checked_weight_graph(folder, trial.circuit, weights, g.weights)
        view("input")[:] = data
        assert fn(arena, len(arena)) == 0
        expected = data if restore else np.array([[-64, 0], [1, 63.5]], dtype=np.float32)
        np.testing.assert_array_equal(view("output"), expected)
        assert ("affine_qdq_u8_f32(" in (folder / "generated.c").read_text()) == (not restore)
    assert len(g.ops) == 2 and "state_pre_qdq" not in g.buffers


def test_calibration_and_negative_controls():
    g = deit.graph()
    site = "layer0_norm"
    sample = {site: np.array([-1., 2.], dtype=np.float32)}
    scale, zero = xr.calibrate([sample])[site]
    assert scale == pytest.approx(3 / 255) and zero == 85
    for values in ([], [sample, {}], [{site: np.array([np.nan], np.float32)}]):
        with pytest.raises(ValueError):
            xr.calibrate(values)
    for scales in ({"missing": (1., 0)}, {site: (.1, 256)}, {site: (float("nan"), 0)}):
        with pytest.raises(ValueError):
            xr.intervene(g, scales)
    with pytest.raises(ValueError, match="unknown restoration"):
        xr.intervene(g, {site: (.1, 0)}, ["missing"])


def test_large_local_error_can_have_no_task_impact():
    g = deit.graph()
    sites = ["layer0_norm", "layer1_norm"]
    history = []

    def fixture(graph, indices, observe):
        history.append(list(indices))
        active = {op["id"] for op in graph.ops}
        flip = "layer1_norm_qdq" in active
        logits = np.tile([0., 1.] if flip else [1., 0.], (len(indices), 1))
        return logits, [{s: np.array([1 + (100 if s == sites[0] else 1) *
                                      (s + "_qdq" in active)], np.float32)
                         for s in observe} for _ in indices]

    report, _ = xr.sweep(g, sites, sites, fixture, np.zeros(6, dtype=int), (2, 4))
    assert history == [[0, 1]] + [[2, 3]] * 4 + [[4, 5]] * 5
    assert report["largest_local"] == sites[0]
    assert report["best_logits"] == sites[1]
    assert report["held_out"]["best_logits"]["fixed"] == 2
    assert report["held_out"]["largest_local"]["fixed"] == 0


def test_precision_queue_uses_probe_only(tmp_path):
    import sqlite3
    from benchmarks.plan_precision_sensitivity import plan, record

    report = dict(schema="cke.xray.activation_qdq.v1", checkpoint_sha256="a"*64,
                  images_sha256="b"*64, labels_sha256="c"*64, split=[1, 2],
                  best_logits="b", largest_local="a", probe_baseline_mse=2,
                  scales={s: [0.5, 128] for s in "abc"},
                  ranking={s: dict(activation_mse=a, restored_logit_mse=r)
                           for s, a, r in [("a", 99, 3), ("b", 1, 1), ("c", 2, 1)]})
    result = plan(report)
    assert result["queue"] == ["b", "c"]
    assert result["ranking"][-1]["probe_mse_reduction"] == -1
    assert plan(dict(report, held_out={"a": 100}))["queue"] == result["queue"]
    path = tmp_path / "ledger.sqlite"
    record(path, report)
    record(path, report)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT evidence FROM precision_trials_v1").fetchall() == [("simulated_u8",)]
    with pytest.raises(ValueError):
        record(path, report, {"report_sha256": "wrong"})
    for changes in [dict(split=[2, 2]), dict(probe_baseline_mse=float("nan")),
                    dict(best_logits="a"), dict(images_sha256=""), dict(scales={})]:
        with pytest.raises(ValueError):
            plan(dict(report, **changes))


def test_deit_native_projection_groups():
    from benchmarks.bench_deit_precision import mixed

    graph = deit.graph()
    sites = ["layer0_attn_norm", "layer8_norm"]
    values = {}
    scales = {s: [0.25, 127] for s in sites}
    for op in graph.ops:
        if op["graph_slots"]["inputs"].get("input") in sites:
            for key in op["weight_refs"].values():
                values[key] = np.ones(graph.weights[key][0], dtype=np.float32)
            scales[op["id"]] = [0.5, 128]
    trial, stored, config, names = mixed(values, scales, sites)
    assert len(names) == 4
    assert len(config["activation_buffer_dtypes"]) == 6
    assert sum(op["kernel"] == "affine_quantize_f32_u8" for op in trial.ops) == 2
    assert sum(op["kernel"] == "affine_pointwise_u8_i8_u8" for op in trial.ops) == 4
    w = "blocks.0.attn.q.weight"
    assert np.all(stored[w] == 127) and stored[w].dtype == np.int8
    assert values[w].dtype == np.float32
    assert np.all(stored["blocks.0.attn.q.bias"] == 508 - 127*127*192)


def test_text_intervention_ranking_and_identity():
    from benchmarks.xray_text_precision import sweep
    from benchmarks.plan_precision_sensitivity import plan

    def replay(ids, site=None, values=None):
        states = {s: np.array([-1, .123, 1], np.float32) for s in ("a", "b")}
        if site:
            states[site] = values
        return np.array([states["a"][1] + states["b"][1]*5, 1.]), states

    tokens = [[i] for i in range(8)]
    report = sweep(replay, tokens, ["a", "b"])
    report.update(model="fixture", checkpoint_sha256="c"*64, library_sha256="d"*64)
    assert plan(report)["queue"] == ["b", "a"]
    report["ranking"]["a"]["held_out_logit_mse"] = 100
    assert plan(report)["queue"] == ["b", "a"]
    with pytest.raises(ValueError):
        sweep(replay, tokens + tokens, ["a", "b"])
    with pytest.raises(ValueError, match="identity"):
        sweep(lambda ids, site=None, values=None: (np.array([int(bool(site))]),
              replay(ids)[1]), tokens, ["a", "b"])


def test_budget_and_control_failures():
    from benchmarks.plan_precision_sensitivity import canonical, digest, frontier

    report = {"schema": "cke.xray.activation_qdq.v1", "held_out": {"fp32": {"n": 2}}}

    def row(ms, size, correct):
        return dict(n=2, median_ms=ms, ns=[ms*1000000]*2, arena_bytes=size,
                    correct=correct, top1_matches=correct, library_sha256="a"*64,
                    logits_sha256=("b" if correct == 1 else "a")*64)

    trial = dict(schema="cke.precision.native.v1", report_sha256=digest(canonical(report)),
                 host=dict(affinity=[1]), target="portable",
                 results=dict(fp32=row(4, 40, 2), both=row(1, 30, 1), transpose=row(2, 50, 1)))

    def winners(*args):
        return [r["name"] for r in frontier(report, trial, *args)["variants"] if r["observed_frontier"]]

    assert winners() == ["fp32"]
    assert winners(50) == ["both"]
    assert not winners(0, 32)
    with pytest.raises(ValueError):
        winners(float("nan"))
    trial["results"]["both"]["logits_sha256"] = "f"*64
    with pytest.raises(ValueError, match="numerical control"):
        winners()


def test_checked_byte_panels_and_flat_layout(tmp_path):
    import ctypes as ct
    from benchmarks.bench_precision_dot import build, panel
    from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags

    for target in ("portable", "neon_i8mm", "avx2", "avx512_vnni"):
        try:
            checked_target_flags(target)
        except ValueError:
            continue
        provider = build(tmp_path, target)
        panel({target: provider}, 7, 12, 19, repeats=1)
        fn = ct.CDLL(str(tmp_path/(target+".so"))).affine_dequantize_pc_u8_f32
        fn.argtypes = [ct.c_void_p]*2 + [ct.c_size_t]*3 + [ct.c_float, ct.c_size_t]
        x = np.arange(197*768, dtype=np.uint8)
        y = np.full(x.size+2, -999., np.float32)
        args = (x.ctypes.data, y[1:].ctypes.data, x.size, 1, x.size, .25, 129)
        assert fn(*args) == 0
        np.testing.assert_array_equal(y[1:-1], (x.astype(np.float32)-129)*.25)
        assert y[0] == y[-1] == -999.
        assert fn(*args[:3], 2, *args[4:]) != 0


def test_arm_target_requires_i8mm_across_cores(monkeypatch):
    from pathlib import Path
    from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags

    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    monkeypatch.setattr(Path, "read_text", lambda self: "Features : asimd i8mm\nFeatures : asimd\n")
    with pytest.raises(ValueError):
        checked_target_flags("neon_i8mm")
    monkeypatch.setattr(Path, "read_text", lambda self: "Features : asimd i8mm\n")
    assert checked_target_flags("neon_i8mm") == ("-march=armv8.2-a+i8mm",)


def test_archived_precision_reports_replay(tmp_path):
    import json
    import sqlite3
    from pathlib import Path
    from benchmarks.plan_precision_sensitivity import frontier, plan, record

    root = Path(__file__).resolve().parents[1] / "docs/notes/artifacts/precision-pilot"
    report = json.loads((root/"report.json").read_text())
    assert plan(report)["queue"][0] == "layer0_attn_norm"
    path = tmp_path/"ledger.sqlite"
    hashes = set()
    for target in ("neon_i8mm", "avx2", "avx2_fma", "avx512_vnni"):
        trial = json.loads((root/f"pf-{target}.json").read_text())
        assert trial["target"] == target
        record(path, report, trial)
        hashes.add(trial["results"]["both"]["logits_sha256"])
        rows = frontier(report, trial, 0., 62000000)["variants"]
        assert any(r["observed_frontier"] for r in rows)
        assert not any(r["qualified"] or r["frontier"] for r in rows)
        assert not next(r for r in rows if r["name"] == "transpose")["eligible"]
    assert len(hashes) == 1
    for name in ("gemma3", "qwen3", "nemotron9"):
        text = json.loads((root/f"pft-{name}.json").read_text())
        record(path, text)
        assert plan(text)["held_out_n"] == 5
    with sqlite3.connect(path) as db:
        assert dict(db.execute("SELECT evidence, COUNT(*) FROM precision_trials_v1 GROUP BY evidence")) == {
            "native_mixed": 4, "isolated_text_u8": 3}


def test_latency_and_scheduler_cannot_be_replaced_by_precision(tmp_path):
    from copy import deepcopy
    import json
    from pathlib import Path
    import sqlite3
    from benchmarks.plan_precision_sensitivity import frontier, history, record

    root = Path(__file__).resolve().parents[1] / "docs/notes/artifacts/precision-pilot"
    report = json.loads((root/"report.json").read_text())
    trial = json.loads((root/"qual-avx512_vnni.json").read_text())

    def candidate(data, budget=None):
        result = frontier(report, data, max_bytes=budget)
        return next(r for r in result["variants"] if r["name"] == "both")

    assert candidate(trial)["qualified"]
    assert not candidate(trial, 1)["qualified"]
    assert candidate(trial, 1)["performance"]["qualified"]
    for condition in ("missing", "contended", "slow", "unstable"):
        bad = deepcopy(trial)
        window = bad["qualification"]["windows"][-1]
        for trial_index, row in enumerate(window["both"]):
            if condition == "missing":
                row["scheduler"] = None
            elif condition == "contended" and trial_index < 3:
                row["scheduler"]["wait_ns"] = row["scheduler"]["cpu_ns"]
            elif condition == "slow":
                row["ns"] = window["fp32"][trial_index]["ns"] * 2
            elif condition == "unstable":
                row["ns"] = int(window["fp32"][trial_index]["ns"] * (.9, 1.1)[trial_index % 2])
        observed = candidate(bad)
        assert observed["precision_qualified"] and not observed["qualified"] and not observed["frontier"]
        assert observed["performance"]["status"] == dict(
            missing="scheduler_unknown", contended="scheduler_contended",
            slow="gap", unstable="unstable")[condition]
    for fault in ("index", "logits_sha256"):
        bad = deepcopy(trial)
        bad["qualification"]["windows"][1]["both"][0][fault] = 0
        with pytest.raises(ValueError):
            candidate(bad)
    bad = deepcopy(trial)
    bad["qualification"]["forecast_ns"]["both"] += 1
    with pytest.raises(ValueError):
        candidate(bad)

    costs = frontier(report, trial)["transitions"]["variants"]
    assert costs["both"]["conversion_bytes"] == 1702080
    assert costs["transpose"]["conversion_bytes"] == 1702080 + 2*1059072
    assert len(costs["both"]["edges"]) == 2
    assert costs["both"]["edges"][0]["input_quantizations"] == 1
    path = tmp_path / "precision.sqlite"
    record(path, report, trial)
    record(path, report, trial)
    assert history(path, report) == [trial]
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(DISTINCT execution_id) FROM precision_execution_v1").fetchone() == (5,)
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        db.execute("UPDATE precision_trials_v1 SET payload='{}'")
    with pytest.raises(ValueError, match="identity"):
        history(path, report)


def test_sequence_metrics_are_recomputed(tmp_path):
    import json
    from pathlib import Path
    from benchmarks.plan_precision_sensitivity import history, plan, record
    from benchmarks.precision_decoder_eval import nll

    assert nll([1000., 1000.], 1) == pytest.approx(np.log(2))
    with pytest.raises(ValueError):
        nll([1., np.nan], 1)
    root = Path(__file__).resolve().parents[1]/"docs/notes/artifacts/precision-pilot"
    path = tmp_path/"ledger.sqlite"
    for model in ("gemma3", "qwen3", "nemotron9"):
        probe = json.loads((root/f"pft-{model}.json").read_text())
        seq = json.loads((root/f"seq-{model}.json").read_text())
        record(path, probe)
        record(path, seq)
        assert len(history(path, probe)) == 2
        assert not history(path, dict(probe, library_sha256="0"*64))
        assert plan(seq)["tokens"] > 100 and seq["steps"] == 32
        seq["trial"]["perplexity"] += 1
        with pytest.raises(ValueError):
            plan(seq)


def test_precision_gate_replays_all_profiles_and_binds_the_forecast():
    import json
    from pathlib import Path
    from benchmarks.plan_precision_sensitivity import frontier

    root = Path(__file__).resolve().parents[1]/"docs/notes/artifacts/precision-pilot"
    report = json.loads((root/"report.json").read_text())
    executions = set()
    for isa in ("avx512_vnni", "avx2_fma", "neon_i8mm"):
        native = json.loads((root/f"qual-{isa}.json").read_text())
        rows = {row["name"]: row for row in frontier(report, native)["variants"]}
        assert len(rows["both"]["performance"]["windows"]) == 3
        assert rows["both"]["identity"]["forecast"]
        executions.add(rows["both"]["identity"]["execution_id"])
        if isa == "avx2_fma":
            assert rows["transpose"]["precision_qualified"]
            assert rows["transpose"]["performance"]["status"] == "unstable"
            assert not rows["transpose"]["qualified"]
    assert len(executions) == 3
