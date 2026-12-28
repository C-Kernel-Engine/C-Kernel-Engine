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
