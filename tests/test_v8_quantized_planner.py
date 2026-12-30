import ctypes as ct
from pathlib import Path

import pytest

from benchmarks import gate_quantized_projections as gate
from benchmarks.plan_q4_prefill import projection, projection_groups
from version.v8.scripts.performance_planner_v8 import (
    packed_q4_plan,
    q4_geometry_header,
    verified_q4_route,
)


def test_fused_vl_geometry_shares_one_measurement_per_route():
    vl = projection_groups(["qwen3vl"])
    assert set(vl) == {(1024, 4096), (4096, 4096), (24576, 4096), (4096, 12288)}
    both = projection_groups(["qwen3", "qwen3vl", "qwen3"])
    assert len(both) == 5
    assert both[24576, 4096] == ["qwen3vl"]
    assert both[12288, 4096] == ["qwen3"]
    assert both[4096, 4096] == ["qwen3", "qwen3vl"]
    assert q4_geometry_header([(128, n, k, 6) for n, k in both]).count("return 1;") == 5


def test_padded_panel_bytes():
    plan = packed_q4_plan(32, 17, 512, 16)
    assert plan["ideal_bytes"] == 32 * 2 * (149 + 292) + 4 * 32 * 17
    with pytest.raises(ValueError):
        packed_q4_plan(32, 17, 500, 16)


def test_promotion_requires_parity_and_both_halves():
    def choice(candidate, exact=True):
        return verified_q4_route([10] * 10, candidate, exact=exact)["selected"]

    assert choice([9] * 10) == "x16_4m"
    assert choice([9] * 10, False) == "default"
    assert choice([9, 10] * 5) == "default"
    assert choice([9, 11] * 2 + [9] * 6) == "default"
    assert choice([9.9] * 10) == "default"
    with pytest.raises(ValueError):
        choice([float("nan")] * 10)


def test_header_uses_exact_keys():
    key = (32, 4096, 6656, 16)
    assert "m == 32 && n == 4096 && k == 6656 && workers == 16" in q4_geometry_header([key])
    for invalid in ([key, key], [(33, 1, 256, 2)], [(32, "1", 256, 2)]):
        with pytest.raises(ValueError):
            q4_geometry_header(invalid)


def report():
    return {
        "environment": {"cpu": "fixture", "threads": "1", "affinity": [0]},
        "runs": [
            dict(
                family=f,
                weight=w,
                shape=[m, n, k],
                symbol=gate.SYMBOLS[w],
                samples_ns=[100] * 5,
                output_sha256="a" * 64,
            )
            for f, w, m, n, k in gate.cases()
        ],
    }


def test_panel_gate():
    old, new = report(), report()
    assert not gate.compare(old, new, 0)
    new["runs"][0]["samples_ns"] = [116] * 5
    assert len(gate.compare(old, new, 0.15)) == 1
    for mutate in (
        lambda r: r["runs"].pop(),
        lambda r: r["runs"].append(r["runs"][0]),
        lambda r: r["runs"][0].update(output_sha256="b" * 64),
        lambda r: r["runs"][0].update(samples_ns=[float("nan")] * 5),
        lambda r: r["environment"].update(threads="3"),
    ):
        new = report()
        mutate(new)
        with pytest.raises(ValueError):
            gate.compare(old, new, 0.15)


def test_native_panel_tail():
    path = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"
    if not path.exists():
        pytest.skip("build CKE first")
    lib = ct.CDLL(str(path))
    if not lib.ck_q4k_packed_vnni_x16_available():
        pytest.skip("requires AVX-512 VNNI")
    try:
        result = list(projection(lib, 32, 529, 1024, 2, 10))[-1]
    finally:
        lib.ck_parallel_prefill_release_transient_caches()
    assert result["decision"]["exact"]


def test_cold_q4_segments_execute_both_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("CK_PERFORMANCE_LEDGER", str(tmp_path / "history.sqlite3"))
    import os
    import subprocess
    import sys
    import json

    root = Path(__file__).resolve().parents[1]
    engine = root / "build/libckernel_engine.so"
    if not engine.exists() or not sys.platform.startswith("linux") or len(os.sched_getaffinity(0)) < 2:
        pytest.skip("requires a native Linux engine and two CPUs")
    lib = ct.CDLL(str(engine))
    if not (lib.ck_q4k_packed_vnni_x8_available() and lib.ck_q4k_packed_vnni_x16_available()):
        pytest.skip("requires x8 and x16 VNNI")
    report = tmp_path / "results.json"
    subprocess.run([sys.executable, str(root / "benchmarks/plan_q4_segments.py"),
                    "--uses", "2", "--rows", "4", "32", "18", "--shape", "1024", "4096",
                    "--workers", "2", "--iters", "10", "--out", str(report)],
                   check=True, timeout=90)
    row, = json.loads(report.read_text())["runs"]
    assert row["decision"]["exact"]
    for samples in row["samples"].values():
        assert len(samples) == 10
        assert all(s["dispatch_ms"] > 0 and s["average_cpu_cores"] > 0 for s in samples)


def test_vision_exact_geometry():
    from version.v8.scripts.performance_planner_v8 import vision_geometry_header, verified_tile_route
    shape = ("q8", 512, 3456, 1152, 6)
    other = ("f16", 515, 1153, 4304, 6)
    assert vision_geometry_header([shape, other]) == vision_geometry_header([other, shape])
    assert "(t)==6" in vision_geometry_header([shape])
    assert "F16" not in vision_geometry_header([shape])
    for routes in ([shape, shape], [("q8", 512, 7, 32, 6)], [("f16", 8, 64, 64, 6)],
                   [("q8", 64, 64, 8224, 6)], [("bad", 512, 32, 32, 6)]):
        with pytest.raises(ValueError):
            vision_geometry_header(routes)
    for exact, times, selected in ((False, [5]*12, "default"), (True, [5,12]*6, "default"),
                                   (True, [5]*12, "4x4")):
        assert verified_tile_route([10]*12, times, exact=exact)["selected"] == selected


def test_native_vision_tiles(tmp_path, monkeypatch):
    monkeypatch.setenv("CK_PERFORMANCE_LEDGER", str(tmp_path / "history.sqlite3"))
    import json
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    if (not sys.platform.startswith("linux") or not (root / "build/libckernel_engine.so").exists()
            or len(os.sched_getaffinity(0)) < 2 or not
            {"avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vnni", "f16c", "fma"}
            .issubset(Path("/proc/cpuinfo").read_text().split())):
        pytest.skip("requires native AVX512 VNNI engine on Linux")
    output = tmp_path / "tiles.json"
    subprocess.run([sys.executable, str(root / "benchmarks/plan_vision_tiles.py"),
                    "--shape", "f16", "131", "257", "272",
                    "--shape", "q8", "131", "512", "512",
                    "--workers", "2", "--iters", "10", "--out", str(output)],
                   check=True, timeout=90)
    runs = json.loads(output.read_text())["runs"]
    assert len(runs) == 2
    assert all(run["decision"]["exact"] for run in runs)


def test_q6_slab_exact_geometry():
    from benchmarks.plan_q6_slab import header

    route = (128, 512, 2560, 6)
    assert header([]) == ""
    assert "(m)==128 && (n)==512 && (k)==2560 && (t)==6" in header([route])
    for routes in ([route, route], [(7, 512, 256, 2)], [(128, 512, 255, 2)],
                   [(128, 512, 256, 1)], [(128, True, 256, 2)], [(128, 2**30, 256, 2)]):
        with pytest.raises(ValueError):
            header(routes)


def test_native_q6_slab(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys
    from benchmarks.plan_q6_slab import header

    root = Path(__file__).resolve().parents[1]
    if (not sys.platform.startswith("linux") or len(os.sched_getaffinity(0)) < 2
            or not (root / "build/libckernel_engine.so").exists()
            or not {"avx2", "f16c", "fma"}.issubset(Path("/proc/cpuinfo").read_text().split())):
        pytest.skip("requires Linux engine with AVX2, FMA, F16C and two CPUs")
    monkeypatch.setenv("CK_PERFORMANCE_LEDGER", str(tmp_path / "ledger.db"))
    report, config = tmp_path / "report.json", tmp_path / "slab.h"
    cmd = [sys.executable, str(root / "benchmarks/plan_q6_slab.py"),
           "--shape", "131", "513", "512", "--workers", "2", "--iters", "10"]
    subprocess.run(cmd + ["--out", str(report), "--header", str(config)], check=True, timeout=90)
    run, = json.loads(report.read_text())["runs"]
    assert run["decision"]["exact"]
    assert len(run["baseline"]) == len(run["tile"]) == 10
    selected = run["decision"]["selected"] == "slab_m4"
    assert config.read_text() == header([run["route"]] if selected else [])
    replay = subprocess.check_output(cmd + ["--history-only"], text=True)
    assert "slab_m4" in replay


def test_independent_prompts_require_unanimous_packing_wins():
    from benchmarks.plan_q4_segments import selected_routes

    routes = [([29, 128], n, 1536, 6) for n in (512, 2048)]
    runs = [dict(route=([m], n, 1536, 6), decision=dict(selected="x16_4m"))
            for n in (512, 2048) for m in (29, 128)]
    assert selected_routes(runs, routes, True) == routes
    assert not selected_routes(runs, routes, False)
    runs[0]["decision"]["selected"] = "default"
    assert selected_routes(runs, routes, True) == routes[1:]
    assert not selected_routes(runs[:-1], routes, True)


def test_decode_probe_is_opt_in_and_reuses_only_full_groups():
    keys = [(32, 6656, 19968, 16), (64, 6656, 19968, 16), (32, 6657, 19968, 16)]
    assert "CK_Q4_DECODE_PROBE_V1" not in q4_geometry_header(keys)
    probe = q4_geometry_header(keys, probe_decode=True).split("ck_q4_decode_probe_v1")[1]
    assert probe.count("n == 6656 && k == 19968 && workers == 16") == 1
    assert "6657" not in probe
    assert "return 0;" in probe


def test_q4_replay_preserves_attention_boundaries_and_accounts_for_metadata():
    from version.v8.scripts.performance_planner_v8 import q4_replay_schedule
    size = 512 * 4 * 149
    for rows, peak in [(256, 2), (257, 2), (258, 4), (271, 4), (272, 2), (10585, 3)]:
        plan = q4_replay_schedule(rows, [(512, 1024)] * 2, panel_budget=3*size)
        assert plan["batches"] == [min(256, rows-i) for i in range(0, rows, 256)]
        assert plan["probe_x8_decode"]
        assert plan["transient_peak"] == peak*size
        assert plan["deficit"] == max(0, peak-3)*size


def test_x8_tail_probe_needs_a_vnni_body():
    from version.v8.scripts.performance_planner_v8 import q4_replay_schedule
    body = 2 * 512 * 4 * 149
    for tokens in (1, 15, 16, 17, 18, 19, 257, 258, 271, 272, 273, 10585):
        plan = q4_replay_schedule(tokens, [(512, 1024)] * 2, panel_budget=body, reuse_tail=True)
        assert plan["reuse_x8_tail"] == (tokens in (17, 18, 19, 273, 10585))
        assert not plan["transient_tail"]
        assert plan["deficit"] == (body if tokens in (258, 271) else 0)
        assert plan["cached_peak"] == plan["transient_peak"] == body + plan["deficit"]
