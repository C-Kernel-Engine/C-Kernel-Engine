"""Deterministic checks only. Shared CI worker timings cannot promote routes."""
import math

import pytest

from version.v8.scripts.performance_planner_v8 import (
    PROFILE_SCHEMA, amdahl_speedup, cache_domains, hierarchical_roofline,
    profile_rates, q6_prefill, summarize,
)


def test_engine_pair_sibling_activity(tmp_path):
    from benchmarks.replay_engine_pair import busy_fraction, sibling_cpus

    assert sibling_cpus({0}, tmp_path) is None
    for cpu in (0, 1):
        d = tmp_path / f"cpu{cpu}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text("0-1,8,9")
    assert sibling_cpus({0, 1}, tmp_path) == {8, 9}
    assert busy_fraction(None, None) is None
    assert busy_fraction((4, 10), (4, 10)) is None
    assert busy_fraction((4, 10), (10, 20)) == .6


def test_provisioned_engine_pair(tmp_path):
    """Optional dedicated-runner gate. Never time a shared CI host by default."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    names = ("CK_REPLAY_BUNDLE", "CK_REPLAY_BASELINE", "CK_REPLAY_CANDIDATE")
    if not any(os.getenv(name) for name in names):
        pytest.skip("paired CPU bundles not provisioned")
    if not all(os.getenv(name) for name in names):
        pytest.fail("set all three CK_REPLAY paths")
    driver = Path(__file__).resolve().parents[1] / "benchmarks" / "replay_engine_pair.py"
    for prompt, decode in ((100, 32), (1000, 0)):
        output = tmp_path / f"pair-{prompt}.json"
        subprocess.run([sys.executable, str(driver), *(os.environ[name] for name in names),
                        "--prompt", str(prompt), "--decode", str(decode),
                        "--output", str(output)], check=True, timeout=1800)
        report = json.loads(output.read_text())
        assert report["decode_steps"] == decode
        assert ("decode" in report) == bool(decode)


def test_engine_pair_rejects_transient_divergence_and_phase_regression():
    from benchmarks.replay_engine_pair import compare

    base = dict(logits=["abc", "def", "ghi"], samples_ns=[[10, 20]] * 3, sibling_cpus=[])
    fast = dict(base, samples_ns=[[5, 19]] * 3)
    assert compare(base, fast, 100, 2, 0)["passed"]
    quiet = dict(base, sibling_cpus=[8], sibling_busy_fraction=[.01] * 3)
    busy = dict(fast, sibling_cpus=[8], sibling_busy_fraction=[.01, .87, .01])
    assert compare(quiet, quiet, 100, 2, .05)["passed"]
    assert not compare(quiet, busy, 100, 2, .05)["passed"]
    assert not compare(quiet, dict(busy, sibling_busy_fraction=[]), 100, 2, .05)["passed"]
    different = dict(fast, logits=["abc", "xyz", "ghi"])
    row = compare(base, different, 100, 2, 0)
    assert not row["passed"] and row["first_different_committed_length"] == 101
    slow = dict(base, samples_ns=[[4, 22]] * 3)
    assert not compare(base, slow, 100, 2, .05)["passed"]
    with pytest.raises(ValueError):
        compare(base, dict(fast, logits=[]), 100, 2, .05)
    with pytest.raises(ValueError):
        compare(base, fast, 100, 2, math.nan)


def test_lookahead_needs_a_confirmed_direct_reader_and_spare_capacity():
    from version.v8.scripts.performance_planner_v8 import weight_lookahead

    entries = [dict(name=x, offset=1024*i, size=1024) for i, x in enumerate("abc")]
    ops = [dict(idx=0, function="first", args=[dict(name="W", weight_ref="a")]),
           dict(idx=1, function="direct", args=[dict(name="W", weight_ref=x) for x in "abc"]),
           dict(idx=2, function="repack", args=[dict(name="W", weight_ref="c")])]
    ir = dict(memory=dict(weights=dict(entries=entries, size=3072)), operations=ops)
    config = dict(direct={("direct", "W")}, free_bytes=2048, spare_gbs=8, lead_ns=160, line_bytes=64)
    assert weight_lookahead(ir, **config) == [
        dict(after_idx=0, consumer_idx=1, weight_ref="b", probe_bytes=1024),
        dict(after_idx=0, consumer_idx=1, weight_ref="c", probe_bytes=128)]
    for key in ("free_bytes", "lead_ns", "spare_gbs"):
        assert not weight_lookahead(ir, **dict(config, **{key: 0}))
    assert not weight_lookahead(ir, **dict(config, direct=set()))
    entries[2]["size"] += 1
    with pytest.raises(ValueError):
        weight_lookahead(ir, **config)


def test_packed_bytes_include_metadata_and_output():
    four = q6_prefill(4, 10240, 5120)
    assert four["payload_bytes"] == dict(q6_k=43_008_000, q8_k=23_360, fp32=163_840)
    assert four["ideal_bytes"] == 43_195_200
    assert four["equivalent_ops"] == 419_430_400
    assert q6_prefill(64, 10240, 5120)["ideal_bytes"] == 46_003_200
    assert four["predicted_limit"] == "unknown"
    assert four["estimate_ms"] is None


def test_same_geometry_rates_can_change_the_predicted_constraint():
    rates = dict(bandwidth_gbs=40, compute_gops=800)
    small = q6_prefill(4, 10240, 5120, **rates)
    large = q6_prefill(64, 10240, 5120, **rates)
    assert small["predicted_limit"] == "payload"
    assert small["estimate_ms"] == pytest.approx(1.07988)
    assert large["predicted_limit"] == "compute"
    assert large["estimate_ms"] == pytest.approx(8.388608)
    # Cache-resident measurements can beat a one-pass DRAM scenario.
    summary = summarize(small, [0.3, 10.0, 0.5])
    assert summary["observed_over_estimate"] == pytest.approx(0.5 / 1.07988)
    assert summary["equivalent_gops"] == pytest.approx(838.8608)
    assert summary["effective_payload_gbs"] == pytest.approx(86.3904)


@pytest.mark.parametrize("key", ["compute_gops", "bandwidth_gbs"])
def test_no_assumed_capacity_or_fabricated_ratio(key):
    plan = q6_prefill(1, 1, 256, **{key: 10})
    assert summarize(plan, [1])["observed_over_estimate"] is None
    for value in [math.inf, math.nan, 0, -1]:
        with pytest.raises(ValueError):
            q6_prefill(1, 1, 256, **{key: value})
        with pytest.raises(ValueError):
            summarize(plan, [value])


def test_shape_and_critical_path_guards():
    for shape in [(0, 1, 256), (1, -1, 256), (1, 1, 257), (True, 1, 256)]:
        with pytest.raises(ValueError):
            q6_prefill(*shape)
    assert amdahl_speedup(0.5, 2) == pytest.approx(4 / 3)
    assert amdahl_speedup(0.5, 2, 0.25) == 1
    with pytest.raises(ValueError):
        amdahl_speedup(1.1, 2)


def _capacity():
    return {"l1": 48 << 10, "l2": 1 << 20, "l3": 96 << 20}


def _rates():
    return {"l1": 800, "l2": 600, "l3": 400, "dram": 50, "compute": 720}


def test_profile_is_bound_to_exact_target_and_build():
    identity = dict(affinity=[0, 1, 2, 3], threads=4, sha256={"engine": "first"})
    profile = dict(schema=PROFILE_SCHEMA, identity=identity,
                   samples={k: [v, v / 2, v * 2] for k, v in _rates().items()})
    assert profile_rates(profile, identity) == _rates()
    for change in (dict(threads=2), dict(affinity=[8, 9, 10, 11]), dict(sha256={"engine": "second"})):
        with pytest.raises(ValueError, match="incompatible"):
            profile_rates(profile, {**identity, **change})
    for bad in ([1], [1, 2, math.nan], [1, 2, False], [1, 0, 2]):
        profile["samples"]["l3"] = bad
        with pytest.raises(ValueError):
            profile_rates(profile, identity)


def test_domain_capacities_never_pool_asymmetric_l3_or_smt():
    caches = [dict(level=level, type="Data", size=size, shared_cpu_list=cpu)
              for level, size in [("1", "48K"), ("2", "1024K")] for cpu in ["0", "1"]]
    caches.append(dict(level="3", size="96M", shared_cpu_list="0-7", type="Unified"))
    assert cache_domains(caches, 2) == _capacity()
    with pytest.raises(ValueError):
        cache_domains(caches, 4)
    caches.append(dict(level="3", size="32M", shared_cpu_list="8-15", type="Unified"))
    with pytest.raises(ValueError):
        cache_domains(caches, 2)


def test_capacity_changes_the_hypothesis_not_the_arithmetic():
    plan = q6_prefill(4, 10240, 5120)
    route = dict(tile=[16, 64], compact_m4=True, dispatch_budget=4)
    large = hierarchical_roofline(plan, route, _capacity(), _rates())
    small = hierarchical_roofline(plan, route, dict(_capacity(), l3=32 << 20), _rates())
    assert large["modeled_warm_bytes"]["dram"] == 0
    assert small["modeled_warm_bytes"]["dram"] == plan["ideal_bytes"]
    assert large["warm_limits"] == ["compute"]
    assert small["warm_limits"] == ["dram"]
    assert large["cold_estimate_ms"] == small["cold_estimate_ms"]
    assert plan["estimate_ms"] is None


@pytest.fixture
def xray(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import q6_xray_report
    return q6_xray_report


def test_correlate_by_final_call_and_runtime_shape(xray):
    ops, rows = [], []
    for layer in (0, 1):
        ops.append(dict(idx=layer, layer=layer, op="mlp_down", function=xray.Q6, section="body",
                        resolved_execution=dict(kernel_id=xray.Q6, numerical_contract="contract"),
                        args=[dict(name="M", expr="1024"), dict(name="N", expr="640"),
                              dict(name="K", expr="2048")]))
        rows.append(dict(mode="prefill", call_idx=layer, layer=layer, op="mlp_down",
                         kernel=xray.Q6, section="body", time_us=100 + layer))
    ir = dict(mode="prefill", operations=ops)
    trace = dict(entries=rows, dropped_entries=0, total_entries=2)
    case = dict(plan=dict(shape=[16, 640, 2048]), row_byte_exact=True,
                measurements=dict(default=dict(route={}, hierarchy=dict(warm_estimate_ms=0.1))))
    plan = dict(map_contract="contract", cases=[case])
    result = xray.correlate(ir, trace, plan, 16)
    assert [r["observed_over_warm"] for r in result] == [1, 1.01]
    assert [r["call_idx"] for r in result] == [0, 1]
    assert xray.correlate(ir, trace, plan, 8)[0]["estimate_us"] is None
    for change in (dict(entries=rows[::-1]), dict(dropped_entries=1)):
        with pytest.raises(ValueError):
            xray.correlate(ir, {**trace, **change}, plan, 16)
    for change in (dict(map_contract="other"), dict(cases=[case, case]),
                   dict(cases=[dict(case, row_byte_exact=False)])):
        with pytest.raises(ValueError):
            xray.correlate(ir, trace, {**plan, **change}, 16)


def test_dashboard_compares_only_same_workload_and_keeps_unknown_costs(xray):
    import base64
    import struct
    report = dict(schema=xray.SCHEMA, phase="prefill", provider=xray.Q6, prompt_sha256="prompt",
                  engine_sha256="engine",
                  target=dict(cpu={"model name": "cpu"}, affinity=[0]),
                  calibration=dict(noisy_probes=["compute"]), artifacts={"layout": "a"},
                  calls=[dict(estimate_us=None, measured_us=8)],
                  logits_f32le=base64.b64encode(struct.pack("<ff", 1., 2.)))
    second = dict(report, logits_f32le=base64.b64encode(struct.pack("<ff", 2., 1.)))
    text = xray.dashboard([report, second])
    assert "unresolved" in text and "different" in text and "compute" in text
    for change in (dict(artifacts={"layout": "b"}), dict(prompt_sha256="different"),
                   dict(logits_f32le=base64.b64encode(struct.pack("<ff", 1., math.nan)))):
        with pytest.raises(ValueError):
            xray.dashboard([report, {**report, **change}])


def test_reject_plan_after_relowering_or_compaction(xray):
    plan = dict(layout_sha256="layout", lowered_sha256="ir")
    fingerprints = {xray.CALLS: "ir", xray.LAYOUT: "layout"}
    xray.verify_artifacts(plan, fingerprints)
    for key in fingerprints:
        with pytest.raises(ValueError):
            xray.verify_artifacts(plan, {**fingerprints, key: "changed"})
    del plan["layout_sha256"]
    with pytest.raises(ValueError):
        xray.verify_artifacts(plan, fingerprints)


def test_partial_m4_groups_restart_at_tile_boundary():
    plan = q6_prefill(8, 128, 256)
    route = dict(tile=[3, 32], compact_m4=True, dispatch_budget=2)
    result = hierarchical_roofline(plan, route, _capacity(), _rates())
    assert result["modeled_warm_bytes"]["l1"] == 8 * 292 * 128 + 3 * 128 * 210 + 8 * 128 * 4
    row = hierarchical_roofline(plan, dict(route, tile=None, compact_m4=False), _capacity(), _rates())
    assert row["modeled_warm_bytes"]["l1"] > result["modeled_warm_bytes"]["l1"]
    with pytest.raises(ValueError):
        hierarchical_roofline(plan, route, _capacity(), _rates(), usable=0)


def test_geometry_is_deterministic_and_accounts_for_worker_waves():
    from version.v8.scripts.performance_planner_v8 import q6_geometry
    plan = q6_prefill(13, 1024, 5120)
    choices = q6_geometry(plan, 8, _capacity(), _rates())
    assert choices and choices == q6_geometry(plan, 8, _capacity(), _rates())
    assert all(c["jobs"] >= 8 and 0 < c["utilization"] <= 1 for c in choices)
    assert all(c["waves"] == (c["jobs"] + 7) // 8 for c in choices)
    assert choices[0]["estimate_ms"] == min(c["estimate_ms"] for c in choices)
    assert q6_geometry(plan, 1, _capacity(), _rates()) == []
    assert q6_geometry(q6_prefill(2, 1024, 5120), 8, _capacity(), _rates()) == []


def test_geometry_holdout_veto_and_reduction_isolation():
    from version.v8.scripts.performance_planner_v8 import verified_q6_route
    route = dict(tile=[8, 64], compact_m4=True, tiled_parity=False, dispatch_budget=4)
    base = dict(route=dict(route, tile=None, compact_m4=False), samples_ms=[10.] * 10)
    trial = dict(route=route, samples_ms=[5.] * 10)
    results = {"default": base, "geometry_test": trial}
    assert verified_q6_route(results)["selected"] == "geometry_test"
    trial["samples_ms"] = [5., 11.] * 5
    assert verified_q6_route(results)["selected"] == "default"
    trial["samples_ms"] = [5.] * 10
    for row in (base, trial):
        row["route"]["tiled_parity"] = True
        assert verified_q6_route(results)["selected"] == "default"
        row["route"]["tiled_parity"] = False


def test_generated_geometry_lookup_is_exact(tmp_path):
    import subprocess
    from version.v8.scripts.performance_planner_v8 import q6_geometry_header
    route = (8, 1024, 5120, 8, 8, 128)
    for invalid in ([route, route], [(*route[:5], "128")], [(*route[:5], 0)]):
        with pytest.raises(ValueError):
            q6_geometry_header(invalid)
    source = tmp_path / "check.c"
    source.write_text(q6_geometry_header([route]) + """
    #include <assert.h>
    int main(void) {
        int tm=0, tn=0;
        assert(!ck_q6_geometry_v1(8,1024,5120,4,&tm,&tn));
        assert(!ck_q6_geometry_v1(9,1024,5120,8,&tm,&tn));
        assert(tm==0 && tn==0);
        assert(ck_q6_geometry_v1(8,1024,5120,8,&tm,&tn));
        assert(tm==8 && tn==128);
        return 0;
    }
    """)
    subprocess.run(["cc", "-std=c11", str(source), "-o", str(tmp_path / "check")], check=True)
    subprocess.run([str(tmp_path / "check")], check=True)


def test_geometry_cannot_promote_a_different_worker_budget_or_weak_gain():
    from version.v8.scripts.performance_planner_v8 import verified_q6_route
    route = dict(tile=[8, 64], compact_m4=True, tiled_parity=False, dispatch_budget=4)
    base = dict(route=dict(route, tile=None, compact_m4=False), samples_ms=[10.] * 10)
    trial = dict(route=dict(route, dispatch_budget=8), samples_ms=[5.] * 10)
    cases = {"default": base, "geometry_a": trial}
    assert verified_q6_route(cases)["selected"] == "default"
    with pytest.raises(ValueError):
        verified_q6_route(cases, minimum_gain=0.9)


def test_rank_serial_providers_includes_unprofiled_work_and_separates_reductions():
    from version.v8.scripts.performance_planner_v8 import rank_providers

    ops = [dict(idx=i, call_abi=dict(kernel_id="projection"),
                resolved_execution=dict(kernel_id="projection", numerical_contract=contract))
           for i, contract in enumerate(("tree", "tree", "linear"))]
    rows = [dict(kernel="matmul", start_us=t, end_us=t + 200, time_us=200)
            for t in (0, 250, 500)]
    result = rank_providers(ops, rows, 1, 2, target_ms=0.7)
    assert result["unprofiled_ms"] == pytest.approx(0.4)
    first, second = result["providers"]
    assert result["physical_totals"] == [
        dict(kernel="matmul", calls=3, groups=2, wall_share=pytest.approx(0.6))]
    assert first["call_indices"] == [0, 1]
    assert first["projected_ms"] == pytest.approx(0.8)
    assert first["required_speedup"] == pytest.approx(4)
    assert second["required_speedup"] is None
    for invalid in (0, 1, math.inf, math.nan, True):
        with pytest.raises(ValueError):
            rank_providers(ops, rows, 1, invalid)
    with pytest.raises(ValueError):
        rank_providers(ops, rows, 0.5, 2)
    with pytest.raises(ValueError):
        rank_providers(ops, [rows[0], rows[0], rows[2]], 1, 2)
    with pytest.raises(ValueError):
        rank_providers(ops, rows[:-1], 1, 2)
    ops[0]["call_abi"]["kernel_id"] = "other"
    with pytest.raises(ValueError):
        rank_providers(ops, rows, 1, 2)


def test_last_token_profile_requires_declared_physical_provider(xray):
    from version.v8.scripts.xray_performance_attribution_v8 import check_call_coverage

    implementation = dict(weight_storage=dict(format="q6_k", block_elements=256, block_bytes=210),
                          activation_storage=dict(format="q8_k", block_elements=256),
                          diagnostic_providers=dict(fp32_activation="float", row_quantized="row"))
    call = dict(idx=0, section="footer", op="logits", layer=-1, function=xray.Q6,
                call_abi=dict(owner="kernel_map", kernel_id=xray.Q6),
                resolved_execution=dict(kernel_id=xray.Q6, numerical_contract="exact",
                                        implementation=implementation))
    row = dict(call_idx=0, section="footer", op="logits", layer=-1, mode="prefill",
               kernel="row", time_us=10)
    ir = dict(mode="prefill", config=dict(logits_layout="last", embed_dim=256), operations=[call])
    check_call_coverage([row], ir, "prefill")
    for wrong in ("other", xray.Q6):
        with pytest.raises(ValueError, match="wrong physical"):
            check_call_coverage([dict(row, kernel=wrong)], ir, "prefill")
    call["call_abi"]["last_token_dispatch"] = "preserve_provider"
    with pytest.raises(ValueError, match="wrong physical"):
        check_call_coverage([row], ir, "prefill")
    check_call_coverage([dict(row, kernel=xray.Q6)], ir, "prefill")


def test_cpu_placement_separates_core_class_and_llc(tmp_path):
    from benchmarks.plan_cpu_placement import discover, placements
    for cpu in range(6):
        base = tmp_path / f"cpu{cpu}"
        siblings = "0,4" if cpu in (0, 4) else str(cpu)
        for path, value in {
            "topology/thread_siblings_list": siblings,
            "regs/identification/midr_el1": "0x410fd871" if cpu % 2 == 0 else "0x410fd851",
            "cache/index3/level": "3",
            "cache/index3/type": "Unified",
            "cache/index3/size": "8192K" if cpu < 2 else "16384K",
            "cache/index3/shared_cpu_list": "0-1" if cpu < 2 else "2-5",
        }.items():
            (base / path).parent.mkdir(parents=True, exist_ok=True)
            (base / path).write_text(value)
    # CPU 5 is not allowed. CPU 4 is an SMT sibling of an allowed CPU.
    cores = discover(tmp_path, [4, 3, 0, 2, 1])
    masks = placements(cores, singles=True)
    assert masks == [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (1, 3), (2, 3), (0, 1, 2, 3)]
    assert cores[0]["caches"]["3"]["size"] != cores[2]["caches"]["3"]["size"]
    assert placements(discover(tmp_path, [4])) == [(4,)]
    with pytest.raises(ValueError, match="sibling"):
        discover(tmp_path, [6])


def test_placement_requires_same_output_and_shape_across_masks():
    from benchmarks.plan_cpu_placement import summarize_masks
    def run(cpu, ms):
        case = dict(plan=dict(shape=[16, 1024, 1024]), row_byte_exact=True,
                    row_reference_sha256="fixed", measurements=dict(default=dict(median_ms=ms)))
        return dict(cpus=[cpu], cases=[case])
    a, b = run(5, 2), run(10, 1)
    assert summarize_masks([a, b])[0]["fastest_observed_cpus"] == [10]
    with pytest.raises(ValueError, match="distinct"):
        summarize_masks([a, a])
    for field, bad in (("row_byte_exact", False), ("row_reference_sha256", "diverged"),
                       ("plan", {"shape": [1, 1024, 1024]})):
        b = run(10, 1)
        b["cases"][0][field] = bad
        with pytest.raises(ValueError):
            summarize_masks([a, b])


def test_mixed_compiler_shapes_use_live_rows_and_validate_scratch():
    from version.v8.scripts.performance_planner_v8 import MIXED_PREFILL, mixed_shapes
    fn, contract, _ = MIXED_PREFILL["q5_k"]
    args = dict(M="512", N="6144", K="1024", bias="NULL", scratch="buffer",
                scratch_bytes=str(128*4*292))
    op = dict(idx=3, function=fn, resolved_execution=dict(
        kernel_id="gemm_nt_q5_k", numerical_contract=contract),
        args=[dict(name=k, expr=v) for k, v in args.items()])
    ir = dict(mode="prefill", operations=[op, dict(op, idx=8)])
    assert mixed_shapes(ir, 128) == {("q5_k", 128, 6144, 1024): [3, 8]}
    for rows in (129, 513, 0, True):
        with pytest.raises(ValueError):
            mixed_shapes(ir, rows)
    for change in (dict(prefill_row_reduction="other"), dict(resolved_execution={}),
                   dict(function="other")):
        with pytest.raises(ValueError):
            mixed_shapes(dict(ir, operations=[dict(op, **change)]), 128)
    with pytest.raises(ValueError, match="index"):
        mixed_shapes(dict(ir, operations=[op, op]), 128)
    op["args"][-1]["expr"] = str(128*4*292-1)
    with pytest.raises(ValueError, match="scratch"):
        mixed_shapes(ir, 128)


def test_mixed_panel_geometry_matches_map_and_does_not_round_up_tail():
    import json
    from pathlib import Path
    from version.v8.scripts.performance_planner_v8 import mixed_geometry
    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps/gemm_nt_q5_k.json"
    variant = next(v for v in json.loads(path.read_text())["impl"]["variants"]
                   if v["name"] == "avx2_prepared_nsplit_m4")
    q5 = mixed_geometry("q5_k", 128, 1025, 2048, 16, 128*1024)
    assert q5["scratch_bytes"] == 128*8*292
    assert q5["prepared_bytes"] == 1025*8*276
    assert sorted(c["columns"] for c in q5["ranked"]) == variant["local_geometry"]["tile_n_candidates"]
    assert q5["ranked"][0]["fits_l2"] and not q5["ranked"][-1]["fits_l2"]
    assert all(c["waves"] == (c["jobs"]+15)//16 and 0 < c["utilization"] <= 1 for c in q5["ranked"])
    q4 = mixed_geometry("q4_k", 127, 513, 1024, 8, 1 << 20)
    assert (q4["packed_rows"], q4["residual_rows"]) == (124, 3)
    assert q4["vnni_panels"][0]["prepared_bytes"] == 65*4*1192
    assert q4["vnni_panels"][1]["final_lanes"] == 1
    assert q4["scratch_bytes"] == 0
    for m in (63, 257):
        with pytest.raises(ValueError):
            mixed_geometry("q5_k", m, 1024, 1024, 8, 1 << 20)


def test_mixed_schedule_needs_paired_wins_and_fresh_exact_inputs():
    from version.v8.scripts.performance_planner_v8 import verified_mixed_schedule
    def run(seed, values):
        return dict(seed=seed, exact=True, route="prepared_q5_m4",
                    ms=dict(default=[10]*10, candidate=values))
    a = run(1, [8]*10)
    b = run(2, [8]*8 + [12]*2)
    assert verified_mixed_schedule([a, b])["selected"] == "candidate"
    for values in ([9.9]*10, [8]*7+[12]*3):
        assert verified_mixed_schedule([a, run(2, values)])["selected"] == "default"
    for bad in (a, dict(b, exact=False), dict(b, route="fallback"), run(2, [1]*9),
                run(2, [math.nan]*10), run(2, [True]*10)):
        with pytest.raises(ValueError):
            verified_mixed_schedule([a, bad])


def test_local_q5_header_is_exact_shape_and_pool_only(tmp_path):
    import subprocess
    from version.v8.scripts.performance_planner_v8 import q4_geometry_header, q5_geometry_header
    route = (128, 1024, 2048, 16, 16, 1)
    for bad in ([], [route, route], [route[:-1]+(True,)], [route[:4]+(17, 0)],
                [(128, "1);", 2048, 16, 16, 1)]):
        with pytest.raises(ValueError):
            q5_geometry_header(bad)
    source = q4_geometry_header([route[:4]]) + q5_geometry_header([route]) + """
    int main(void) {
        int cols = 64, parallel = 0;
        if (!ck_q4_geometry_v1(128,1024,2048,16) || ck_q4_geometry_v1(129,1024,2048,16))
            return 2;
        ck_q5_geometry_v1(128,1024,2048,12,&cols,&parallel);
        ck_q5_geometry_v1(127,1024,2048,16,&cols,&parallel);
        ck_q5_geometry_v1(128,2048,1024,16,&cols,&parallel);
        if (cols != 64 || parallel) return 1;
        ck_q5_geometry_v1(128,1024,2048,16,&cols,&parallel);
        return cols != 16 || !parallel;
    }"""
    binary = tmp_path / "schedule"
    subprocess.run(["cc", "-x", "c", "-", "-o", binary], input=source, text=True, check=True)
    subprocess.run([binary], check=True)


def test_native_q5_compiled_tail_strict_cap_and_short_scratch(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    from version.v8.scripts.performance_planner_v8 import q5_geometry_header

    if not sys.platform.startswith("linux") or len(os.sched_getaffinity(0)) < 2:
        pytest.skip("needs two Linux workers")
    flags = Path("/proc/cpuinfo").read_text().split("\n\n")[0].split()
    if not {"avx2", "fma"}.issubset(flags):
        pytest.skip("prepared Q5_K needs AVX2/FMA")
    source, binary = tmp_path / "probe.c", tmp_path / "probe"
    source.write_text(q5_geometry_header([(65, 67, 256, 2, 16, 1)]) + r"""
#include "ck_parallel_prefill_v8.c"
#include <assert.h>
int main(void) {
    ck_set_num_threads(2);
    enum { M=65, N=67, K=256 };
    static block_q5_K weights[N];
    static block_q8_K scratch[M];
    static float input[M*K], out[M*N], reference[M*N];
    for (int i=0; i<M*K; i++) input[i] = (i%37 - 17)*0.125f;
    for (int i=0; i<N; i++) {
        memset(&weights[i], i+1, sizeof(weights[i]));
        weights[i].d = 0x3000;
        weights[i].dmin = 0x2800;
    }
    assert(ck_q5_k_prepare_expanded_weight(weights,N,K));
    for (int pass=0; pass<4; pass++) {
        ck_set_strict_parity(pass==0);
        ck_mixed_probe_reset(0,0);
        if (pass==3) setenv("CK_GEMM_THREAD_CAP","2",1);
        memset(out, 0, sizeof(out));
        gemm_nt_q5_k_parallel_dispatch_with_scratch(input,weights,NULL,out,M,N,K,
            scratch,sizeof(scratch)-(pass==2));
        if (pass==0) {
            assert(out[0]!=0);
            memcpy(reference,out,sizeof(out));
        }
        assert(!memcmp(reference,out,sizeof(out)));
        if (pass==2) assert(!ck_mixed_probe_path());
        else {
            assert(ck_mixed_probe_columns()==(pass==1 ? 16 : 64));
            assert(ck_mixed_probe_parallel()==(pass==1));
        }
    }
    ck_parallel_prefill_shutdown();
    ck_threadpool_global_destroy();
}
""")
    subprocess.run(["cc", "-O2", "-mavx2", "-mfma", "-DCK_MIXED_PREFILL_PROBE",
                    "-ffunction-sections", "-fdata-sections", "-Iinclude", "-Iversion/v8/src",
                    source, "src/ck_threadpool.c", "src/ckernel_strict.c",
                    "src/kernels/gemm_kernels_q5_k.c", "src/kernels/gemm_kernels_q4k_q8k.c",
                    "src/kernels/gemm_kernels_q8_0.c", "src/kernels/quantize_row_q8_k_avx2.c",
                    "-Wl,--gc-sections", "-lm", "-pthread", "-o", binary],
                   cwd=Path(__file__).resolve().parents[1], check=True)
    subprocess.run([binary], check=True, timeout=30,
                   env={k: v for k, v in os.environ.items() if not k.startswith("CK_")})


def test_arm_gemv_filters_arithmetic_before_measured_gain():
    import json
    from pathlib import Path
    from version.v8.scripts.performance_planner_v8 import verified_arm_gemv

    source = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps/gemv_q5_k.json"
    geo = json.loads(source.read_text())["execution_geometry"]
    ref, neon, sdot = "q5_k_q8_k_ref", "q5_k_q8_k_neon_strided", "q5_k_q8_k_neon_sdot"
    trials = {name: [dict(seed=i, samples_ns=[t] * 5, exact=True) for i in (26, 27)]
              for name, t in ((ref, 100), (neon, 50), (sdot, 30))}
    result = verified_arm_gemv(geo, trials)
    assert result["provider"] == neon
    assert result["holdout_speedup"] == 2
    assert result["rejected"][sdot] == "different reduction"
    trials[neon][1]["exact"] = False
    assert verified_arm_gemv(geo, trials)["provider"] == ref
    trials[neon][1].update(exact=True, samples_ns=[99] * 5)
    assert verified_arm_gemv(geo, trials)["provider"] == ref
    trials[neon][1]["samples_ns"][0] = math.nan
    with pytest.raises(ValueError, match="timing"):
        verified_arm_gemv(geo, trials)
    trials[neon][1]["seed"] = 26
    with pytest.raises(ValueError, match="unmatched"):
        verified_arm_gemv(geo, trials)
    del trials[neon]
    with pytest.raises(ValueError, match="missing"):
        verified_arm_gemv(geo, trials)


def test_provider_cpu_occupancy_is_time_weighted_and_optional():
    from version.v8.scripts.performance_planner_v8 import rank_providers

    ops = [dict(idx=i, call_abi=dict(kernel_id="projection"),
                resolved_execution=dict(numerical_contract=contract))
           for i, contract in enumerate(("tree", "tree", "linear"))]
    rows = [dict(kernel="dot", start_us=a, end_us=b, time_us=b-a, cpu_time_us=cpu)
            for a, b, cpu in [(0, 100, 100), (100, 400, 1500), (400, 500, 200)]]
    report = rank_providers(ops, rows, 1, 2)
    occupied = rank_providers(ops, rows, 1, 2, workers=6)["profiled_occupancy"]
    assert occupied["worker_capacity_fraction"] == pytest.approx(.6)
    assert occupied["coverage"] == .5
    assert occupied["average_cpu_cores"] == pytest.approx(3.6)
    with pytest.raises(ValueError, match="worker accounting"):
        rank_providers(ops, rows, 1, 2, workers=0)
    assert [g["average_cpu_cores"] for g in report["providers"]] == [4, 2]
    assert report["physical_totals"][0]["average_cpu_cores"] == pytest.approx(3.6)
    for bad in (None, -1, math.nan, math.inf, True):
        rows[0]["cpu_time_us"] = bad
        with pytest.raises(ValueError, match="CPU timer"):
            rank_providers(ops, rows, 1, 2)
    del rows[0]["cpu_time_us"]
    with pytest.raises(ValueError, match="coverage"):
        rank_providers(ops, rows, 1, 2)
    zero = dict(kernel="dot", start_us=0, end_us=0, time_us=0, cpu_time_us=0)
    assert rank_providers(ops[:1], [zero], 1, 2)["providers"][0]["average_cpu_cores"] is None


def test_q4_segment_keys_and_cpu_accounting():
    from version.v8.scripts.performance_planner_v8 import cpu_occupancy, q4_segment_header

    route = ([4, 128, 18], 512, 1024, 6)
    header = q4_segment_header([route])
    assert "m == 0 || m == 4 || m == 18 || m == 128" in header
    assert "n == 512 && k == 1024 && workers == 6" in header
    for invalid in ([route, route], [([], 512, 256, 4)], [([3], 512, 256, 4)],
                    [([18], 513, 256, 4)], [([18], 512, 255, 4)],
                    [(["4"], 512, 256, 4)], [([18], 512, 256, 1)]):
        with pytest.raises(ValueError):
            q4_segment_header(invalid)
    result = cpu_occupancy(10_000_000, 35_000_000, 5, 8_000_000, 500_000)
    assert result["worker_capacity_fraction"] == pytest.approx(.7)
    assert result["average_cpu_cores"] == 3.5
    assert result["outside_dispatch_ms"] == 2
    assert result["completion_wait_ms"] == .5
    for invalid in ((0, 1, 1, 0, 0), (1, -1, 1, 0, 0), (1, 1, 0, 0, 0),
                    (1, 1, 1, 2, 0), (1, 1, 1, 0, 1)):
        with pytest.raises(ValueError):
            cpu_occupancy(*invalid)


def test_routed_mapping_budget():
    from version.v8.scripts.performance_planner_v8 import routed_mapping_plan

    geometry = dict(layer_bytes=[90, 110], experts=32, top_k=3, steps=128,
                    fixed_bytes=500)
    assert routed_mapping_plan(**geometry)["expert_limit_per_layer"] == 32
    assert routed_mapping_plan(**dict(geometry, steps=2))["max_mapping_bytes"] == 1700
    assert routed_mapping_plan(**geometry, byte_budget=1299) == dict(
        fixed_mapping_bytes=500, expert_limit_per_layer=3,
        expert_mapping_bytes=600, max_mapping_bytes=1100)
    for invalid in (dict(byte_budget=1099), dict(top_k=33), dict(layer_bytes=[]),
                    dict(steps=0), dict(layer_bytes=[True])):
        with pytest.raises(ValueError):
            routed_mapping_plan(**{**geometry, **invalid})


def test_group_pinning_and_mapping_counters():
    from version.v8.scripts.performance_planner_v8 import (
        routed_mapping_plan, verify_routed_mappings,
    )

    plan = routed_mapping_plan(layer_bytes=[20], experts=5, top_k=2, steps=3,
                               fixed_bytes=100, byte_budget=160)
    routes = [[[0, 1]], [[2, 3]], [[4, 1]]]
    rows = [dict(new_mapping_bytes=n, expert_hits=h, expert_evictions=e,
                 seconds=2, expert_seconds=1)
            for n, h, e in [(140, 0, 0), (40, 0, 1), (20, 1, 1)]]

    def check():
        return verify_routed_mappings(plan, [20], routes, rows, experts=5, top_k=2)

    assert check() == dict(peak_mapping_bytes=160, expert_hits=1,
                           expert_evictions=2, expert_wall_fraction=.5)
    for key in list(rows[-1]):
        value = rows[-1][key]
        rows[-1][key] = float("nan")
        with pytest.raises(ValueError):
            check()
        rows[-1][key] = value
    routes[-1][0] = [1, 1]
    with pytest.raises(ValueError, match="invalid expert group"):
        check()


def test_direct_k_panel_accounts_for_local_width_and_tails():
    from version.v8.scripts.performance_planner_v8 import direct_k_panel

    tile = direct_k_panel("q5_k", 32, 64, 6656)
    assert tile["geometry_eligible"] and tile["temporary_panel_bytes"] == 0
    assert tile["retained_weight_bytes"] == 0 and tile["advisory_only"]
    assert not direct_k_panel("q5_k", 3, 64, 256)["geometry_eligible"]
    assert direct_k_panel("q5_k", 7, 65, 512)["row_tail"] == 3
    with pytest.raises(ValueError):
        direct_k_panel("q5_k", 4, 16, 257)


@pytest.mark.parametrize("kind,block_bytes", [("q4_k", 144), ("q5_k", 176)])
def test_direct_k_prefill_matches_single_rows(kind, block_bytes):
    """Exercise non-dyadic scales, real strides, bias, remainder rows and output guards."""
    import ctypes as ct
    from pathlib import Path
    import numpy as np

    engine = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"
    if not engine.exists():
        pytest.skip("build CKE to exercise direct projections")
    fn = getattr(ct.CDLL(str(engine)), f"gemm_nt_{kind}_q8_k")
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
    fn.restype = None
    rng = np.random.default_rng(81)
    for m, n, k in [(16, 16, 256), (32, 64, 1024), (19, 17, 512), (20, 512, 768)]:
        w = rng.integers(0, 256, (n, k//256, block_bytes), dtype="u1")
        w[:, :, :4] = rng.uniform(-.1, .1, (n, k//256, 2)).astype("<f2").view("u1")
        a = rng.integers(0, 256, (m, k//256, 292), dtype="u1")
        a[:, :, :4] = rng.uniform(-.01, .01, (m, k//256, 1)).astype("<f4").view("u1")
        groups = a[:, :, 4:260].view("i1").reshape(m, k//256, 16, 16)
        a[:, :, 260:] = groups.sum(-1, dtype="<i2").view("u1")
        bias = rng.normal(size=n).astype("f4")
        for b in (None, bias.ctypes.data):
            guarded = np.full(m*n + 2, np.nan, "f4")
            y = guarded[1:-1].reshape(m, n)
            reference = np.full_like(y, np.nan)
            for x, row in zip(a, reference):
                fn(x.ctypes.data, w.ctypes.data, b, row.ctypes.data, 1, n, k)
            fn(a.ctypes.data, w.ctypes.data, b, y.ctypes.data, m, n, k)
            assert np.isnan(guarded[[0, -1]]).all() and np.isfinite(y).all()
            np.testing.assert_array_equal(y.view("u4"), reference.view("u4"))


def test_serving_capacity_uses_shared_elapsed_time():
    from version.v8.scripts.performance_planner_v8 import serving_window

    def stream(start, first, last):
        return dict(start=start, first=first, last=last, end=last + 1, events=5,
                    usage=dict(input_tokens=12, output_tokens=5, input_tokens_details={"cached_tokens": 0}),
                    performance=dict(prefill_ms=1000, decode_ms=2000, shared_decode_steps=2))

    a, b = stream(0, 1, 5), stream(1, 3, 7)
    result = serving_window([a, b])
    assert result["prompt_delivery_tps"] == 24 / 3
    assert result["streaming_tps"] == 8 / 6
    assert result["end_to_end_tps"] == 10 / 8
    assert result["users"][1] == dict(prefill_tps=12, decode_tps=2.5, ttft_ms=2000)
    with pytest.raises(ValueError, match="overlap"):
        serving_window([a, stream(6, 7, 8)])
    for invalid in (dict(a, events=3), dict(a, last=1),
                    dict(a, performance=dict(a["performance"], prefill_ms=math.nan)),
                    dict(a, performance=dict(a["performance"], shared_decode_steps=0)),
                    dict(a, usage=dict(a["usage"], input_tokens_details={"cached_tokens": 4}))):
        with pytest.raises(ValueError):
            serving_window([invalid, b])


def test_worker_snapshot_escapes_labels_and_separates_memory():
    from version.v8.tools.open_ir_visualizer_v8 import worker_capacity_html
    html = worker_capacity_html(dict(
        model="A <script>", cpu="CPU", affinity=[0, 2], threads=2, isa="x86_64",
        context=1024, state_budget=2**30, peak_rss=2**31, decode_arena=2**28,
        sequence_buffers={"kv_cache": 2**24}, dtypes=["q5_k"], measured_at="today",
        sha256={"libmodel.so": "a"*64}, schedule="phase",
        runs=[dict(streams=[dict(usage=dict(input_tokens=24, output_tokens=45))],
                   users=[dict(ttft_ms=15, prefill_tps=100, decode_tps=25)],
                   prompt_delivery_tps=90, streaming_tps=20, end_to_end_tps=10)]))
    assert "&lt;script&gt;" in html and "<script>" not in html
    for text in ("1,024 tokens", "24 / 45", "16.0 MiB", "1,024.0 MiB", "2,048.0 MiB"):
        assert text in html
