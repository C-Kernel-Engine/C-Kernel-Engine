"""Deterministic checks only. Shared CI worker timings cannot promote routes."""
import math

import pytest

from version.v8.scripts.performance_planner_v8 import (
    PROFILE_SCHEMA, amdahl_speedup, cache_domains, hierarchical_roofline,
    profile_rates, q6_prefill, summarize,
)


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
