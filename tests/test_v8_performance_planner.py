"""Deterministic checks only. Shared CI worker timings cannot promote routes."""
import math

import pytest

from version.v8.scripts.performance_planner_v8 import amdahl_speedup, q6_prefill, summarize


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
