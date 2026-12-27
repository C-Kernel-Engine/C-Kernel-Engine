import pytest

from version.v8.scripts.intellect4_performance import plan


def test_mixed_bank_and_cpu_budget():
    profiles = plan(160, 24, 60)["profiles"]
    iq = profiles["IQ2_XS"]
    assert iq["expert_bytes"] == (125*74 + 4*110) * (4096*2048//256) * 256
    assert iq["selected_expert_bytes"] * 256 == iq["expert_bytes"] * 6
    assert iq["checked_read_bytes"] == 2 * iq["selected_expert_bytes"]
    assert iq["checked_two_pass_ms"] == plan(160, 24, 30)["profiles"]["IQ2_XS"]["single_pass_ms"]
    assert iq["shared_expert_bytes"] == (108*272 + 21*210) * (4096*2048//256)
    assert iq["all_expert_checked_bytes"] == 2*(iq["shared_expert_bytes"] + iq["selected_expert_bytes"])
    assert iq["fits_weight_budget"] and not profiles["Q4_K_M"]["fits_weight_budget"]
    assert not plan(100, 24, 60)["profiles"]["IQ2_XS"]["fits_weight_budget"]


@pytest.mark.parametrize("args", [(0, 0, 60), (160, -1, 60), (160, 24, 0), (160, 24, float("nan"))])
def test_invalid_resource_assumptions(args):
    with pytest.raises(ValueError):
        plan(*args)


def test_planner_discovery():
    from version.v8.scripts.discover_performance_planner_v8 import inventory
    entry, = inventory(query="intellect4")["entries"]
    assert entry["source_available"]
    assert "performance-plan-intellect4" in entry["command"]


def test_reference_cache_budget():
    from version.v8.scripts.intellect4_performance import cache_bytes

    # At the 128th token, both kinds of compressor publish a new row.
    assert cache_bytes(128) - cache_bytes(127) == 4*(21*(512+128)+20*512)
    result = plan(160, 24, 60, 1048576)
    assert result["fp32_cache_with_candidate_bytes"] == 2*cache_bytes(1048576)
    assert result["profiles"]["IQ2_XS"]["margin_after_cache_gib"] > 0
    for invalid in (0, 1.5, 1048577):
        with pytest.raises(ValueError):
            cache_bytes(invalid)
