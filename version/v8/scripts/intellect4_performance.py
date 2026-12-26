"""Pure INTELLECT-4 residency and routed expert traffic calculations."""
import math

from version.v8.scripts.intellect4_preflight import report

GIB = 1 << 30


def plan(memory_gib, reserve_gib, bandwidth_gbs):
    if not all(math.isfinite(x) for x in (memory_gib, reserve_gib, bandwidth_gbs)):
        raise ValueError("all inputs must be finite")
    if not 0 <= reserve_gib < memory_gib or bandwidth_gbs <= 0:
        raise ValueError("require positive bandwidth and a reserve below memory")
    profiles = report()["profiles"]
    for p in profiles.values():
        # 6 of 256 experts, all 43 layers. The current checked projection
        # validates the result before publishing, so reads every block twice.
        selected = p["expert_bytes"] // 256 * 6
        free = memory_gib - reserve_gib - p["file_bytes"]/GIB
        p.update(weight_gib=round(p["file_bytes"]/GIB, 3), margin_gib=round(free, 3),
                 fits_weight_budget=free >= 0, selected_expert_bytes=selected,
                 checked_read_bytes=2*selected,
                 single_pass_ms=round(selected/(bandwidth_gbs*1e6), 3),
                 checked_two_pass_ms=round(2*selected/(bandwidth_gbs*1e6), 3))
    return {"memory_gib": memory_gib, "reserve_gib": reserve_gib,
            "assumed_bandwidth_GB_s": bandwidth_gbs,
            "scope": "Cold routed-weight reads only. Excludes cache reuse, shared and dense weights, "
                     "attention, compute, scheduling and KV. Reserve must cover runtime and OS.",
            "profiles": profiles}
