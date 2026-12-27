"""Pure INTELLECT-4 residency and routed expert traffic calculations."""
import math

from version.v8.scripts.intellect4_preflight import report

GIB = 1 << 30


def cache_bytes(context):
    """Full-width FP32 layout. The transactional reference keeps two copies."""
    from version.v8.scripts.intellect4_decode import RATIOS, geometry

    if type(context) is not int or not 1 <= context <= 1048576:
        raise ValueError("context must be an integer in [1, 1048576]")
    return 4 * sum(geometry(r, context, heads=64, dim=512, index_heads=64,
                            index_dim=128, pairs=32)[1]["C"] for r in RATIOS)


def plan(memory_gib, reserve_gib, bandwidth_gbs, context=8192):
    if not all(math.isfinite(x) for x in (memory_gib, reserve_gib, bandwidth_gbs)):
        raise ValueError("all inputs must be finite")
    if not 0 <= reserve_gib < memory_gib or bandwidth_gbs <= 0:
        raise ValueError("require positive bandwidth and a reserve below memory")
    cache = cache_bytes(context)
    profiles = report()["profiles"]
    for p in profiles.values():
        # 6 of 256 experts, all 43 layers. The current checked projection
        # validates the result before publishing, so reads every block twice.
        selected = p["expert_bytes"] // 256 * 6
        active = selected + p["shared_expert_bytes"]
        free = memory_gib - reserve_gib - p["file_bytes"]/GIB
        p.update(weight_gib=round(p["file_bytes"]/GIB, 3), margin_gib=round(free, 3),
                 fits_weight_budget=free >= 0, selected_expert_bytes=selected,
                 margin_after_cache_gib=round(free-2*cache/GIB, 3),
                 all_expert_read_bytes=active, all_expert_checked_bytes=2*active,
                 all_expert_checked_ms=round(2*active/(bandwidth_gbs*1e6), 3),
                 checked_read_bytes=2*selected,
                 single_pass_ms=round(selected/(bandwidth_gbs*1e6), 3),
                 checked_two_pass_ms=round(2*selected/(bandwidth_gbs*1e6), 3))
    return {"memory_gib": memory_gib, "reserve_gib": reserve_gib,
            "context": context, "fp32_cache_bytes": cache, "fp32_cache_with_candidate_bytes": 2*cache,
            "assumed_bandwidth_GB_s": bandwidth_gbs,
            "scope": "Cold expert reads. all_expert fields include shared weights. Excludes dense layers, reuse, "
                     "attention, compute and scheduling. Cache is separate from the OS and scratch reserve.",
            "profiles": profiles}
