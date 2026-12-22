"""Advisory roofline model. Pure calculations, no host probing or dispatch changes."""

from math import isfinite
from statistics import median


def q6_prefill(m, n, k, *, bandwidth_gbs=None, compute_gops=None):
    """Ideal one-pass payload for packed inputs, no bias and a fresh FP32 output."""
    if any(type(x) is not int or x <= 0 for x in (m, n, k)) or k % 256:
        raise ValueError("expected positive M, N and K with K divisible by 256")
    for rate in (bandwidth_gbs, compute_gops):
        if rate is not None and (not isfinite(rate) or rate <= 0):
            raise ValueError("capacity must be finite and positive")
    # include/ckernel_quant.h packs 256 values plus scales and block sums.
    payload = dict(q8_k=m * (k // 256) * 292, q6_k=n * (k // 256) * 210, fp32=m * n * 4)
    operations = 2 * m * n * k
    total = sum(payload.values())
    stages = {
        "payload": total / (bandwidth_gbs * 1e6) if bandwidth_gbs else None,
        "compute": operations / (compute_gops * 1e6) if compute_gops else None,
    }
    complete = None not in stages.values()
    # A hot replay may avoid DRAM almost entirely. Keep the one-pass
    # scenario distinct from the compute-only proxy in component_ms.
    limit = "unknown"
    if complete:
        limit = "tie" if stages["payload"] == stages["compute"] else max(stages, key=stages.get)
    return dict(scenario="one_pass_dram", shape=[m, n, k], equivalent_ops=operations, payload_bytes=payload,
                ideal_bytes=total, ideal_ops_per_byte=operations / total,
                component_ms=stages, estimate_ms=max(stages.values()) if complete else None,
                predicted_limit=limit)


def summarize(plan, samples_ms):
    if not samples_ms or not all(isfinite(t) and t > 0 for t in samples_ms):
        raise ValueError("expected positive finite timings")
    elapsed = median(samples_ms)
    estimate = plan["estimate_ms"]
    return dict(median_ms=elapsed, samples_ms=samples_ms,
                equivalent_gops=plan["equivalent_ops"] / (elapsed * 1e6),
                effective_payload_gbs=plan["ideal_bytes"] / (elapsed * 1e6),
                observed_over_estimate=elapsed / estimate if estimate else None)


def amdahl_speedup(fraction, speedup, overhead=0.0):
    """Fraction and added overhead are in units of baseline critical-path time."""
    if not 0 <= fraction <= 1 or not isfinite(speedup) or speedup <= 0 or not (
        isfinite(overhead) and overhead >= 0
    ):
        raise ValueError("invalid critical-path fraction, speedup or overhead")
    return 1 / (1 - fraction + fraction / speedup + overhead)
