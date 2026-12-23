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


# Profiles are local to a benchmark build and CPU placement. The compiler never
# reads these files. Retain raw trials so reported rates can be recomputed.
LEVELS = ("l1", "l2", "l3", "dram")
PROFILE_SCHEMA = "cke.q6.calibration.v1"


def profile_rates(profile, identity):
    if (not isinstance(profile, dict) or profile.get("schema") != PROFILE_SCHEMA
            or profile.get("identity") != identity or not isinstance(profile.get("samples"), dict)):
        raise ValueError("incompatible Q6 profile, recalibrate on this build and CPU set")
    rates = {}
    for key in (*LEVELS, "compute"):
        samples = profile["samples"].get(key)
        if not isinstance(samples, list) or len(samples) < 3 or not all(
            type(value) in (float, int) and isfinite(value) and value > 0 for value in samples
        ):
            raise ValueError(f"invalid calibration samples for {key}")
        rates[key] = median(samples)
    return rates


def cache_domains(caches, workers):
    """One private L1/L2 per worker and one shared LLC. Never sum CCD capacities."""
    capacities = {}
    for level in ("1", "2", "3"):
        entries = [c for c in caches if c["level"] == level and c["type"] in ("Data", "Unified")]
        domains = {c["shared_cpu_list"] for c in entries}
        expected = 1 if level == "3" else workers
        if len(entries) != expected or len(domains) != expected:
            raise ValueError("pin one CPU per physical core in a single L3 domain")
        sizes = {c["size"] for c in entries}
        if len(sizes) != 1:
            raise ValueError("mixed cache sizes, pin a homogeneous CPU set")
        size = sizes.pop()
        factors = {"K": 1024, "M": 1024**2, "G": 1024**3}
        if size[-1:] not in factors or int(size[:-1]) <= 0:
            raise ValueError("unknown cache size")
        capacities["l" + level] = int(size[:-1]) * factors[size[-1]]
    return capacities


def hierarchical_roofline(plan, route, capacities, rates, *, usable=0.8):
    """Conditional transfer model, not PMU measurements or a selection policy.

    Estimate input reads at each boundary. Output stores count once. Assume
    full K panels and one activation read per dot. A compact M4 job shares
    weights across groups of four rows within a tile, including partial tails.
    """
    if not 0 < usable <= 1:
        raise ValueError("cache fraction must be in (0, 1]")
    m, n, _ = plan["shape"]
    a, b, c = (plan["payload_bytes"][k] for k in ("q8_k", "q6_k", "fp32"))
    tm, tn = route["tile"] or [(m + route["dispatch_budget"] - 1) // route["dispatch_budget"], n]
    tm, tn = min(tm, m), min(tn, n)
    jobs_m = (m + tm - 1) // tm
    jobs_n = (n + tn - 1) // tn
    group = 4 if route["compact_m4"] else 1
    groups = (m // tm) * ((tm + group - 1) // group) + ((m % tm + group - 1) // group)
    stripe = min(group, tm) * (a // m) + b // n
    panel = tm * (a // m) + tn * (b // n) + tm * tn * 4
    fits = {"l1": stripe <= capacities["l1"] * usable,
            "l2": panel <= capacities["l2"] * usable,
            "l3": plan["ideal_bytes"] <= capacities["l3"] * usable}
    # L1 stripe reuse reduces activation fetches. L2 panel reuse additionally
    # reduces weight fetches. Inter-tile reuse below L3 is intentionally excluded.
    l1 = a * n + b * groups + c
    l2 = a * jobs_n + b * groups + c if fits["l1"] else l1
    l3 = a * jobs_n + b * jobs_m + c if fits["l2"] else l2
    # Two explicit DRAM scenarios. The warm case assumes a fully resident
    # footprint when it fits. Otherwise charge one pass, never claim a miss count.
    traffic = dict(l1=l1, l2=l2, l3=l3, dram=0 if fits["l3"] else plan["ideal_bytes"])
    stages = {level: traffic[level] / (1e6 * rates[level]) for level in LEVELS}
    stages["compute"] = plan["equivalent_ops"] / (1e6 * rates["compute"])
    warm = max(stages.values())
    return dict(assumed_usable_fraction=usable, stripe_bytes=stripe, panel_bytes=panel,
                fits=fits, modeled_warm_bytes=traffic, modeled_warm_ms=stages,
                warm_estimate_ms=warm, warm_limits=[k for k, t in stages.items() if t == warm],
                cold_estimate_ms=max(warm, plan["ideal_bytes"] / (1e6 * rates["dram"])))
