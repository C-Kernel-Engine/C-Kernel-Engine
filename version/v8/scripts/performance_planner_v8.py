"""Advisory roofline model. Pure calculations, no host probing or dispatch changes."""

from math import isfinite
from statistics import median


def weight_lookahead(lowered, *, direct, free_bytes, spare_gbs, lead_ns, line_bytes):
    """Bound an advisory probe to one following, immutable, direct-read panel.

    The caller must confirm actual physical reads for each (provider, argument)
    pair. A logical weight reference alone cannot establish packed storage.
    GB/s * ns gives bytes. This is spare capacity after the current operation.
    """
    if (any(type(v) is not int or v < 0 for v in (free_bytes, line_bytes))
            or not line_bytes or line_bytes & (line_bytes - 1)
            or any(type(v) not in (int, float) or not isfinite(v) or v < 0
                   for v in (spare_gbs, lead_ns))):
        raise ValueError("invalid cache, bandwidth or overlap budget")
    budget = int(min(free_bytes, spare_gbs * lead_ns))
    weights = lowered["memory"]["weights"]
    entries = {e["name"]: e for e in weights["entries"]}
    if len(entries) != len(weights["entries"]) or lowered.get("errors"):
        raise ValueError("invalid lowered weight plan")
    ops = lowered["operations"]
    result = []
    for prev, op in zip(ops, ops[1:]):
        used = {a.get("weight_ref") for a in prev["args"]}
        remaining = budget
        for arg in op["args"]:
            ref = arg.get("weight_ref")
            if not ref or ref in used or (op["function"], arg["name"]) not in direct:
                continue
            entry = entries[ref]
            start, size = entry["offset"], entry["size"]
            if (type(start) is not int or type(size) is not int or start < 0
                    or size <= 0 or start + size > weights["size"]):
                raise ValueError("invalid weight extent")
            # Reserve a line for unknown alignment of the runtime base.
            length = min(size, max(0, remaining - line_bytes)) // line_bytes * line_bytes
            if length:
                result.append(dict(after_idx=prev["idx"], consumer_idx=op["idx"],
                                   weight_ref=ref, probe_bytes=length))
                remaining -= length + line_bytes
                used.add(ref)
    return result


def gqa_ring_plan(rows, heads, kv_heads, dim, pos, capacity):
    """FP32 cache footprint and work for attention_gqa_ring_append_f32."""
    if (any(type(x) is not int or not 0 < x <= 2147483647
            for x in (rows, heads, kv_heads, dim, capacity))
            or type(pos) is not int or pos < 0 or pos + rows > 2147483647 or heads % kv_heads):
        raise ValueError("invalid grouped-query ring geometry")
    fresh = min(rows, max(0, capacity - pos))
    wrapped = rows - fresh
    # Fresh query r sees pos+r+1 tokens. Once full, each query sees capacity.
    pairs = fresh * (2 * pos + fresh + 1) // 2 + wrapped * capacity
    return dict(cache_bytes=2 * capacity * kv_heads * dim * 4,
                query_key_pairs=pairs * heads, dot_and_value_ops=4 * pairs * heads * dim,
                prefix_rows=fresh, overwrite_barriers=wrapped,
                prefix_tasks=fresh * heads, tasks_per_overwrite=heads if wrapped else 0,
                parallel_prefix=fresh * heads * (pos + fresh) >= 2048,
                parallel_overwrite=wrapped > 0 and heads * capacity >= 2048)


def lowbit_panel(kind, m, n, k):
    """Ideal packed payload for an ordered FP32 or Q8_K activation projection."""
    sizes = {"IQ1_S": 50, "IQ1_M": 56, "Q2_K": 84, "IQ4_XS": 136,
             "IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82, "IQ3_XXS": 98,
             "IQ3_S": 110, "Q3_K": 110}
    if (kind not in sizes or any(type(x) is not int or x <= 0 for x in (m, n, k))
            or k % 256):
        raise ValueError("invalid low-bit panel")
    activation = "f32" if kind in {"IQ1_S", "IQ1_M", "Q2_K", "IQ4_XS"} else "q8_k"
    payload = {"weights": n * (k // 256) * sizes[kind], "output": m * n * 4,
               activation: m * (k // 256) * (1024 if activation == "f32" else 292)}
    tiled = m > 1 and kind in {"IQ2_XXS", "IQ2_S", "IQ3_XXS", "IQ3_S"}
    return dict(shape=[m, n, k], activation=activation, equivalent_ops=2*m*n*k,
                payload_bytes=payload, ideal_bytes=sum(payload.values()), estimate_ms=None,
                vnni_candidate_tile=[32, 4] if tiled else None)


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


def rank_providers(calls, rows, wall_ms, speedup, *, target_ms=None, workers=None):
    """What if one physical implementation sped up on this serial trace?

    X-Ray validates order and coverage first. Keep different contracts apart,
    and keep all uninstrumented work in the wall-time denominator.
    """
    if any(type(n) not in (float, int) or not isfinite(n) or n <= 0
           for n in (wall_ms, speedup, *(() if target_ms is None else (target_ms,)))):
        raise ValueError("expected positive finite time and speedup")
    if speedup <= 1:
        raise ValueError("hypothetical provider speedup must exceed one")
    groups = {}
    previous_end = 0.0
    has_cpu = None
    for op, row in zip(calls, rows, strict=True):
        elapsed = row["time_us"]
        if type(elapsed) not in (float, int) or not isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid timer")
        start, end = row.get("start_us"), row.get("end_us")
        # CK_PROFILE rounds each of these three fields to 0.1 microseconds.
        if (any(type(t) not in (float, int) or not isfinite(t) for t in (start, end))
                or start < previous_end or end < start or end > wall_ms * 1000 + 0.05
                or abs(end - start - elapsed) > 0.151):
            raise ValueError("invalid or overlapping CK_PROFILE intervals")
        previous_end = end
        abi = op.get("call_abi") or {}
        execution = op.get("resolved_execution") or {}
        provider = abi.get("kernel_id") or execution.get("kernel_id")
        if provider and execution.get("kernel_id", provider) != provider:
            raise ValueError("inconsistent provider identity")
        contract = execution.get("numerical_contract")
        reduction = op.get("prefill_row_reduction")
        if any(value is not None and not isinstance(value, str)
               for value in (provider, contract, reduction)):
            raise ValueError("invalid provider or numerical contract")
        key = (provider, row["kernel"], contract, reduction)
        # Incomplete identities are useful individual timings, never evidence
        # that another call has the same reduction or optimization opportunity.
        if not provider or not key[2]:
            key += (op["idx"],)
        group = groups.setdefault(key, dict(selected_map=provider, kernel=row["kernel"],
                                            contract=key[2], row_reduction=key[3],
                                            call_indices=[], time_us=0.0))
        # CK_PROFILE measures process CPU across all workers. Never treat
        # absent CPU timers as zero or average per-call ratios.
        if has_cpu is None:
            has_cpu = "cpu_time_us" in row
        if has_cpu != ("cpu_time_us" in row):
            raise ValueError("incomplete CPU timing coverage")
        if has_cpu:
            cpu = row["cpu_time_us"]
            if type(cpu) not in (float, int) or not isfinite(cpu) or cpu < 0:
                raise ValueError("invalid CPU timer")
            group["cpu_time_us"] = group.get("cpu_time_us", 0.0) + cpu
        group["time_us"] += elapsed
        group["call_indices"].append(op["idx"])
    total = sum(g["time_us"] for g in groups.values()) / 1000
    if not groups or total > wall_ms:
        raise ValueError("need non-overlapping timers within the same measured wall interval")
    # Aggregate physical symbols for profiling only. They can span distinct
    # reductions, so do not apply a shared speedup to these totals.
    physical = {}
    ranked = sorted(groups.values(), key=lambda g: -g["time_us"])
    for group in ranked:
        ms = group["time_us"] / 1000
        share = ms / wall_ms
        bucket = physical.setdefault(group["kernel"], dict(kernel=group["kernel"], calls=0,
                                                          wall_share=0.0, groups=0))
        if has_cpu:
            group["average_cpu_cores"] = group["cpu_time_us"] / group["time_us"] if ms else None
            for field in ("time_us", "cpu_time_us"):
                bucket[field] = bucket.get(field, 0.0) + group[field]
            bucket["average_cpu_cores"] = (bucket["cpu_time_us"] / bucket["time_us"]
                                           if bucket["time_us"] else None)
        bucket["wall_share"] += share
        bucket["calls"] += len(group["call_indices"])
        bucket["groups"] += 1
        floor = wall_ms - ms
        factor = amdahl_speedup(share, speedup)
        group.update(wall_share=share, projected_speedup=factor, projected_ms=wall_ms / factor,
                     irreducible_ms_if_only_this_group_changes=floor)
        if target_ms is not None:
            group["required_speedup"] = (1.0 if target_ms >= wall_ms else
                                         ms / (target_ms - floor) if target_ms > floor else None)
    occupancy = None
    if workers is not None:
        if type(workers) is not int or workers <= 0 or not has_cpu or not total:
            raise ValueError("worker accounting needs positive workers and complete CPU timers")
        # Gaps between timers are unknown. They cannot be charged as idle CPU.
        cpu_ms = sum(group["cpu_time_us"] for group in ranked) / 1000
        occupancy = dict(workers=workers, covered_wall_ms=total, coverage=total / wall_ms,
                         process_cpu_ms=cpu_ms, average_cpu_cores=cpu_ms / total,
                         worker_capacity_fraction=cpu_ms / (workers * total))
    return dict(scenario="one_provider_at_a_time", assumed_speedup=speedup,
                profiled_occupancy=occupancy,
                wall_ms=wall_ms, target_ms=target_ms, unprofiled_ms=wall_ms - total,
                physical_totals=sorted(physical.values(), key=lambda g: -g["wall_share"]),
                providers=ranked)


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


def q6_geometry(plan, workers, capacities, rates, *, usable=0.8):
    """Rank existing M4 output partitions. Tail waves pay for their busiest tile.

    This is a shortlist, not a dispatch decision. Count packed panel bytes,
    available jobs and worker imbalance before observing any route timings.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("invalid worker count")
    m, n, _ = plan["shape"]
    if m < 4 or workers == 1:
        return []
    candidates = []
    for tm in (4, 8, 16, 32, 64):
        if tm > max(4, 2 * m - 1):
            break
        for tn in (16, 32, 64, 128, 256):
            jobs = ((m + tm - 1) // tm) * ((n + tn - 1) // tn)
            if jobs < workers or tn > n:
                continue
            route = dict(tile=[tm, tn], dispatch_budget=workers, compact_m4=True)
            cost = hierarchical_roofline(plan, route, capacities, rates, usable=usable)
            waves = (jobs + workers - 1) // workers
            utilization = m * n / (workers * waves * min(m, tm) * tn)
            candidates.append(dict(tile=[tm, tn], jobs=jobs, waves=waves,
                                   utilization=utilization, panel_bytes=cost["panel_bytes"],
                                   fits_l2=cost["fits"]["l2"], limits=cost["warm_limits"],
                                   estimate_ms=cost["warm_estimate_ms"] / utilization))
    # For equal ceilings prefer private-cache fit and fewer dispatch jobs.
    return sorted(candidates, key=lambda c: (c["estimate_ms"], not c["fits_l2"],
                                             c["jobs"], c["tile"]))


def verified_q6_route(measurements, *, minimum_gain=1.05):
    """Select on alternating rounds. Veto on independent held-out rounds."""
    if not isfinite(minimum_gain) or minimum_gain < 1.05:
        raise ValueError("require at least five percent paired gain")
    baseline = measurements["default"]
    samples = baseline["samples_ms"]
    if len(samples) < 10 or baseline["route"]["tiled_parity"]:
        return dict(selected="default", reason="insufficient samples or distinct arithmetic")
    def valid(times):
        return len(times) == len(samples) and all(isfinite(t) and t > 0 for t in times)
    if not valid(samples):
        raise ValueError("invalid baseline timings")
    candidates = []
    for name, row in measurements.items():
        route = row["route"]
        if (not name.startswith("geometry_") or route == baseline["route"]
                or route["dispatch_budget"] != baseline["route"]["dispatch_budget"]
                or not route["compact_m4"] or route["tiled_parity"]
                or not route["tile"] or not valid(row["samples_ms"])):
            continue
        ratios = [a / b for a, b in zip(samples, row["samples_ms"])]
        candidates.append((median(ratios[::2]), name, ratios[1::2]))
    if not candidates:
        return dict(selected="default", reason="no compatible candidate")
    gain, name, holdout = max(candidates)
    wins = sum(x > 1 for x in holdout)
    median_gain = median(samples) / median(measurements[name]["samples_ms"])
    promote = (min(gain, median(holdout), median_gain) >= minimum_gain
               and wins * 5 >= 4 * len(holdout))
    return dict(selected=name if promote else "default", candidate=name,
                training_gain=gain, holdout_gain=median(holdout), median_gain=median_gain,
                holdout_wins=wins, holdout_count=len(holdout),
                reason="verified" if promote else "unstable or below threshold")


def q6_geometry_header(routes):
    """Generate an opt-in native lookup with no user-supplied C fragments."""
    lines = ["#define CK_Q6_GEOMETRY_V1 1",
             "static inline int ck_q6_geometry_v1(int m, int n, int k, int workers, int *tm, int *tn) {"]
    seen = set()
    for m, n, k, workers, tm, tn in routes:
        if (any(type(x) is not int or not 0 < x <= 2147483647 for x in (m, n, k, workers, tm, tn))
                or m < 4 or workers < 2 or k % 256 or tm not in (4, 8, 16, 32, 64)
                or tn not in (16, 32, 64, 128, 256) or (m, n, k, workers) in seen):
            raise ValueError("invalid or duplicate Q6 geometry")
        seen.add((m, n, k, workers))
        lines.append(f"    if (m == {m} && n == {n} && k == {k} && workers == {workers}) "
                     f"{{ *tm = {tm}; *tn = {tn}; return 1; }}")
    return "\n".join(lines + ["    return 0;", "}", ""])


def direct_k_panel(kind, m, n, k):
    """Candidate geometry for one direct GEMM worker, prior to ISA/debug checks.

    A threaded call can have different output widths on different workers.
    This describes the unprepared entry only. Prepared maps choose independently.
    """
    if (kind != "q5_k" or
            any(type(v) is not int or v <= 0 for v in (m, n, k)) or k % 256):
        raise ValueError("invalid direct K panel")
    eligible = m >= 4
    return dict(shape=[m, n, k], weight=kind, candidate="4x1",
                geometry_eligible=eligible,
                requires="avx2+fma",
                row_tail=m % 4 if eligible else m,
                temporary_panel_bytes=0,
                retained_weight_bytes=0, advisory_only=True)


def packed_q4_plan(m, n, k, lanes):
    """One read of an interleaved Q4_K panel including unpacked scale bytes."""
    if (any(type(v) is not int or v <= 0 for v in (m, n, k, lanes))
            or k % 256 or lanes not in (8, 16)):
        raise ValueError("invalid Q4_K projection geometry")
    padded = (n + lanes - 1) // lanes * lanes
    # 128 nibble bytes + 16 scale/min bytes + two binary16 scales + one byte per lane for the active count and padding.
    payload = dict(q4_k_interleaved=padded * (k // 256) * 149,
                   q8_k=m * (k // 256) * 292, fp32=m*n*4)
    return dict(shape=[m, n, k], equivalent_ops=2*m*n*k, payload_bytes=payload,
                ideal_bytes=sum(payload.values()), estimate_ms=None)


def paired_route_evidence(baseline, candidate, *, exact, minimum_gain=1.05):
    """Require both alternating subsets and at least 80 percent holdout wins."""
    if (len(baseline) != len(candidate) or len(baseline) < 10 or len(baseline) % 2
            or not all(type(t) in (float, int) and isfinite(t) and t > 0 for t in [*baseline, *candidate])
            or not isfinite(minimum_gain) or minimum_gain < 1):
        raise ValueError("need at least five valid pairs in each half")
    gains = [a / b for a, b in zip(baseline, candidate)]
    train, holdout = gains[::2], gains[1::2]
    overall = median(baseline) / median(candidate)
    wins = sum(r > 1 for r in holdout)
    promote = (exact is True and min(median(train), median(holdout), overall) >= minimum_gain
               and wins * 5 >= len(holdout) * 4)
    return dict(promote=promote, exact=exact,
                training_gain=median(train), holdout_gain=median(holdout), median_gain=overall,
                holdout_wins=wins, holdout_count=len(holdout))


def verified_training_route(ir, baseline, candidate, oracle, timings, *, minimum_gain=1.05):
    """A schedule change must preserve both traversals and improve measured step time."""
    from version.v8.scripts.xray_numerical_parity_v8 import compare_training_stitch

    reference = compare_training_stitch(ir, baseline, oracle)
    proposed = compare_training_stitch(ir, candidate, oracle)
    delta = compare_training_stitch(ir, candidate, baseline)
    exact = (reference["passed"] and proposed["passed"]
             and all(row["byte_exact"] for row in delta["checkpoints"]))
    if set(timings) != {"forward", "backward", "step"}:
        raise ValueError("paired forward, backward and full-step measurements required")
    reports = {}
    for phase in ("forward", "backward", "step"):
        before, after = timings[phase]
        if len(before) != len(timings["step"][0]):
            raise ValueError("inconsistent training trial counts")
        reports[phase] = paired_route_evidence(
            before, after, exact=exact, minimum_gain=minimum_gain if phase == "step" else 1.0)
    return dict(promote=all(report["promote"] for report in reports.values()), phases=reports,
                baseline=reference, candidate=proposed, exact=exact)


def verified_q4_route(baseline, candidate, *, exact, minimum_gain=1.05):
    """Choose between two implementations of the pairwise split-min reduction."""
    return verified_tile_route(baseline, candidate, exact=exact, minimum_gain=minimum_gain, tile="x16_4m")


def verified_tile_route(baseline, candidate, *, exact, minimum_gain=1.05, tile="4x4"):
    """Require exact arithmetic and consistent wins on unseen pairs."""
    result = paired_route_evidence(baseline, candidate, exact=exact, minimum_gain=minimum_gain)
    return dict(selected=tile if result.pop("promote") else "default", **result)


def q4_geometry_header(routes, *, probe_decode=False):
    """Emit numeric keys only. A different shape or thread count falls through."""
    lines = ["#define CK_Q4_GEOMETRY_V1 1",
             "static inline int ck_q4_geometry_v1(int m, int n, int k, int workers) {"]
    seen = set()
    for m, n, k, workers in routes:
        key = m, n, k, workers
        if (any(type(v) is not int or not 0 < v <= 2147483647 for v in key)
                or m < 16 or m % 4 or k % 256 or workers < 2 or key in seen):
            raise ValueError("invalid or duplicate Q4_K route")
        seen.add(key)
        lines.append(f"    if (m == {m} && n == {n} && k == {k} && workers == {workers}) return 1;")
    lines.extend(["    (void)m; (void)n; (void)k; (void)workers;", "    return 0;", "}"])
    if probe_decode:
        # Prefill qualification does not promote decode. This opt-in trial
        # only considers matrices from the profile and needs a cache hit.
        lines += ["#define CK_Q4_DECODE_PROBE_V1 1",
                  "static inline int ck_q4_decode_probe_v1(int n, int k, int workers) {"]
        for n, k, workers in sorted({key[1:] for key in seen if key[1] % 16 == 0}):
            lines.append(f"    if (n == {n} && k == {k} && workers == {workers}) return 1;")
        lines += ["    (void)n; (void)k; (void)workers;", "    return 0;", "}"]
    return "\n".join(lines) + "\n"


def verified_arm_gemv(geometry, trials, *, min_gain=1.05):
    """Recommend within one exact reduction, CPU, shape and pair of fresh inputs."""
    if not isfinite(min_gain) or min_gain < 1:
        raise ValueError("invalid minimum gain")
    paths = geometry["compiled_paths"]
    names = [path["provider"] for path in paths]
    if not names or len(set(names)) != len(names) or set(trials) != set(names):
        raise ValueError("missing or duplicate provider")
    baseline = geometry["reference"]
    if baseline not in trials:
        raise ValueError("missing reference")
    ref_runs = trials[baseline]
    if len(ref_runs) != 2 or ref_runs[0]["seed"] == ref_runs[1]["seed"]:
        raise ValueError("expected distinct calibration and holdout seeds")
    reduction = next(p["reduction"] for p in paths if p["provider"] == baseline)
    rejected, times = {}, {}
    for path in paths:
        name = path["provider"]
        runs = trials[name]
        if len(runs) != 2:
            raise ValueError("expected calibration and holdout")
        pair = []
        for run, ref in zip(runs, ref_runs):
            samples = run["samples_ns"]
            if run["seed"] != ref["seed"] or len(samples) != len(ref["samples_ns"]):
                raise ValueError("unmatched inputs or sample counts")
            if len(samples) < 3 or any(type(x) is not int or x <= 0 for x in samples):
                raise ValueError("invalid timing samples")
            pair.append(median(samples))
        times[name] = pair
        if path["reduction"] != reduction:
            rejected[name] = "different reduction"
        elif any(run["exact"] is not True for run in runs):
            rejected[name] = "byte mismatch"
    if baseline in rejected:
        raise ValueError("invalid reference")
    for name in names:
        if name != baseline and name not in rejected and any(
                b <= c or b / c < min_gain for b, c in zip(times[baseline], times[name])):
            rejected[name] = "insufficient gain on calibration or holdout"
    chosen = min((n for n in names if n not in rejected), key=lambda n: (times[n][0], n))
    return dict(provider=chosen, required_reduction=reduction, rejected=rejected,
                median_ns=times, minimum_gain=min_gain,
                holdout_speedup=times[baseline][1] / times[chosen][1])


# Restrict probes to the exact call ABIs whose arithmetic the probe executes.
MIXED_PREFILL = {
    "q5_k": ("gemm_nt_q5_k_parallel_dispatch_with_scratch",
             "q5_k_weight_q8_k_input_avx2_fma_fp32_output", None),
    "q4_k": ("gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch",
             "q4_k_x_q8_k_repacked_matmul_fp32", "q4k_q8k_packed_meta_superblock.v1"),
}


def mixed_shapes(ir, prompt_rows):
    """Group equivalent compiler calls. The call's M is capacity, not live M."""
    if ir.get("mode") != "prefill" or type(prompt_rows) is not int or prompt_rows < 4:
        raise ValueError("need batched prefill with at least four rows")
    groups, seen = {}, set()
    functions = {spec[0]: kind for kind, spec in MIXED_PREFILL.items()}
    for op in ir["operations"]:
        kind = functions.get(op.get("function"))
        if not kind:
            continue
        idx = op["idx"]
        if type(idx) is not int or idx < 0 or idx in seen:
            raise ValueError("invalid call index")
        seen.add(idx)
        ex = op["resolved_execution"]
        _, contract, reduction = MIXED_PREFILL[kind]
        kernel = "gemm_nt_q5_k" if kind == "q5_k" else "gemm_nt_q4_k_q8_k"
        if (ex.get("kernel_id") != kernel or ex.get("numerical_contract") != contract
                or op.get("prefill_row_reduction") != reduction):
            raise ValueError(f"unsupported reduction at call {idx}")
        args = {a["name"]: a["expr"] for a in op["args"]}
        if len(args) != len(op["args"]) or args.get("bias") != "NULL":
            raise ValueError(f"expected unbiased projection at call {idx}")
        if any(not isinstance(args.get(d), str) or not args[d].isascii() or not args[d].isdigit()
               for d in ("M", "N", "K")):
            raise ValueError(f"non-literal projection shape at call {idx}")
        capacity, n, k = (int(args[key]) for key in ("M", "N", "K"))
        if not prompt_rows <= capacity or n <= 0 or k <= 0 or k % 256:
            raise ValueError(f"incompatible dimensions at call {idx}")
        if kind == "q5_k":
            scratch = prompt_rows * (k // 256) * 292
            if (not args.get("scratch") or args["scratch"] == "NULL"
                    or int(args["scratch_bytes"]) < scratch):
                raise ValueError(f"insufficient Q8_K scratch at call {idx}")
        groups.setdefault((kind, prompt_rows, n, k), []).append(idx)
    if not groups:
        raise ValueError("no supported Q4_K or Q5_K prefill calls")
    return groups


def mixed_geometry(kind, m, n, k, workers, l2):
    """Rank Q5 output jobs and describe candidate Q4 packed panels, per worker."""
    if (kind not in MIXED_PREFILL or any(type(x) is not int or x <= 0
            for x in (m, n, k, workers, l2)) or k % 256 or workers < 2 or m < 4):
        raise ValueError("invalid mixed geometry")
    q5 = kind == "q5_k"
    if q5 and not 64 <= m <= 256:
        raise ValueError("prepared Q5_K output jobs require 64 through 256 rows")
    blocks = k // 256
    q8 = blocks * 292
    packed_rows = m if q5 else m - m % 4
    plan = dict(kind=kind, shape=[m, n, k], workers=workers, private_l2_bytes=l2,
                packed_rows=packed_rows, residual_rows=m-packed_rows,
                weight_bytes=n*blocks*(176 if q5 else 144), output_bytes=m*n*4,
                activation_bytes=m*(k*4 if q5 else q8), scratch_bytes=m*q8 if q5 else 0,
                contract=MIXED_PREFILL[kind][1], equivalent_ops=2*m*n*k)
    if not q5:
        # The dispatcher owns selection. x8 and x16 include scales and lane metadata.
        plan["vnni_panels"] = [
            dict(lanes=w, panels=(n+w-1)//w, final_lanes=(n-1)%w+1,
                 prepared_bytes=packed_q4_plan(m, n, k, w)["payload_bytes"]["q4_k_interleaved"]) for w in (8, 16)]
        return plan
    plan["prepared_bytes"] = n*blocks*276
    candidates = []
    for width in (16, 32, 64, 128):
        jobs = (n+width-1)//width
        waves = (jobs+workers-1)//workers
        # One output job reuses its weight slice over groups of four Q8 rows.
        panel = min(n, width)*(blocks*276 + 4*4) + 4*q8
        candidates.append(dict(columns=width, jobs=jobs, waves=waves,
                               utilization=n/(waves*workers*width), panel_bytes=panel,
                               fits_l2=5*panel <= 4*l2))
    plan["ranked"] = sorted(candidates, key=lambda c: (
        not c["fits_l2"], -c["utilization"], c["jobs"], c["columns"]))
    return plan


def verified_mixed_schedule(rounds):
    """Choose on one input, veto on another. A win is local evidence only."""
    if len(rounds) != 2 or rounds[0]["seed"] == rounds[1]["seed"]:
        raise ValueError("need separate calibration and holdout inputs")
    first, second = rounds
    if (first["route"] != second["route"] or set(first["ms"]) != set(second["ms"])
            or first.get("active") != second.get("active")
            or len(first["ms"]["default"]) != len(second["ms"]["default"])):
        raise ValueError("inconsistent exposure")
    for run in rounds:
        baseline = run["ms"]["default"]
        if run["exact"] is not True or len(baseline) < 10:
            raise ValueError("require byte parity and ten paired rounds per seed")
        for values in run["ms"].values():
            if len(values) != len(baseline) or any(
                    type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in values):
                raise ValueError("invalid paired samples")

    def gain(run, name):
        return [a/b for a, b in zip(run["ms"]["default"], run["ms"][name])]

    name = max(sorted(first["ms"]), key=lambda key: median(gain(first, key)))
    train, test = gain(first, name), gain(second, name)
    wins = sum(x > 1 for x in test)
    stable = (min(median(train), median(test), *(median(r["ms"]["default"]) /
              median(r["ms"][name]) for r in rounds)) >= 1.05 and 5*wins >= 4*len(test))
    return dict(candidate=name, selected=name if stable else "default",
                calibration_gain=median(train), holdout_gain=median(test), holdout_wins=wins)


def q5_geometry_header(routes):
    """Emit only validated integer literals and exact pool/shape matches."""
    if not routes:
        raise ValueError("no Q5_K routes")
    lines = ["#define CK_Q5_GEOMETRY_V1 1",
             "static inline void ck_q5_geometry_v1(int m, int n, int k, int workers, "
             "int *columns, int *parallel) {"]
    seen = set()
    for m, n, k, workers, width, parallel in routes:
        key = m, n, k, workers
        if (any(type(i) is not int or not 0 < i <= 2147483647 for i in key)
                or not 64 <= m <= 256 or workers < 2 or k % 256 or key in seen
                or type(width) is not int or width not in (16, 32, 64, 128)
                or type(parallel) is not int or parallel not in (0, 1)):
            raise ValueError("invalid or duplicate Q5_K schedule")
        seen.add(key)
        lines.append(f"    if (m == {m} && n == {n} && k == {k} && workers == {workers}) "
                     f"{{ *columns = {width}; *parallel = {parallel}; return; }}")
    return "\n".join(lines + ["}", ""])


def q4_segment_header(routes):
    """One opt-in x16 layout per measured segment sequence. M=0 defers x8 packing."""
    lines = ["#define CK_Q4_SEGMENTS_V1 1",
             "static inline int ck_q4_segments_v1(int m, int n, int k, int workers) {"]
    seen = set()
    for rows, n, k, workers in routes:
        key = n, k, workers
        if (not rows or any(type(v) is not int or not 0 < v <= 2147483647
                            for v in (*rows, *key)) or min(rows) < 4 or max(rows) > 512
                or n % 16 or k % 256 or workers < 2 or key in seen):
            raise ValueError("invalid or duplicate Q4 segment geometry")
        seen.add(key)
        match = " || ".join(f"m == {m}" for m in sorted(set(rows)))
        lines.append(f"    if (n == {n} && k == {k} && workers == {workers}) return m == 0 || {match};")
    lines.extend(["    (void)m; (void)n; (void)k; (void)workers;", "    return 0;", "}"])
    return "\n".join(lines) + "\n"


def cpu_occupancy(wall_ns, cpu_ns, workers, dispatch_ns, completion_wait_ns):
    """Report process occupancy, without inferring useful work from busy time."""
    values = wall_ns, cpu_ns, workers, dispatch_ns, completion_wait_ns
    if (any(type(v) is not int or v < 0 for v in values) or not wall_ns or not workers
            or completion_wait_ns > dispatch_ns or dispatch_ns > wall_ns):
        raise ValueError("invalid sequential pool counters")
    return dict(wall_ms=wall_ns / 1e6, process_cpu_ms=cpu_ns / 1e6,
                average_cpu_cores=cpu_ns / wall_ns,
                worker_capacity_fraction=cpu_ns / (workers * wall_ns),
                dispatch_ms=dispatch_ns / 1e6,
                outside_dispatch_ms=(wall_ns - dispatch_ns) / 1e6,
                completion_wait_ms=completion_wait_ns / 1e6)


def vision_geometry_header(routes):
    """Emit only verified, exact (token rows, outputs, inputs, active workers) keys."""
    lines = []
    seen = set()
    for kind, m, n, k, workers in routes:
        if (kind not in ("q8", "f16")
                or any(type(v) is not int or not 0 < v <= 2147483647 for v in (m, n, k, workers))
                or workers > m // 4 or n < 4 or k % 16
                or (kind == "q8" and (n % 4 or k % 32 or k > 8192))
                or (kind, m, n, k, workers) in seen):
            raise ValueError("invalid or duplicate vision geometry")
        seen.add((kind, m, n, k, workers))
    for kind in ("f16", "q8"):
        keys = [f"((m)=={m} && (n)=={n} && (k)=={k} && (t)=={w})"
                for name, m, n, k, w in sorted(seen) if name == kind]
        if keys:
            lines.append(f"#define CK_{kind.upper()}_TILE_4X4(m,n,k,t) (" + " || ".join(keys) + ")")
    return "\n".join(lines) + "\n"


def runtime_gate(samples, verified, references):
    """Evaluate one paired workload without pooling builds, inputs or CPUs."""
    if not references or len(set(references)) != len(references) or 'cke' in references:
        raise ValueError('distinct references required')
    if verified is not True:
        return dict(status='unverified')
    required = ('cke', *references)
    if any(name not in samples for name in required):
        return dict(status='missing_reference')
    if any(type(v) not in (int, float) or not isfinite(v) or v <= 0
           for name in required for v in samples[name]):
        raise ValueError('invalid time')
    count = len(samples['cke'])
    if count < 10 or count % 2 or any(len(samples[k]) != count for k in required):
        return dict(status='insufficient_pairs')
    ratios = {}
    for name in references:
        pairs = [a / b for a, b in zip(samples['cke'], samples[name])]
        if not all(isfinite(v) and v > 0 for v in pairs):
            raise ValueError('invalid ratio')
        holdout = pairs[1::2]
        ratios[name] = dict(calibration=median(pairs[::2]), holdout=median(holdout),
                            overall=median(samples['cke']) / median(samples[name]),
                            holdout_passes=sum(v <= 1.05 for v in holdout))
    if any(r['overall'] > 1.05 for r in ratios.values()):
        status = 'gap'
    elif any(max(r['calibration'], r['holdout']) > 1.05 or
             r['holdout_passes'] * 5 < (count // 2) * 4 for r in ratios.values()):
        status = 'unstable'
    else:
        status = 'within_5pct'
    return dict(status=status, pairs=count, ratios=ratios)


def q8_work(m, n, k, workers, tile):
    """FP32 input contract, logical bytes and dense-equivalent work."""
    if (any(type(v) is not int or not 0 < v <= 2147483647 for v in (m, n, k, workers))
            or k % 32 or k > 8192 or type(tile) is not int or tile not in (2, 4)):
        raise ValueError('unsupported Q8 panel')
    row_bytes = 34 * (k // 32)
    # Bound the concurrency by the number of complete row panels.
    panels = (m + tile - 1) // tile
    active = min(workers, panels)
    return dict(shape=[m, n, k], workers=workers, tile=tile, panels=panels, active=active,
                input_bytes=4*m*k, output_bytes=4*m*n, weight_bytes=n*row_bytes,
                panel_weight_bytes=panels*n*row_bytes, quantized_bytes=m*row_bytes,
                equivalent_ops=2*m*n*k)


def q8_estimate(work, rates):
    """Effective rates describe one CPU, thread placement, binary and route."""
    if any(type(rates[k]) not in (float, int) or not isfinite(rates[k]) or rates[k] <= 0
           for k in ('gops', 'gbs')):
        raise ValueError('invalid calibrated rate')
    payload = work['weight_bytes'] + work['input_bytes'] + work['output_bytes']
    memory = payload / (rates['gbs'] * 1e9)
    compute = work['equivalent_ops'] / (rates['gops'] * 1e9)
    return dict(seconds=max(memory, compute), memory_s=memory, compute_s=compute,
                limit='payload' if memory > compute else 'compute')


def q8_fit(rows):
    """Minimize median absolute relative error over observed roofline breakpoints."""
    if len(rows) < 3 or len({tuple(w['shape']) for w, _ in rows}) != len(rows):
        raise ValueError('need at least three distinct calibration shapes')
    if len({(w['workers'], w['tile']) for w, _ in rows}) != 1:
        raise ValueError('mixed route or thread calibration')
    if any(type(t) not in (int, float) or not isfinite(t) or t <= 0 for _, t in rows):
        raise ValueError('invalid calibration time')
    compute = [w['equivalent_ops'] / (t*1e9) for w, t in rows]
    bandwidth = [(w['weight_bytes'] + w['input_bytes'] + w['output_bytes']) / (t*1e9)
                 for w, t in rows]
    def loss(pair):
        rates = dict(gops=pair[0], gbs=pair[1])
        errors = [abs(q8_estimate(w, rates)['seconds']/t - 1) for w, t in rows]
        return median(errors), max(errors), pair
    selected = min(((c, b) for c in compute for b in bandwidth), key=loss)
    return dict(gops=selected[0], gbs=selected[1], calibration_mape_median=loss(selected)[0])


def q8_decision(prediction, timings, exact):
    """Require correct ranking, <=15% error on both routes and paired evidence."""
    if set(prediction) != {'pair', 'wide'} or set(timings) != set(prediction):
        raise ValueError('incomplete route comparison')
    if any(type(t) not in (int, float) or not isfinite(t) or t <= 0
           for t in prediction.values()):
        raise ValueError('invalid prediction')
    if any(type(t) not in (int, float) for values in timings.values() for t in values):
        raise ValueError('invalid timing')
    comparison = paired_route_evidence(timings['pair'], timings['wide'], exact=exact)
    errors = {k: median(timings[k])/prediction[k] - 1 for k in prediction}
    predicted_gain = prediction['pair']/prediction['wide']
    allow = (comparison['promote'] and predicted_gain >= 1.05
             and max(map(abs, errors.values())) <= .15)
    return dict(selected='wide' if allow else 'pair', residual=errors,
                predicted_gain=predicted_gain, observed_gain=comparison['median_gain'],
                holdout_gain=comparison['holdout_gain'], exact=exact)


def q8_header(routes):
    """Compile a closed list of qualified shapes. Missing cells use the pair path."""
    lines = ['#define CK_Q8_PLAN_V1 1',
             'static inline int ck_q8_wide_v1(int m, int n, int k, int workers) {']
    seen = set()
    for m, n, k, workers in sorted(routes):
        q8_work(m, n, k, workers, 4)
        if (m, n, k, workers) in seen or m < 4 or n < 4 or workers < 2:
            raise ValueError('duplicate or unsupported Q8 route')
        seen.add((m, n, k, workers))
        lines.append(f'    if (m == {m} && n == {n} && k == {k} && workers == {workers}) return 1;')
    return '\n'.join(lines + ['    return 0;', '}', ''])


def q8_cache_band(work, llc_bytes):
    """Provisional residency bands for contiguous Q8 weight streams."""
    if type(llc_bytes) is not int or llc_bytes <= 0:
        raise ValueError('positive shared cache capacity required')
    weight = work['weight_bytes']
    if 10 * weight <= 9 * llc_bytes:
        return 'resident'
    if 20 * weight <= 23 * llc_bytes:
        return 'boundary'
    return 'streaming'


def q8_cache_fit(rows, llc_bytes):
    groups = {}
    for work, t in rows:
        groups.setdefault(q8_cache_band(work, llc_bytes), []).append((work, t))
    return {band: q8_fit(group) for band, group in sorted(groups.items()) if len(group) >= 3}


def q8_column_forecast(shape, workers, llc_bytes, calibration):
    """Interpolate two neighboring widths at fixed row count, depth and cache band."""
    m, n, k = shape
    work = q8_work(m, n, k, workers, 4)
    if workers < 2 or m % (4 * workers) or n % 8:
        raise ValueError('incomplete Q8 panel')
    band = q8_cache_band(work, llc_bytes)
    lo, hi = sorted(calibration)
    if not lo < n < hi:
        raise ValueError('require disjoint bracketing widths')
    for width in (lo, hi):
        other = q8_work(m, width, k, workers, 4)
        if width % 8 or q8_cache_band(other, llc_bytes) != band:
            raise ValueError('incompatible calibration geometry')
        times = calibration[width]
        if set(times) != {'four', 'eight'} or any(
                type(t) not in (float, int) or not isfinite(t) or t <= 0 for t in times.values()):
            raise ValueError('invalid calibration latency')
    # Within this interval the quantization and dispatch costs are fixed.
    # Projection operations, streamed weight bytes and stores scale with N.
    return {name: ((hi-n)*calibration[lo][name] + (n-lo)*calibration[hi][name]) / (hi-lo)
            for name in ('four', 'eight')}


def q8_column_header(routes):
    routes = list(routes)
    for m, n, k, workers in routes:
        q8_work(m, n, k, workers, 4)
        if n % 8 or m % (4 * workers):
            raise ValueError('incomplete Q8 panel')
    return q8_header(routes).replace('CK_Q8_PLAN_V1', 'CK_Q8_COLUMNS_V1').replace(
        'ck_q8_wide_v1', 'ck_q8_octets_v1')


def mixed_ring_work(rows, pos, capacity, window, sliding, heads, kv_heads, dim):
    """Combine full and sliding FP32 layers without counting expired KV pairs."""
    if (not sliding or any(type(x) is not bool for x in sliding)
            or type(capacity) is not int or type(window) is not int
            or type(pos) is not int or type(rows) is not int or pos+rows > capacity):
        raise ValueError('invalid layer pattern or context')
    full = gqa_ring_plan(rows, heads, kv_heads, dim, pos, capacity)
    local = gqa_ring_plan(rows, heads, kv_heads, dim, pos, min(capacity, window))
    n = sum(sliding)
    def total(key):
        return n*local[key] + (len(sliding)-n)*full[key]
    # A full layer never wraps inside the session. Preserve just the
    # live part of each sliding ring when branching at the end of this call.
    saved = n * min(window, pos+rows) * 2 * kv_heads * dim * 4
    return dict(cache_bytes=total('cache_bytes'), snapshot_bytes=saved,
                restore_traffic_bytes=2*saved, query_key_pairs=total('query_key_pairs'),
                dot_and_value_ops=total('dot_and_value_ops'),
                overwrite_barriers=total('overwrite_barriers'))


def ring_chunk_forecast(history, upcoming):
    """Robust local trend after window rollover, fixed-size contiguous chunks only.

    Each observation is (position, work dictionary, seconds). The local anchor
    includes projection, sliding-window and synchronization cost. Project only
    the next block of the same schedule; never select dispatch from this fit.
    """
    if len(history) < 8 or not upcoming or len(upcoming) > len(history):
        raise ValueError('need at least eight past chunks and a bounded horizon')
    rows = history[1][0]-history[0][0]
    if type(rows) is not int or rows <= 0:
        raise ValueError('invalid chunk length')
    first = history[0][1]
    work = []
    for i, (pos, item) in enumerate([(p,w) for p,w,_ in history]+list(upcoming)):
        if (type(pos) is not int or pos != history[0][0]+i*rows or pos < 0
                or any(item[k] != first[k] for k in ('cache_bytes', 'overwrite_barriers'))
                or not item['overwrite_barriers']):
            raise ValueError('changed geometry or incomplete window rollover')
        work.append(item['query_key_pairs'])
    stride = work[1]-work[0]
    if stride <= 0 or any(v != work[0]+i*stride for i,v in enumerate(work)):
        raise ValueError('need steady mixed attention growth')
    seconds = [t for _,_,t in history]
    if any(type(t) not in (int,float) or not isfinite(t) or t <= 0 for t in seconds):
        raise ValueError('invalid latency')
    slope = max(0., median((t-seconds[j])/(work[i]-work[j])
                           for i,t in enumerate(seconds) for j in range(i)))
    # Anchor within the observed range. Clipping an extrapolated intercept
    # at zero inflates every estimate when recent bandwidth pressure rises.
    anchor = work[len(seconds)//2]
    base = median(t-slope*(w-anchor) for t,w in zip(seconds,work))
    if base <= 0:
        raise ValueError('invalid local fit')
    forecast = [base+slope*(w-anchor) for w in work[len(seconds):]]
    return dict(anchor_pairs=anchor, anchor_seconds=base, seconds_per_pair=slope, forecast_seconds=forecast,
                advisory=True)


def decode_residency(*, private_bytes, mapped_weights, reserve_bytes, budget_bytes):
    """Check room for raw decode weights after prefill in an isolated process.

    The measured private footprint already includes packed panels. Count the
    mapped file once, even when some of its pages are currently resident.
    Reserve covers future allocations, including decode-only representations.
    """
    if (any(type(v) is not int or v < 0 for v in
            (private_bytes, mapped_weights, reserve_bytes, budget_bytes))
            or not mapped_weights or not budget_bytes):
        raise ValueError('invalid decode memory budget')
    needed = private_bytes + mapped_weights + reserve_bytes
    return dict(private_bytes=private_bytes, mapped_weights=mapped_weights,
                reserve_bytes=reserve_bytes, budget_bytes=budget_bytes,
                required_bytes=needed, deficit_bytes=max(0, needed-budget_bytes),
                release_transient=needed > budget_bytes)


def q4_tail_schedule(tokens, projections, *, chunk=256, panel_budget):
    """X8 VNNI prefill with a distinct metadata panel for GEMV residuals.

    projections contains (N,K) once per distinct Q4 weight pointer. Budget
    covers Q4 panels only. Assumes threaded dispatch with a 16-row threshold.
    """
    if (type(tokens) is not int or tokens <= 0 or type(chunk) is not int
            or chunk < 32 or chunk % 4 or type(panel_budget) is not int or panel_budget < 0):
        raise ValueError('invalid prefill geometry or panel budget')
    sizes = []
    for n, k in projections:
        if n < 512 or k < 1024:
            raise ValueError('outside threaded x8 geometry')
        sizes.append(packed_q4_plan(1, n, k, 8)['payload_bytes']['q4_k_interleaved'])
    if not sizes:
        raise ValueError('no Q4 projections')
    full, tail = divmod(tokens, chunk)
    batches = [chunk]*full
    if tail:
        # Move a whole set of four-row groups. Keep the last batch on the
        # same matrix route and preserve the global residual positions.
        if full and tail < 16:
            batches[-1] -= 16
            tail += 16
        batches.append(tail)
    dual = batches[-1] >= 16 and tokens % 4 != 0
    body = sum(sizes)
    cached = body * (2 if dual else 1)
    bounded = body + (max(sizes) if dual else 0)
    transient = dual and cached > panel_budget
    return dict(batches=batches, residual_rows=tokens % 4, panel_budget=panel_budget,
                cached_peak=cached, transient_peak=bounded, transient_tail=transient,
                deficit=max(0, (bounded if transient else cached)-panel_budget))


def q4_replay_schedule(tokens, projections, *, panel_budget, reuse_tail=False):
    """Fixed 256-row numerical replay with borrowed VNNI x8 decode panels.

    Budget covers the supplied block projections only. A short final append
    cannot be rebalanced because changing the attention tile changes logits.
    """
    projections = list(projections)
    plan = q4_tail_schedule(tokens, projections, panel_budget=panel_budget)
    full, tail = divmod(tokens, 256)
    plan["batches"] = [256]*full + ([tail] if tail else [])
    if type(reuse_tail) is not bool:
        raise ValueError("expected a boolean x8 tail capability")
    plan["reuse_x8_tail"] = reuse_tail and tail >= 16 and tail % 4 != 0
    if full and 1 < tail < 16:
        # The small GEMM fallback requires metadata for every projection.
        # Unlike a residual attached to a VNNI body, it retains the layout.
        peak = 2 * sum(packed_q4_plan(1, n, k, 8)["payload_bytes"]["q4_k_interleaved"]
                       for n, k in projections)
        plan.update(cached_peak=peak, transient_peak=peak, transient_tail=False,
                    deficit=max(0, peak-panel_budget))
    elif (full and tail == 1) or plan["reuse_x8_tail"]:
        # A singleton append or a bias-free VNNI residual can use one panel.
        peak = plan["cached_peak"] // 2
        plan.update(cached_peak=peak, transient_peak=peak, transient_tail=False,
                    deficit=max(0, peak-panel_budget))
    plan["probe_x8_decode"] = tokens >= 16
    return plan


def arena_admission(arena_bytes, budget_bytes, reserve_bytes):
    """Lower bound from generated BUMP_TOTAL_SIZE plus caller-specified overhead."""
    if (any(type(x) is not int or x < 0 for x in (arena_bytes, budget_bytes, reserve_bytes))
            or not arena_bytes or not budget_bytes):
        raise ValueError('invalid arena budget')
    needed = arena_bytes + reserve_bytes
    return dict(arena_bytes=arena_bytes, reserve_bytes=reserve_bytes, budget_bytes=budget_bytes,
                deficit_bytes=max(0, needed-budget_bytes), fits=needed <= budget_bytes)


def serving_window(streams):
    """Use common client clocks for aggregate rates and native clocks per stream.

    Prompt delivery includes first-token latency. It is an observable proxy,
    never a pure kernel prefill rate. Count only deltas after the first for
    steady streaming. Reject disjoint streams, dropped deltas and cache hits.
    """
    if not streams:
        raise ValueError("empty serving window")
    users = []
    for s in streams:
        start, first, last, end = (s[k] for k in ("start", "first", "last", "end"))
        perf, usage = s["performance"], s["usage"]
        prompt, output = usage["input_tokens"], usage["output_tokens"]
        if (not all(isfinite(t) for t in (start, first, last, end)) or
                not start < first < last <= end or prompt <= 0 or output < 2 or
                s["events"] != output or usage["input_tokens_details"]["cached_tokens"] != 0 or
                not all(isfinite(perf[k]) and perf[k] > 0 for k in ("prefill_ms", "decode_ms"))):
            raise ValueError("need timed, uncached streams with one delta per output token")
        if len(streams) > 1 and perf["shared_decode_steps"] <= 0:
            raise ValueError("no shared execution")
        users.append(dict(prefill_tps=prompt * 1000 / perf["prefill_ms"],
                          decode_tps=output * 1000 / perf["decode_ms"],
                          ttft_ms=(first - start) * 1000))
    if max(s["first"] for s in streams) >= min(s["last"] for s in streams):
        raise ValueError("output streams did not overlap")
    start = min(s["start"] for s in streams)
    output = sum(s["usage"]["output_tokens"] for s in streams)
    return dict(users=users,
                prompt_delivery_tps=sum(s["usage"]["input_tokens"] for s in streams) /
                (max(s["first"] for s in streams) - start),
                streaming_tps=(output - len(streams)) /
                (max(s["last"] for s in streams) - min(s["first"] for s in streams)),
                end_to_end_tps=output / (max(s["end"] for s in streams) - start))


def routed_mapping_plan(*, layer_bytes, experts, top_k, steps, fixed_bytes,
                        byte_budget=None):
    """Bound simultaneous file mappings with one uniform per-layer LRU limit.

    Bank sizes include arena scratch and padding. This is virtual address space,
    excluding anonymous buffers, page tables, libraries and the OS page cache.
    """
    sizes = tuple(layer_bytes)
    if (not sizes or any(type(n) is not int or n < 1
                         for n in (*sizes, experts, top_k, steps))
            or top_k > experts or type(fixed_bytes) is not int or fixed_bytes < 0
            or (byte_budget is not None and
                (type(byte_budget) is not int or byte_budget < 0))):
        raise ValueError("invalid routed mapping geometry")
    stripe = sum(sizes)
    limit = min(experts, top_k * steps)
    if byte_budget is not None:
        limit = min(limit, (byte_budget - fixed_bytes) // stripe)
    if limit < top_k:
        raise ValueError("mapping budget cannot hold one complete top-k per layer")
    return dict(fixed_mapping_bytes=fixed_bytes, expert_limit_per_layer=limit,
                expert_mapping_bytes=limit * stripe,
                max_mapping_bytes=fixed_bytes + limit * stripe)


def verify_routed_mappings(plan, layer_bytes, routes, samples, *, experts, top_k):
    """Replay selected groups independently and reconcile their native counters.

    Each route step holds one ordered group per routed layer. Pin the entire
    group before dropping old entries. Break equal-age ties by expert ID.
    """
    sizes = tuple(layer_bytes)
    expected = routed_mapping_plan(
        layer_bytes=sizes, experts=experts, top_k=top_k, steps=len(samples),
        fixed_bytes=plan["fixed_mapping_bytes"], byte_budget=plan["max_mapping_bytes"])
    if any(plan[k] != v for k, v in expected.items()) or len(routes) != len(samples):
        raise ValueError("mapping plan mismatch")
    capacity = expected["expert_limit_per_layer"]
    banks = [{} for _ in sizes]
    peak = total_hits = total_evicted = 0
    for t, (groups, row) in enumerate(zip(routes, samples)):
        if len(groups) != len(sizes):
            raise ValueError("incomplete routed layers")
        hits = evicted = 0
        mapped = 0 if t else expected["fixed_mapping_bytes"]
        for ids, bank, size in zip(groups, banks, sizes):
            if (len(ids) != top_k or any(type(i) is not int or not 0 <= i < experts for i in ids)
                    or len(set(ids)) != top_k):
                raise ValueError("invalid expert group")
            hits += sum(i in bank for i in ids)
            mapped += size * sum(i not in bank for i in ids)
            bank.update(dict.fromkeys(ids, t))
            while len(bank) > capacity:
                del bank[min(bank, key=lambda i: (bank[i], i))]
                evicted += 1
        for key, value in (("expert_hits", hits), ("expert_evictions", evicted),
                           ("new_mapping_bytes", mapped)):
            if type(row.get(key)) is not int or row[key] != value:
                raise ValueError(f"step {t} inconsistent {key}")
        elapsed, duration = row["seconds"], row["expert_seconds"]
        if (any(type(x) not in (float, int) or not isfinite(x) for x in (elapsed, duration))
                or not 0 <= duration <= elapsed or elapsed <= 0):
            raise ValueError("invalid request timing")
        peak = max(peak, expected["fixed_mapping_bytes"] +
                   sum(size * len(bank) for size, bank in zip(sizes, banks)))
        total_hits += hits
        total_evicted += evicted
    return dict(peak_mapping_bytes=peak, expert_hits=total_hits,
                expert_evictions=total_evicted,
                expert_wall_fraction=sum(s["expert_seconds"] for s in samples) /
                sum(s["seconds"] for s in samples))
