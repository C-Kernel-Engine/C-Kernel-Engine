"""Measure existing Q6 schedules on the deployment CPU. Never install a winner."""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import bench_q6k_prefill_tile as bench
from sweep_q6k_prefill_dispatch import _shapes_from_lowered

ROOT = bench.ROOT
sys.path.insert(0, str(ROOT))
from version.v8.scripts.performance_planner_v8 import amdahl_speedup, q6_prefill, summarize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def target():
    cpu_info = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    fields = dict(line.strip().split(":", 1) for line in cpu_info.splitlines() if ":" in line)
    affinity = sorted(os.sched_getaffinity(0))
    caches = {}
    for cpu in affinity:
        for folder in Path(f"/sys/devices/system/cpu/cpu{cpu}/cache").glob("index*"):
            cache = {k: (folder / k).read_text().strip()
                     for k in ("type", "level", "size", "shared_cpu_list")}
            caches[tuple(cache.values())] = cache
    return dict(cpu={k.strip(): v.strip() for k, v in fields.items() if k.strip() in
                     ("model name", "stepping", "microcode", "flags", "Features")},
                affinity=affinity, caches=list(caches.values()),
                overrides={k: v for k, v in os.environ.items() if k.startswith(
                    ("CK_PREFILL_TILE_", "CK_Q6K_Q8K_", "CK_GEMM_", "CK_THREAD_",
                     "CK_ENABLE_Q6K_", "CK_DISABLE_Q6K_", "CK_FORCE_Q6K_", "CK_GEMV_"))})


def observe(args, plan, model, fn):
    m, n, k = plan["shape"]
    rng = random.Random(args.seed)
    a = bench._make_q8_rows(m, k // bench.QK_K, rng)
    b = bench._make_q6_rows(n, k // bench.QK_K, rng)
    inputs = [(ct.c_ubyte * len(buf)).from_buffer(buf) for buf in (a, b)]
    out = (ct.c_float * (m * n))()
    call = (*inputs, None, out, m, n, k)
    trace = model.ck_q6_bench_last_route
    trace.restype = ct.POINTER(ct.c_int)

    def route():
        workers, tm, tn, m4, parity = trace()[:5]
        return dict(dispatch_budget=workers, partition="tiles" if tm else "rows_or_serial",
                    tile=[tm, tn] if tm else None, compact_m4=bool(m4), tiled_parity=bool(parity))

    bench._configure_mode("row")
    ct.memset(out, 0xff, ct.sizeof(out))
    fn(*call)
    reference_route = route()
    if reference_route["tile"] is not None:
        raise RuntimeError("forced row reference took a tiled path")
    reference = bytes(out)
    # Poison the destination before every measured call. A skipped store must
    # not inherit correct bytes from the warmup or from another schedule.
    if not all(map(math.isfinite, out)):
        raise RuntimeError("non-finite row reference")
    modes = ["default", "row", "2d", "m4"]
    results = {mode: [] for mode in modes}
    routes = {}
    for iteration in range(args.iters):
        rng.shuffle(modes)
        for mode in modes:
            bench._configure_mode(mode)
            fn(*call)  # untimed warmup after changing policy
            ct.memset(out, 0xff, ct.sizeof(out))
            start = time.perf_counter_ns()
            fn(*call)
            elapsed = time.perf_counter_ns() - start
            actual = route()
            if routes.setdefault(mode, actual) != actual:
                raise RuntimeError(f"{mode} dispatch changed within a measurement")
            if bytes(out) != reference:
                raise RuntimeError(f"{mode} differs from the row reference at sample {iteration}")
            results[mode].append(elapsed / 1e6)
    rows = {mode: dict(route=routes[mode], **summarize(plan, samples))
            for mode, samples in results.items()}
    for name, row in rows.items():
        row["same_route_as_default"] = row["route"] == rows["default"]["route"]
        ratio = rows["default"]["median_ms"] / row["median_ms"]
        row["vs_default"] = ratio
        if args.share is not None:
            row["conditional_application_speedup"] = amdahl_speedup(args.share, ratio)
    return dict(plan=plan, measurements=rows, reference_route=reference_route, row_reference_sha256=hashlib.sha256(reference).hexdigest(),
                row_byte_exact=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, nargs="+", default=[4, 63, 64])
    ap.add_argument("--n", type=int)
    ap.add_argument("--k", type=int)
    ap.add_argument("--from-lowered", type=Path, help="extract up to eight static Q6 N/K pairs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--bandwidth-gbs", type=float, help="independent sustained decimal GB/s")
    ap.add_argument("--compute-gops", type=float, help="calibrated dense-equivalent Q6 GOP/s")
    ap.add_argument("--share", type=float, help="fraction of baseline wall time for this operation")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    host = target()
    if not 1 <= args.threads <= len(host["affinity"]) or args.iters < 1:
        ap.error("use available CPUs and at least one iteration")
    if args.share is not None:
        amdahl_speedup(args.share, 1)
    if args.from_lowered:
        if args.n is not None or args.k is not None:
            ap.error("choose lowered calls or explicit N/K dimensions")
        found = _shapes_from_lowered(args.from_lowered, max_n=32768, max_shapes=8)
        shapes = list(dict.fromkeys(found.values()))
        if not shapes:
            ap.error("no eligible static Q6 prefill calls")
    else:
        shapes = [(args.n if args.n is not None else 2560, args.k if args.k is not None else 10240)]
    plans = []
    for n, k in shapes:
        for m in args.m:
            plan = q6_prefill(m, n, k, bandwidth_gbs=args.bandwidth_gbs, compute_gops=args.compute_gops)
            if max(m * n, m * k, n * k) > 2**31 - 1:
                ap.error("benchmark matrix exceeds the signed index range")
            plans.append(plan)
    os.environ["CK_NUM_THREADS"] = str(args.threads)
    engine = ROOT / "build/libckernel_engine.so"
    shim = ROOT / "build/q6_plan_dispatch.so"
    kernel_map = ROOT / "version/v8/kernel_maps/gemm_nt_q6_k_q8_k.json"
    model, fn = bench._bind_dispatch(engine, shim, args.threads)
    report = dict(schema="cke.q6.plan.v1", advisory_only=True, target=host,
                  timing="warm randomized rounds, one untimed warmup before each sample",
                  provider=bench._q6_provider_name(engine),
                  map_contract=json.loads(kernel_map.read_text())["numerical_contract"],
                  sha256={p.name: digest(p) for p in (engine, shim, kernel_map)},
                  lowered_sha256=digest(args.from_lowered) if args.from_lowered else None,
                  calibration=dict(bandwidth_gbs=args.bandwidth_gbs, compute_gops=args.compute_gops),
                  threads=args.threads, seed=args.seed, critical_path_share=args.share,
                  measured_dram_bytes=None, cases=[])
    for plan in plans:
        case = observe(args, plan, model, fn)
        case["l3_capacity_comparison"] = [
            dict(shared_cpu_list=c["shared_cpu_list"], fits_if_exclusive=plan["ideal_bytes"] <=
                 int(c["size"][:-1]) * 1024)
            for c in host["caches"] if c["level"] == "3" and c["size"].endswith("K")
        ]
        report["cases"].append(case)
        print("M N K", *plan["shape"], "ideal ops/B", round(plan["ideal_ops_per_byte"], 2),
              "one-pass limit", plan["predicted_limit"], "row byte parity PASS")
        if plan["estimate_ms"] is not None:
            print(f"  One-pass estimate {plan['estimate_ms']:.3f} ms, "
                  f"default / estimate {case['measurements']['default']['observed_over_estimate']:.2f}x")
        else:
            print("  Supply both calibrated rates to estimate latency.")
        for name, row in case["measurements"].items():
            print(f"  {name:8} {row['median_ms']:8.3f} ms {row['equivalent_gops']:8.2f} eq.GOP/s "
                  f"{row['vs_default']:.2f}x default", row["route"])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("Advisory only. No policy updates. Report", args.out)


if __name__ == "__main__":
    main()
