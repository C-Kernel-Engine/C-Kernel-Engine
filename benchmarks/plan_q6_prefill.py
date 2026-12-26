"""Measure existing Q6 schedules on the deployment CPU. Never install a winner."""
import argparse
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import subprocess
import time
import tempfile

import bench_q6k_prefill_tile as bench
from sweep_q6k_prefill_dispatch import _shapes_from_lowered

ROOT = bench.ROOT
sys.path.insert(0, str(ROOT))
from version.v8.scripts.performance_planner_v8 import (
    PROFILE_SCHEMA, amdahl_speedup, cache_domains, hierarchical_roofline,
    profile_rates, q6_prefill, summarize, q6_geometry, verified_q6_route, q6_geometry_header,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def target():
    affinity = sorted(os.sched_getaffinity(0))
    info = Path("/proc/cpuinfo").read_text().split("\n\n")
    cpu_info = next((row for row in info if row and row.splitlines()[0].split(":")[-1].strip()
                     == str(affinity[0])), info[0])
    fields = dict(line.strip().split(":", 1) for line in cpu_info.splitlines() if ":" in line)
    caches = {}
    for cpu in affinity:
        for folder in sorted(Path(f"/sys/devices/system/cpu/cpu{cpu}/cache").glob("index*")):
            cache = {k: (folder / k).read_text().strip()
                     for k in ("type", "level", "size", "shared_cpu_list")}
            caches[tuple(cache.values())] = cache
    return dict(cpu={k.strip(): v.strip() for k, v in fields.items() if k.strip() in
                     ("model name", "stepping", "microcode", "flags", "Features")},
                affinity=affinity, caches=list(caches.values()),
                overrides={k: v for k, v in os.environ.items() if k.startswith(
                    ("CK_PREFILL_TILE_", "CK_Q6K_Q8K_", "CK_GEMM_", "CK_THREAD_",
                     "CK_ENABLE_Q6K_", "CK_DISABLE_Q6K_", "CK_FORCE_Q6K_", "CK_GEMV_"))})


def observe(args, plan, model, fn, shortlist=(), compiled=None):
    m, n, k = plan["shape"]
    rng = random.Random(args.seed + int(compiled is not None))
    a = bench._make_q8_rows(m, k // bench.QK_K, rng)
    b = bench._make_q6_rows(n, k // bench.QK_K, rng)
    inputs = [(ct.c_ubyte * len(buf)).from_buffer(buf) for buf in (a, b)]
    out = (ct.c_float * (m * n))()
    call = (*inputs, None, out, m, n, k)

    def route(current=model):
        trace = current.ck_q6_bench_last_route
        trace.restype = ct.POINTER(ct.c_int)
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
    tiles = {f"geometry_{tm}x{tn}": (tm, tn) for tm, tn in shortlist}
    if compiled:
        modes = ["default", "geometry_compiled"]
    modes.extend(tiles)
    results = {mode: [] for mode in modes}
    routes = {}
    for iteration in range(args.iters):
        rng.shuffle(modes)
        for mode in modes:
            if tiles:
                for key in ("CK_PREFILL_TILE_M", "CK_PREFILL_TILE_N"):
                    os.environ.pop(key, None)
            if mode in tiles:
                tm, tn = tiles[mode]
                os.environ.update(CK_PREFILL_TILE_M=str(tm), CK_PREFILL_TILE_N=str(tn))
                bench._configure_mode("m4")
            else:
                bench._configure_mode(mode)
            current, invoke = compiled if mode == "geometry_compiled" else (model, fn)
            invoke(*call)  # untimed warmup after changing policy
            ct.memset(out, 0xff, ct.sizeof(out))
            start = time.perf_counter_ns()
            invoke(*call)
            elapsed = time.perf_counter_ns() - start
            actual = route(current)
            if routes.setdefault(mode, actual) != actual:
                raise RuntimeError(f"{mode} dispatch changed within a measurement")
            if bytes(out) != reference:
                raise RuntimeError(f"{mode} differs from the row reference at sample {iteration}")
            results[mode].append(elapsed / 1e6)
    if tiles:
        for key in ("CK_PREFILL_TILE_M", "CK_PREFILL_TILE_N"):
            os.environ.pop(key, None)
        bench._configure_mode("default")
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


def read_rates(model, workers, sizes):
    """Time disjoint worker slices with the same CKE pool used for prefill."""
    scan = model.ck_bench_scan
    scan.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.POINTER(ct.c_uint64)]
    scan.restype = ct.c_int
    samples = {}
    for level, total in sizes.items():
        words = total // (workers * 64) * 8
        count = words * workers
        passes = max(1, (128 << 20) // (8 * count))
        buf = (ct.c_uint64 * count)()
        ct.memset(buf, 1, ct.sizeof(buf))
        sums = (ct.c_uint64 * workers)()
        expected = (words * passes * 0x0101010101010101) % (1 << 64)
        rates = []
        for _ in range(8):
            ct.memset(sums, 0, ct.sizeof(sums))
            start = time.perf_counter_ns()
            status = scan(buf, words, passes, workers, sums)
            elapsed = time.perf_counter_ns() - start
            if status or not all(value == expected for value in sums):
                raise RuntimeError(f"{level} calibration failed, verify the active thread pool")
            rates.append(ct.sizeof(buf) * passes / elapsed)
        samples[level] = rates[1:]
        del buf
    return samples


def calibrate(args, identity, capacity, model, fn):
    workers = args.threads
    sizes = {"l1": workers * capacity["l1"] // 2,
             "l2": workers * capacity["l2"] // 2,
             "l3": capacity["l3"] // 2,
             "dram": max(128 << 20, 3 * capacity["l3"])}
    if sizes["l2"] <= workers * capacity["l1"] or sizes["l3"] <= workers * capacity["l2"]:
        raise ValueError("cannot isolate cache levels with this CPU set, use fewer cores")
    if sizes["dram"] > 1024**3:
        raise ValueError("DRAM probe exceeds 1 GiB safety limit")
    samples = read_rates(model, workers, sizes)
    plan = q6_prefill(64, 1024, 1024)
    if plan["ideal_bytes"] > capacity["l3"] // 2:
        raise ValueError("Q6 calibration workload too large for this L3")
    replay = observe(args, plan, model, fn)
    m4 = replay["measurements"]["m4"]
    samples["compute"] = [plan["equivalent_ops"] / (t * 1e6) for t in m4["samples_ms"]]
    return dict(schema=PROFILE_SCHEMA, identity=identity, samples=samples,
                created_utc=datetime.now(timezone.utc).isoformat(),
                requested_probe_bytes=sizes, compute_shape=plan["shape"], compute_route=m4["route"])


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        out.write(json.dumps(data, allow_nan=False, indent=2) + "\n")
    Path(out.name).replace(path)


def replay_compiled(args, report, engine, model, fn):
    """Replay the proposed schedule on a second seed without forcing the route."""
    proposed = []
    for case in report["cases"]:
        selected = case["geometry"]["decision"]["selected"]
        if selected != "default":
            route = case["measurements"][selected]["route"]
            proposed.append((*case["plan"]["shape"], route["dispatch_budget"], *route["tile"]))
    report["verified_header"] = None
    while proposed:
        approved = compiled_trial(args, report, engine, model, fn, proposed)
        if approved == proposed:
            report["verified_header"] = q6_geometry_header(approved)
            break
        proposed = approved


def compiled_trial(args, report, engine, model, fn, proposed):
    shapes = {r[:3] for r in proposed}
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as directory:
        header = Path(directory) / "schedule.h"
        header.write_text(q6_geometry_header(proposed))
        shim = Path(directory) / "planned.so"
        subprocess.run([bench._compiler(), "-O3", "-march=native", "-fPIC", "-shared",
                        "-DCK_Q6_BENCH_TRACE", "-include", str(header), "-Iinclude", "-Iversion/v8/src",
                        "version/v8/src/ck_parallel_prefill_v8.c", "benchmarks/q6_bandwidth_probe.c",
                        "-Lbuild", "-lckernel_engine", "-lpthread", "-lm", "-o", str(shim)],
                       cwd=ROOT, check=True)
        compiled = bench._bind_dispatch(engine, shim, args.threads)
        approved = []
        for case in report["cases"]:
            replay = observe(args, case["plan"], model, fn, compiled=compiled)
            measured = replay["measurements"]
            selected = case["geometry"]["decision"]["selected"]
            if tuple(case["plan"]["shape"]) not in shapes:
                selected = "default"
            expected = case["measurements"][selected]["route"]
            actual = measured["geometry_compiled"]
            if actual["route"] != expected:
                raise RuntimeError("compiled schedule did not reproduce the selected route")
            decision = verified_q6_route(measured)
            if decision["selected"] != "default":
                approved.append((*case["plan"]["shape"], expected["dispatch_budget"], *expected["tile"]))
            case["geometry"].setdefault("replays", []).append(dict(
                seed=args.seed + 1, decision=decision, header_sha256=digest(header),
                row_reference_sha256=replay["row_reference_sha256"], measurements=measured))
            print("Compiled", case["plan"]["shape"], decision["reason"], actual["vs_default"])
        return approved


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, nargs="+", default=[4, 63, 64])
    ap.add_argument("--n", type=int)
    ap.add_argument("--k", type=int)
    ap.add_argument("--from-lowered", type=Path, help="extract up to eight static Q6 N/K pairs")
    ap.add_argument("--layout", type=Path, help="bind a prefill layout to --from-lowered for X-Ray")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--bandwidth-gbs", type=float, help="independent sustained decimal GB/s")
    ap.add_argument("--compute-gops", type=float, help="calibrated dense-equivalent Q6 GOP/s")
    ap.add_argument("--share", type=float, help="fraction of baseline wall time for this operation")
    profile = ap.add_mutually_exclusive_group()
    profile.add_argument("--calibrate", type=Path, help="create a local profile and exit")
    profile.add_argument("--profile", type=Path, help="require a matching calibration profile")
    ap.add_argument("--usable-cache", type=float, default=0.8)
    ap.add_argument("--out", type=Path, default=ROOT / "build/q6_performance_plan.json")
    ap.add_argument("--geometry", action="store_true",
                    help="rank compact M4 tiles, measure three and verify held-out speedups")
    ap.add_argument("--header", type=Path, help="create a new local schedule header after compiled verification")
    args = ap.parse_args()
    if args.header and (not args.geometry or args.header.exists() or args.header.resolve() == args.out.resolve()):
        ap.error("--header requires --geometry and a new, separate output path")
    if args.geometry and len(set(args.m)) != len(args.m):
        ap.error("geometry requires unique row counts")
    host = target()
    if args.geometry and (not args.profile or args.iters < 10 or host["overrides"]):
        ap.error("geometry needs --profile, at least ten trials and no dispatch overrides")
    if not 1 <= args.threads <= len(host["affinity"]) or args.iters < 1:
        ap.error("use available CPUs and at least one iteration")
    if args.layout and not args.from_lowered:
        ap.error("--layout requires --from-lowered")
    for source in (args.layout, args.from_lowered):
        if source and source.resolve() == args.out.resolve():
            ap.error("report cannot overwrite compiler artifacts")
    if args.calibrate or args.profile:
        if args.calibrate and (args.from_lowered or args.n is not None or args.k is not None):
            ap.error("calibration uses a fixed compute shape")
        if args.bandwidth_gbs is not None or args.compute_gops is not None:
            ap.error("profiles and manual rates cannot be combined")
        if args.threads != len(host["affinity"]):
            ap.error("pin one logical CPU per worker using taskset")
        if args.calibrate and args.iters < 3:
            ap.error("calibration requires at least three compute samples")
        if args.profile and args.out.resolve() == args.profile.resolve():
            ap.error("report cannot overwrite calibration")
        if not 0 < args.usable_cache <= 1:
            ap.error("expected 0 < usable-cache <= 1")
        capacity = cache_domains(host["caches"], args.threads)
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
                  layout_sha256=digest(args.layout) if args.layout else None,
                  lowered_sha256=digest(args.from_lowered) if args.from_lowered else None,
                  calibration=dict(bandwidth_gbs=args.bandwidth_gbs, compute_gops=args.compute_gops),
                  threads=args.threads, seed=args.seed, critical_path_share=args.share,
                  measured_dram_bytes=None, cases=[])
    if args.calibrate or args.profile:
        identity = {key: report[key] for key in ("target", "threads", "sha256", "provider", "map_contract")}
        if args.calibrate:
            profile = calibrate(args, identity, capacity, model, fn)
            rates = profile_rates(profile, identity)
            save(args.calibrate, profile)
            print("Saved", args.calibrate, "read GB/s and compute GOP/s", rates)
            return
        profile = json.loads(args.profile.read_text())
        rates = profile_rates(profile, identity)
        spread = {key: (max(values) - min(values)) / rates[key]
                  for key, values in profile["samples"].items() if key in rates}
        noisy = sorted(key for key, value in spread.items() if value > 0.2)
        if noisy:
            print("Warning: calibration range exceeds 20% of median for", ", ".join(noisy))
        report["calibration"] = dict(profile_sha256=digest(args.profile), rates=rates,
                                     range_over_median=spread, noisy_probes=noisy,
                                     capacities=capacity, created_utc=profile["created_utc"])
    for plan in plans:
        if args.profile:
            plan = q6_prefill(*plan["shape"], bandwidth_gbs=rates["dram"], compute_gops=rates["compute"])
        ranked = q6_geometry(plan, args.threads, capacity, rates, usable=args.usable_cache) if args.geometry else []
        case = observe(args, plan, model, fn, [r["tile"] for r in ranked[:3]])
        if args.geometry:
            case["geometry"] = dict(ranked=ranked, decision=verified_q6_route(case["measurements"]))
            print("Geometry", case["geometry"]["decision"])
        if args.profile:
            for row in case["measurements"].values():
                hierarchy = hierarchical_roofline(plan, row["route"], capacity, rates,
                                                  usable=args.usable_cache)
                row["hierarchy"] = hierarchy
                row["observed_over_warm"] = row["median_ms"] / hierarchy["warm_estimate_ms"]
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
        if args.profile:
            default = case["measurements"]["default"]
            h = default["hierarchy"]
            print(f"  Default warm scenario {h['warm_estimate_ms']:.3f} ms, "
                  f"limit {','.join(h['warm_limits'])}, measured / warm {default['observed_over_warm']:.2f}x")
        for name, row in case["measurements"].items():
            print(f"  {name:8} {row['median_ms']:8.3f} ms {row['equivalent_gops']:8.2f} eq.GOP/s "
                  f"{row['vs_default']:.2f}x default", row["route"])
    if args.geometry:
        replay_compiled(args, report, engine, model, fn)
    save(args.out, report)
    if args.header:
        if report["verified_header"] is None:
            print("No stable improvement. No header created.")
        else:
            with args.header.open("x") as out:
                out.write(report["verified_header"])
            print("Verified local header", args.header)
    print("Advisory only. No policy updates. Report", args.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Q6 planner: {exc}")
