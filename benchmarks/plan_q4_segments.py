"""Compare complete Q4_K projection sequences, including cold packing and teardown."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
import performance_ledger_v8 as ledger
from performance_planner_v8 import cpu_occupancy, q4_segment_header, verified_q4_route

P, I = ct.c_void_p, ct.c_int


def probe(directory, routes, engine):
    header = directory / "trial.h"
    header.write_text(q4_segment_header(routes) +
                      "#define CK_Q4_SEGMENT_PROBE 1\nunsigned ck_q4_segment_calls;\n")
    library = directory / "probe.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O3", "-include", str(header),
                    "-Iinclude", "-Iversion/v8/src", "version/v8/src/ck_parallel_prefill_v8.c",
                    "-Wl,-Bsymbolic-functions", f"-Wl,-rpath,{engine.parent}", str(engine), "-lm", "-lpthread", "-o", str(library)],
                   cwd=ROOT, check=True)
    lib = ct.CDLL(str(library))
    if not (lib.ck_q4k_packed_vnni_x8_available() and lib.ck_q4k_packed_vnni_x16_available()):
        raise ValueError("both VNNI providers required")
    lib.ck_threadpool_n_threads.argtypes = [P]
    lib.quantize_batch_q8_k.argtypes = [P, P, I, I]
    lib.ck_threadpool_global.restype = P
    lib.ck_threadpool_profile_reset.argtypes = [P]
    lib.ck_threadpool_profile_snapshot.argtypes = [P, P]
    lib.ck_q4k_prepare_vnni_x8_weight.argtypes = [P, I, I]
    fn = lib.gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch
    fn.argtypes, fn.restype = [P] * 4 + [I] * 3, None
    return lib


def compare(lib, pool, route, pairs, identity, uses=1):
    rows, n, k, workers = route
    execution_rows = rows * uses
    calls = ct.c_uint.in_dll(lib, "ck_q4_segment_calls")
    samples = {"default": [], "x16": []}
    fn = lib.gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch
    for rep in range(pairs):
        rng = np.random.default_rng(135 + rep)
        w = rng.integers(0, 256, (n, k // 256, 144), dtype=np.uint8)
        w[:, :, :4] = rng.uniform(.001, .01, (n, k // 256, 2)).astype("<f2").view(np.uint8)
        bias = rng.standard_normal(n, dtype=np.float32)
        x = rng.standard_normal((sum(execution_rows), k), dtype=np.float32)
        a = np.empty((sum(execution_rows), k // 256, 292), np.uint8)
        lib.quantize_batch_q8_k(P(x.ctypes.data), P(a.ctypes.data), len(a), k)
        out = {name: np.full((len(a), n), np.nan, np.float32) for name in samples}
        for name in (list(samples) if rep % 4 < 2 else list(reversed(samples))):
            os.environ["CK_DISABLE_Q4K_AVX512_X16_PREFILL"] = "1" if name == "default" else "0"
            counters = (ct.c_uint64 * 4)()
            calls.value = 0
            lib.ck_threadpool_profile_reset(pool)
            start = time.perf_counter_ns()
            cpu = time.process_time_ns()
            try:
                prepared = lib.ck_q4k_prepare_vnni_x8_weight(w.ctypes.data, n, k)
                offset = 0
                for m in execution_rows:
                    fn(a[offset].ctypes.data, w.ctypes.data, bias.ctypes.data,
                       out[name][offset].ctypes.data, m, n, k)
                    offset += m
            finally:
                lib.ck_parallel_prefill_release_transient_caches()
            cpu = time.process_time_ns() - cpu
            wall = time.perf_counter_ns() - start
            lib.ck_threadpool_profile_snapshot(pool, counters)
            if calls.value != (len(execution_rows) if name == "x16" else 0):
                raise ValueError(f"segment dispatch was not exercised for {route}")
            if prepared != int(name == "default"):
                raise ValueError("unexpected preparation route")
            samples[name].append(cpu_occupancy(wall, cpu, workers, counters[1], counters[3]))
        if not np.isfinite(out["default"]).all() or out["default"].tobytes() != out["x16"].tobytes():
            ledger.mismatch("q4-segments", identity, route, uses, pairs, rep)
            raise ValueError(f"segment mismatch for {route} pair {rep}")
    decision = verified_q4_route(*([s["wall_ms"] for s in times] for times in samples.values()), exact=True)
    return dict(route=route, uses=uses, samples=samples, decision=decision)


def selected_routes(runs, routes, independent):
    # Deferring eager packing affects every request sharing this weight.
    # A win on a long prompt cannot compensate for a loss on a short one.
    wins = {(tuple(rows), n, k, t) for run in runs
            if run["decision"]["selected"] == "x16_4m"
            for rows, n, k, t in [run["route"]]}
    selected = []
    for rows, n, k, t in routes:
        cases = [[m] for m in set(rows)] if independent else [rows]
        if all((tuple(case), n, k, t) in wins for case in cases):
            selected.append((rows, n, k, t))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--shape", type=int, nargs=2, action="append", required=True, metavar=("N", "K"))
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--independent-rows", action="store_true",
                        help="measure separate cold prompts and require every requested size to win")
    parser.add_argument("--uses", type=int, default=1,
                        help="complete segment sequences per preparation and release")
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--out", type=Path, default=ROOT / "build/q4-segments.json")
    parser.add_argument("--header", type=Path)
    parser.add_argument("--history-only", action="store_true",
                        help="show previous trials and changed conditions without running kernels")
    args = parser.parse_args()
    if args.uses < 1 or sum(args.rows)*args.uses > 2147483647:
        parser.error("invalid projection reuse count")
    affinity = sorted(os.sched_getaffinity(0))
    if args.workers > len(affinity) or args.iters < 10 or args.iters % 2:
        parser.error("pin enough CPUs and request at least ten even pairs")
    routes = [(args.rows, n, k, args.workers) for n, k in args.shape]
    os.environ["CK_NUM_THREADS"] = str(args.workers)
    engine = ROOT / "build/libckernel_engine.so"
    trials = routes
    if args.independent_rows:
        trials = [([m], n, k, t) for rows, n, k, t in routes for m in sorted(set(rows))]
    identity = ledger.preflight("q4-segments", trials, args, engine)
    if identity is None:
        return
    with tempfile.TemporaryDirectory() as d:
        lib = probe(Path(d), routes, engine)
        pool = P(lib.ck_threadpool_global())
        if not pool or lib.ck_threadpool_n_threads(pool) != args.workers:
            parser.error("unexpected worker count")
        runs = [compare(lib, pool, route, args.iters, identity, args.uses) for route in trials]
    selected = selected_routes(runs, routes, args.independent_rows)
    report = dict(affinity=affinity, independent_rows=args.independent_rows, selected=selected,
                   engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(), runs=runs)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    ledger.archive("q4-segments", identity, runs)
    if args.header:
        args.header.write_text(q4_segment_header(selected))
    for run in runs:
        print(run["route"], run["decision"])


if __name__ == "__main__":
    main()
