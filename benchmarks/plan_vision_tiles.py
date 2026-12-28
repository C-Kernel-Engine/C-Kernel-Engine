"""Measure paired native projections before emitting an opt-in geometry header."""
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
from performance_planner_v8 import cpu_occupancy, verified_tile_route, vision_geometry_header

P, I = ct.c_void_p, ct.c_int


def probe(directory, engine, routes):
    header = directory / "probe.h"
    flags = (vision_geometry_header(routes).replace(
        "_TILE_4X4(", "_SHAPE(") + """
extern int tile_enabled, tile_calls;
#define CK_VISION_TILE_PROBE() __atomic_add_fetch(&tile_calls, 1, __ATOMIC_RELAXED)
#define CK_Q8_TILE_4X4(m,n,k,t) (tile_enabled && CK_Q8_SHAPE(m,n,k,t))
#define CK_F16_TILE_4X4(m,n,k,t) (tile_enabled && CK_F16_SHAPE(m,n,k,t))
""")
    for kind in ("Q8", "F16"):
        if f"#define CK_{kind}_SHAPE" not in flags:
            flags = f"#define CK_{kind}_SHAPE(m,n,k,t) 0\n" + flags
    header.write_text(flags)
    counters = directory / "counts.c"
    counters.write_text("int tile_enabled, tile_calls;\n")
    library = directory / "probe.so"
    subprocess.run(["cc", "-O3", "-fPIC", "-shared", "-mavx512f", "-mavx512vl",
                    "-mavx512bw", "-mavx512dq", "-mavx512vnni", "-mf16c", "-mfma",
                    "-include", str(header), "-Iinclude", "-Iversion/v8/src",
                    "src/kernels/gemm_kernels_f16.c", "src/kernels/gemm_kernels_q8_0.c",
                    "src/kernels/gemm_kernels_q8_0_q8_0_contract.c",
                    "version/v8/src/ck_parallel_prefill_v8.c", str(counters),
                    "-Wl,-Bsymbolic-functions", f"-Wl,-rpath,{engine.parent}", str(engine),
                    "-lm", "-lpthread", "-o", str(library)], check=True, cwd=ROOT)
    lib = ct.CDLL(str(library))
    lib.ck_threadpool_global.restype = P
    lib.ck_threadpool_n_threads.argtypes = [P]
    lib.ck_threadpool_profile_reset.argtypes = [P]
    lib.ck_threadpool_profile_snapshot.argtypes = [P, P]
    return lib


def compare(lib, pool, route, pairs, identity):
    kind, m, n, k, workers = route
    fn = (lib.gemm_nt_f16_fp32_input if kind == "f16"
          else lib.gemm_nt_q8_0_q8_0_contract_parallel_dispatch)
    fn.argtypes, fn.restype = [P]*4 + [I]*3, None
    enabled = I.in_dll(lib, "tile_enabled")
    calls = I.in_dll(lib, "tile_calls")
    samples = [[], []]
    for rep in range(pairs):
        rng = np.random.default_rng(287 + rep)
        a = rng.standard_normal((m, k), dtype=np.float32)
        bias = rng.standard_normal(n, dtype=np.float32)
        if kind == "q8":
            w = rng.integers(0, 256, (n, k//32, 34), dtype=np.uint8)
            w[:, :, :2] = rng.uniform(.001, .01, (n, k//32, 1)).astype("<f2").view(np.uint8)
        else:
            w = rng.standard_normal((n, k), dtype=np.float32).astype("<f2")
        outputs = np.full((2, m, n), np.nan, np.float32)
        for index in ((0, 1) if rep % 4 < 2 else (1, 0)):
            enabled.value, calls.value = index, 0
            counters = (ct.c_uint64 * 4)()
            lib.ck_threadpool_profile_reset(pool)
            start, cpu = time.perf_counter_ns(), time.process_time_ns()
            fn(a.ctypes.data, w.ctypes.data, bias.ctypes.data, outputs[index].ctypes.data, m, n, k)
            cpu = time.process_time_ns() - cpu
            wall = time.perf_counter_ns() - start
            lib.ck_threadpool_profile_snapshot(pool, counters)
            if bool(calls.value) != bool(index):
                raise ValueError(f"unexpected dispatch for {route}")
            samples[index].append(cpu_occupancy(wall, cpu, workers, counters[1], counters[3]))
        if not np.isfinite(outputs).all() or outputs[0].tobytes() != outputs[1].tobytes():
            ledger.mismatch("vision-tiles", identity, route, 1, pairs, rep)
            raise ValueError(f"output mismatch for {route} pair {rep}")
    decision = verified_tile_route(*([s["wall_ms"] for s in trial] for trial in samples), exact=True)
    return dict(route=route, baseline=samples[0], tile=samples[1], decision=decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=4, action="append", required=True, metavar=("TYPE","M","N","K"))
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--out", type=Path, default=ROOT / "build/vision-tiles.json")
    parser.add_argument("--header", type=Path)
    parser.add_argument("--history-only", action="store_true",
                        help="show previous trials and changed conditions without running kernels")
    args = parser.parse_args()
    affinity = sorted(os.sched_getaffinity(0))
    if args.workers > len(affinity) or args.iters < 10 or args.iters % 2:
        parser.error("pin enough CPUs and request at least ten even pairs")
    required = {"avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vnni", "f16c", "fma"}
    if not required.issubset(Path("/proc/cpuinfo").read_text().split()):
        parser.error("requires AVX512 VNNI on Linux")
    routes = [(kind, int(m), int(n), int(k), args.workers) for kind, m, n, k in args.shape]
    os.environ["CK_NUM_THREADS"] = str(args.workers)
    engine = ROOT / "build/libckernel_engine.so"
    identity = ledger.preflight("vision-tiles", routes, args, engine)
    if identity is None:
        return
    with tempfile.TemporaryDirectory() as d:
        lib = probe(Path(d), engine, routes)
        pool = P(lib.ck_threadpool_global())
        if not pool or lib.ck_threadpool_n_threads(pool) != args.workers:
            parser.error("unexpected worker count")
        runs = [compare(lib, pool, route, args.iters, identity) for route in routes]
    report = dict(affinity=affinity, engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(), runs=runs)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    ledger.archive("vision-tiles", identity, runs)
    selected = [r["route"] for r in runs if r["decision"]["selected"] == "4x4"]
    if args.header:
        args.header.write_text(vision_geometry_header(selected))
    for run in runs:
        print(run["route"], run["decision"])


if __name__ == "__main__":
    main()
