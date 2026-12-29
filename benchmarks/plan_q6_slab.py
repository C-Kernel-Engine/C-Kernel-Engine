"""Verify four-row weight reuse under the Q6_K integer-slab reduction."""
import argparse
import ctypes as ct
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
from performance_planner_v8 import cpu_occupancy, verified_tile_route

P, I = ct.c_void_p, ct.c_int


def header(routes):
    keys = []
    for m, n, k, workers in sorted(routes):
        if (any(type(v) is not int or v < 1 for v in (m, n, k, workers))
                or m < 8 or workers < 2 or k % 256 or max(m*n, m*k, n*k) > 2147483647):
            raise ValueError("invalid Q6 slab geometry")
        keys.append(f"((m)=={m} && (n)=={n} && (k)=={k} && (t)=={workers})")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate Q6 slab geometry")
    return "#define CK_Q6_SLAB_M4(m,n,k,t) (" + " || ".join(keys) + ")\n" if keys else ""


def probe(directory, engine, routes):
    config = directory / "trial.h"
    config.write_text(header(routes).replace("CK_Q6_SLAB_M4", "CK_Q6_SHAPE") + """
extern int enabled, calls;
#define CK_Q6_SLAB_M4(m,n,k,t) (enabled && CK_Q6_SHAPE(m,n,k,t))
#define CK_Q6_SLAB_PROBE() __atomic_add_fetch(&calls, 1, __ATOMIC_RELAXED)
""")
    counters = directory / "counts.c"
    counters.write_text("int enabled, calls;\n")
    library = directory / "probe.so"
    subprocess.run(["cc", "-O3", "-march=native", "-fPIC", "-shared",
                    "-include", str(config), "-Iinclude", "-Iversion/v8/src",
                    "src/kernels/gemm_kernels_q6k_q8k.c", "version/v8/src/ck_parallel_prefill_v8.c",
                    str(counters), "-Wl,-Bsymbolic-functions", f"-Wl,-rpath,{engine.parent}",
                    str(engine), "-lm", "-lpthread", "-o", str(library)], cwd=ROOT, check=True)
    lib = ct.CDLL(str(library))
    lib.ck_threadpool_global.restype = P
    lib.ck_threadpool_n_threads.argtypes = [P]
    lib.ck_threadpool_profile_reset.argtypes = [P]
    lib.ck_threadpool_profile_snapshot.argtypes = [P, P]
    lib.gemm_nt_q6_k_q8_k_slab_dispatch.argtypes = [P]*4 + [I]*3
    lib.gemm_nt_q6_k_q8_k_slab_dispatch.restype = None
    return lib


def compare(lib, pool, route, pairs, identity):
    m, n, k, workers = route
    enabled, calls = (I.in_dll(lib, name) for name in ("enabled", "calls"))
    samples = [[], []]
    for rep in range(pairs):
        rng = np.random.default_rng(198 + rep)
        w = rng.integers(0, 256, (n, k//256, 210), dtype=np.uint8)
        w[:, :, 208:] = rng.uniform(.001, .01, (n, k//256, 1)).astype("<f2").view(np.uint8)
        a = rng.integers(0, 256, (m, k//256, 292), dtype=np.uint8)
        a[:, :, :4] = rng.uniform(-.01, .01, (m, k//256, 1)).astype("<f4").view(np.uint8)
        sums = a[:, :, 4:260].view("i1").reshape(m, k//256, 16, 16).sum(-1, dtype="<i2")
        a[:, :, 260:] = sums.view("u1")
        bias = rng.standard_normal(n, dtype=np.float32)
        out = np.full((2, m, n), np.nan, np.float32)
        for index in ((0, 1) if rep % 4 < 2 else (1, 0)):
            enabled.value, calls.value = index, 0
            counters = (ct.c_uint64 * 4)()
            lib.ck_threadpool_profile_reset(pool)
            start, cpu = time.perf_counter_ns(), time.process_time_ns()
            lib.gemm_nt_q6_k_q8_k_slab_dispatch(a.ctypes.data, w.ctypes.data,
                bias.ctypes.data if (rep // 2) % 2 else None, out[index].ctypes.data, m, n, k)
            cpu = time.process_time_ns() - cpu
            wall = time.perf_counter_ns() - start
            lib.ck_threadpool_profile_snapshot(pool, counters)
            if bool(calls.value) != bool(index):
                raise ValueError(f"unexpected slab dispatch for {route}")
            samples[index].append(cpu_occupancy(wall, cpu, workers, counters[1], counters[3]))
        if not np.isfinite(out).all() or out[0].tobytes() != out[1].tobytes():
            ledger.mismatch("q6-slab", identity, route, 1, pairs, rep)
            raise ValueError(f"slab mismatch for {route} pair {rep}")
    decision = verified_tile_route(*([s["wall_ms"] for s in trial] for trial in samples),
                                   exact=True, tile="slab_m4")
    return dict(route=route, baseline=samples[0], tile=samples[1], decision=decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, action="append", required=True, metavar=("M","N","K"))
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--out", type=Path, default=ROOT / "build/q6-slab.json")
    parser.add_argument("--header", type=Path)
    parser.add_argument("--history-only", action="store_true")
    args = parser.parse_args()
    if args.workers > len(os.sched_getaffinity(0)) or args.iters < 10 or args.iters % 2:
        parser.error("pin enough CPUs and request at least ten even pairs")
    routes = [(*shape, args.workers) for shape in args.shape]
    header(routes)
    os.environ["CK_NUM_THREADS"] = str(args.workers)
    engine = ROOT / "build/libckernel_engine.so"
    identity = ledger.preflight("q6-slab", routes, args, engine)
    if identity is None:
        return
    if not {"avx2", "fma", "f16c"}.issubset(Path("/proc/cpuinfo").read_text().split()):
        parser.error("requires AVX2 FMA and F16C")
    with tempfile.TemporaryDirectory() as d:
        lib = probe(Path(d), engine, routes)
        pool = P(lib.ck_threadpool_global())
        if not pool or lib.ck_threadpool_n_threads(pool) != args.workers:
            parser.error("unexpected worker count")
        runs = [compare(lib, pool, route, args.iters, identity) for route in routes]
    args.out.write_text(json.dumps(dict(context=identity, runs=runs), indent=2, allow_nan=False)+"\n")
    ledger.archive("q6-slab", identity, runs)
    if args.header:
        args.header.write_text(header([r["route"] for r in runs if r["decision"]["selected"] == "slab_m4"]))
    for run in runs:
        print(run["route"], run["decision"])


if __name__ == "__main__":
    main()
