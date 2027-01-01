"""Time production dispatch and packed x16 Q4_K on the same packed inputs and verify each result."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from performance_planner_v8 import packed_q4_plan, q4_geometry_header, summarize, verified_q4_route

# (output rows, input width) for individual dense projections.
SHAPES = {
    "muse": [(4096, 6656), (256, 6656), (6656, 4096), (19968, 6656), (6656, 19968)],
    "qwen3": [(4096, 4096), (1024, 4096), (12288, 4096), (4096, 12288)],
    # Qwen3-VL-8B packs gate and up into a single output panel.
    "qwen3vl": [(1024, 4096), (4096, 4096), (24576, 4096), (4096, 12288)],
    "gemma3": [(4096, 2560), (1024, 2560), (2560, 4096), (10240, 2560), (2560, 10240)],
    "llama3": [(14336, 4096), (4096, 14336)],
}
P, I = ct.c_void_p, ct.c_int


def projection_groups(families):
    """One measurement per geometry, even when several families use it."""
    groups = {}
    for family in dict.fromkeys(families or SHAPES):
        for shape in SHAPES[family]:
            groups.setdefault(shape, []).append(family)
    return groups


def projection(lib, m, n, k, workers, count):
    rng = np.random.default_rng(135)
    x = rng.standard_normal((m, k), dtype=np.float32)
    a = np.empty((m, k // 256, 292), np.uint8)
    lib.quantize_batch_q8_k(P(x.ctypes.data), P(a.ctypes.data), m, k)
    w = rng.integers(0, 256, (n, k // 256, 144), dtype=np.uint8)
    w[:, :, :4] = rng.uniform(0.001, 0.01, (n, k // 256, 2)).astype("<f2").view(np.uint8)
    bias = rng.standard_normal(n, dtype=np.float32)
    # Keep weights live across the entire sweep. The production cache keys
    # packs by source address, N and K. Rotate cases to exceed L3 capacity.
    size = lib.q4_k_packed_vnni_x16_block_size
    size.restype = ct.c_size_t
    packed = np.empty(((n + 15) // 16, k // 256, size()), np.uint8)
    plan = packed_q4_plan(m, n, k, 16)
    if packed.nbytes != plan["payload_bytes"]["q4_k_interleaved"]:
        raise ValueError("planner and kernel disagree on packed bytes")
    pack = lib.pack_q4_k_to_packed_vnni_x16
    pack.argtypes, pack.restype = [P, P, I, I], None
    start = time.perf_counter_ns()
    pack(w.ctypes.data, packed.ctypes.data, n, k)
    packing = (time.perf_counter_ns() - start) / 1e6
    calls, outputs = {}, {}
    samples = {8: [], 16: []}
    for lanes in (8, 16):
        outputs[lanes] = np.full((m, n), np.nan, np.float32)
        fn = (
            lib.gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch
            if lanes == 8
            else lib.gemm_nt_q4_k_packed_vnni_x16_q8_k_split_min_threaded_4m
        )
        matrix, extra = (w, ()) if lanes == 8 else (packed, (workers,))
        fn.argtypes, fn.restype = [P] * 4 + [I] * (3 + len(extra)), None
        calls[lanes] = fn, (
            a.ctypes.data,
            matrix.ctypes.data,
            bias.ctypes.data,
            outputs[lanes].ctypes.data,
            m,
            n,
            k,
            *extra,
        )
    for rep in range(count + 1):
        # Balance execution order within both training and held-out pairs.
        for lanes in ((8, 16) if rep % 4 in (0, 1) else (16, 8)):
            fn, args = calls[lanes]
            outputs[lanes].fill(np.nan)
            start = time.perf_counter_ns()
            fn(*args)
            ms = (time.perf_counter_ns() - start) / 1e6
            if rep:
                samples[lanes].append(ms)
        if not np.isfinite(outputs[8]).all() or outputs[8].tobytes() != outputs[16].tobytes():
            raise ValueError(f"provider mismatch at {(m,n,k)}")
        yield None
    yield {
        "shape": [m, n, k],
        "workers": workers,
        "serial_x16_pack_ms": packing,
        "default_samples_ms": samples[8],
        "x16_4m": summarize(plan, samples[16]),
        "decision": verified_q4_route(samples[8], samples[16], exact=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, default=ROOT / "build/libckernel_engine.so")
    parser.add_argument("--out", type=Path, default=ROOT / "build/q4-plan.json")
    parser.add_argument("--header", type=Path)
    parser.add_argument("--probe-decode", action="store_true",
                        help="also test reusing prepared x16 or x8 weights in repacked GEMV")
    parser.add_argument("--family", choices=list(SHAPES), action="append")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--iters", type=int, default=16)
    args = parser.parse_args()
    if not 16 <= args.tokens <= 512 or args.tokens % 4 or args.iters < 10 or args.iters % 2:
        parser.error("use 16..512 tokens divisible by four and an even count of at least ten pairs")
    if not 2 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("need at least two workers within the current CPU affinity")
    os.environ["CK_NUM_THREADS"] = str(args.workers)
    lib = ct.CDLL(str(args.lib.resolve()))
    if not all(getattr(lib, f"ck_q4k_packed_vnni_x{v}_available")() for v in (8, 16)):
        parser.error("requires a build with both VNNI providers")
    lib.ck_threadpool_global.restype = P
    pool = lib.ck_threadpool_global()
    if not pool or lib.ck_threadpool_n_threads(P(pool)) != args.workers:
        parser.error("thread pool differs from requested worker count")
    cases = [
        (families, projection(lib, args.tokens, n, k, args.workers, args.iters))
        for (n, k), families in projection_groups(args.family).items()
    ]
    for _ in range(args.iters + 1):
        for _, case in cases:
            next(case)
    runs = []
    for families, case in cases:
        row = next(case)
        runs.append({"family": families[0], "families": families, **row})
        print(",".join(families), row["shape"], row["decision"], flush=True)
    routes = [(*r["shape"], r["workers"]) for r in runs if r["decision"]["selected"] == "x16_4m"]
    report = {
        "runs": runs,
        "probe_decode": args.probe_decode,
        "machine": platform.machine(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "engine_sha256": hashlib.sha256(args.lib.read_bytes()).hexdigest(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.header:
        args.header.parent.mkdir(parents=True, exist_ok=True)
        args.header.write_text(q4_geometry_header(routes, probe_decode=args.probe_decode))


if __name__ == "__main__":
    main()
