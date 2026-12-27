"""Compare serial Q4_K x16 packing with an existing library on the same CPU."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import time

import numpy as np


def provider(path):
    lib = ct.CDLL(str(path.resolve()))
    size = lib.q4_k_packed_vnni_x16_block_size
    size.restype = ct.c_size_t
    if size() != 2384:
        raise ValueError(f"unexpected x16 ABI in {path}")
    fn = lib.pack_q4_k_to_packed_vnni_x16
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
    fn.restype = None
    return fn


def measure(packers, n, k, pairs):
    blocks = k // 256
    source = np.random.default_rng(42).integers(0, 256, (n, blocks, 144), dtype=np.uint8)
    outputs = [np.empty(((n + 15) // 16, blocks, 2384), dtype=np.uint8) for _ in packers]
    samples = [[], []]
    for rep in range(pairs + 1):
        for index in ((0, 1) if rep % 2 else (1, 0)):
            target = outputs[index]
            target.fill(0xA5 if index else 0x5A)
            args = (source.ctypes.data, target.ctypes.data, n, k)
            start = time.perf_counter_ns()
            packers[index](*args)
            duration = (time.perf_counter_ns() - start) / 1e6
            if rep:
                samples[index].append(duration)
        if not np.array_equal(*outputs):
            raise ValueError(f"packed bytes differ for N={n} K={k}")
    return dict(
        n=n,
        k=k,
        bytes=outputs[0].nbytes,
        sha256=hashlib.sha256(outputs[0]).hexdigest(),
        before_ms=samples[0],
        after_ms=samples[1],
        median_speedup=median(samples[0]) / median(samples[1]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, default=Path("build/libckernel_engine.so"))
    parser.add_argument("--out", type=Path, default=Path("build/q4-x16-pack.json"))
    parser.add_argument("--pairs", type=int, default=10)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("use an even number of pairs")
    paths = (args.before, args.after)
    if args.out.resolve() in (p.resolve() for p in paths):
        parser.error("output must be separate from both libraries")
    packers = [provider(p) for p in paths]
    report = dict(
        machine=platform.machine(),
        affinity=sorted(os.sched_getaffinity(0)),
        libraries=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        runs=[],
    )
    for n, k in [(257, 6656), (1024, 2560), (4096, 4096), (19968, 6656), (6656, 19968)]:
        result = measure(packers, n, k, args.pairs)
        report["runs"].append(result)
        print(n, k, result["median_speedup"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
