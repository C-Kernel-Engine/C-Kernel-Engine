"""Exact dyadic projection fixtures across CPU builds. Timings are advisory."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Explicit input ABIs. Some similarly named functions quantize FP32 internally.
SYMBOLS = {
    "fp32": "gemm_nt_f32_llama_production",
    "fp16": "gemm_nt_f16",
    "bf16": "gemm_nt_bf16",
    "q8_0": "gemm_nt_q8_0_q8_0",
    "q5_0": "gemm_nt_q5_0_q8_0",
    "q4_k": "gemm_nt_q4_k_q8_k",
    "q5_k": "gemm_nt_q5_k_q8_k",
    "q6_k": "gemm_nt_q6_k_q8_k",
}


def pack(*parts):
    return np.concatenate([p.copy(order="C").view(np.uint8).reshape(len(p), -1)
                           for p in parts], axis=1)


def blocks(values, kind, rng):
    """Return physical bytes and independent logical values before packing."""
    rows, k = values.shape
    if kind == "fp32":
        return values, values
    if kind == "bf16":
        return (values.view(np.uint32) >> 16).astype(np.uint16), values
    if kind == "fp16":
        return values.astype(np.float16), values
    size = 256 if kind.endswith("_k") else 32
    count = rows * (k // size)
    scale = np.full(count, 1 / 16, dtype=np.float16)
    if kind in ("q8_k", "q8_0"):
        q = (values * 16).astype(np.int8).reshape(count, size)
        if kind == "q8_k":
            sums = q.reshape(count, 16, 16).sum(-1, dtype=np.int16)
            return pack(scale.astype(np.float32), q, sums), values
        return pack(scale, q), values
    if kind == "q5_0":
        z = rng.integers(0, 32, (count, 32), dtype=np.uint8)
        high = np.packbits(z >> 4, axis=1, bitorder="little")
        low = (z[:, :16] & 15) | (z[:, 16:] << 4)
        return pack(scale, high, low), (z.astype(float).reshape(rows, k) - 16) / 16
    if kind == "q6_k":
        z = rng.integers(0, 64, (count, 2, 4, 32), dtype=np.uint8)
        sub = rng.integers(-3, 4, (count, 16), dtype=np.int8)
        low = (z[:, :, :2] & 15) | (z[:, :, 2:] << 4)
        high = np.bitwise_or.reduce([(z[:, :, j] >> 4) << (2 * j) for j in range(4)])
        decoded = (z.astype(float).reshape(count, 16, 16) - 32) * sub[:, :, None]
        return pack(low, high, sub, scale), decoded.reshape(rows, k) / 16
    # Exercise upper scale bits, asymmetry and every Q5 high-bit plane.
    z = rng.integers(0, 32 if kind == "q5_k" else 16, (count, 8, 32), dtype=np.uint8)
    s, h = rng.integers(0, 64, (2, count, 8), dtype=np.uint8)
    metadata = pack(s[:, :4] | ((s[:, 4:] >> 4) << 6),
                    h[:, :4] | ((h[:, 4:] >> 4) << 6),
                    (s[:, 4:] & 15) | (h[:, 4:] << 4))
    low = (z[:, ::2] & 15) | (z[:, 1::2] << 4)
    high = [np.packbits(z >> 4, axis=1, bitorder="little")] if kind == "q5_k" else []
    decoded = z.astype(float) * s[..., None] - h[..., None]
    return pack(scale, scale, metadata, *high, low), decoded.reshape(rows, k) / 16


def verify(storage, expected):
    if not np.all(storage[[0, -1]] == -1234567):
        raise AssertionError("output guard changed")
    np.testing.assert_array_equal(storage[1:-1], expected.ravel())


def measure(engine, kind, m, n, k, repeats, *, amplitude=7):
    # Limit activation magnitude for wide cases to keep integer partial sums under
    # 2**24 even at max Q5_K scale. All operands and results are dyadic.
    if not 1 <= amplitude <= 7 or k * amplitude * 31 * 63 >= 2**24:
        raise ValueError("projection exceeds exact FP32 fixture bounds")
    rng = np.random.default_rng(26)
    act = "q8_k" if kind.endswith("_k") else "q8_0" if kind.endswith("_0") else "fp32"
    a, x = blocks(rng.integers(-amplitude, amplitude+1, (m, k)).astype("f4") / 16, act, rng)
    b, w = blocks(rng.integers(-7, 8, (n, k)).astype("f4") / 16, kind, rng)
    expected = x.astype(float) @ w.astype(float).T
    storage = np.full(m * n + 2, -1234567, dtype="f4")
    fn = getattr(engine, SYMBOLS[kind])
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
    fn.restype = None
    args = (a.ctypes.data, b.ctypes.data, None, storage[1:].ctypes.data, m, n, k)
    times = []
    for step in range(repeats + 1):
        storage[1:-1].fill(np.nan)
        start = time.perf_counter_ns()
        fn(*args)
        elapsed = time.perf_counter_ns() - start
        verify(storage, expected)
        if step:
            times.append(elapsed)
    return dict(symbol=SYMBOLS[kind], activation=act, weight=kind, shape=[m, n, k],
                input_bytes=a.nbytes, weight_bytes=b.nbytes, output_bytes=4*m*n,
                output_sha256=hashlib.sha256(storage[1:-1]).hexdigest(),
                samples_ns=times, median_ns=statistics.median(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, default=ROOT / "build/libckernel_engine.so")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("positive iteration count required")
    lib = ct.CDLL(str(args.lib.resolve()))
    runs = [measure(lib, kind, *shape, args.iters) for kind in SYMBOLS
            for shape in [(1, 17, 256), (2, 65, 512), (16, 256, 1024)]]
    report = dict(machine=platform.machine(), affinity=sorted(os.sched_getaffinity(0)),
                  library_sha256=hashlib.sha256(args.lib.read_bytes()).hexdigest(),
                  exact=True, advisory_only=True, runs=runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(runs)} exact projection cases on {report['machine']}")


if __name__ == "__main__":
    main()
