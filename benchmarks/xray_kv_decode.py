#!/usr/bin/env python3
"""Compare native GQA decode providers on identical Q/K/V histories."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np


DECODE = {
    "fp32": "attention_forward_decode_head_major_gqa_flash",
    "fp16_legacy": "attention_forward_decode_head_major_gqa_flash_f16cache",
    "fp16_split": "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
}
# CK_ATTN_REDUCTION_F16_ONLINE_FP32_MERGE in ckernel_engine.h.
F16_ONLINE_FP32_MERGE = 1
APPEND = {"fp32": "kv_cache_store_batch_f32", "fp16": "kv_cache_store_batch_f16"}


def bind(library, name, integers, returns_status=False):
    function = getattr(library, name)
    function.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * integers
    function.restype = ct.c_int if returns_status else None
    return function


def append(function, cache, rows, start):
    heads, capacity, dim = cache[0].shape
    function(
        cache[0].ctypes.data, cache[1].ctypes.data,
        rows[0].ctypes.data, rows[1].ctypes.data,
        start, rows[0].shape[1], heads, dim, capacity,
    )


def prepare_decode(function, name, query, cache, live, output):
    kv_heads, capacity, dim = cache[0].shape
    args = (
        query.ctypes.data, cache[0].ctypes.data, cache[1].ctypes.data,
        output.ctypes.data, len(query), kv_heads, live, capacity, dim, dim,
    )
    if name == "fp16_split":
        args += (F16_ONLINE_FP32_MERGE,)
    return function, args


def invoke(call):
    function, args = call
    status = function(*args)
    if status not in (None, 0):
        raise RuntimeError(f"{function.__name__} returned status {status}")


def reference(query, rows):
    """Stable FP64 softmax; use the exact stored values supplied in rows."""
    keys, values = (row.astype(np.float64) for row in rows)
    groups = len(query) // len(keys)
    queries = query.astype(np.float64).reshape(len(keys), groups, -1)
    scores = (queries @ keys.swapaxes(1, 2)) / np.sqrt(query.shape[1])
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return (weights @ values).reshape(query.shape)


def compare(actual, expected, threshold):
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    if not finite:
        return {"pass": False, "finite": False}
    error = np.abs(actual - expected)
    failed = np.argwhere(error > threshold)
    return {
        "pass": len(failed) == 0,
        "finite": True,
        "max_abs": float(error.max()),
        "rms": float(np.sqrt(np.mean(error ** 2))),
        "max_abs_limit": threshold,
        "first_outside_limit": failed[0].tolist() if len(failed) else None,
    }


def check_history(writers, decode, rng, geometry, live, capacity, repeats, iterations):
    heads, kv_heads, dim = geometry
    query = rng.standard_normal((heads, dim), dtype=np.float32)
    shape = (kv_heads, live, dim)
    rows = tuple(rng.standard_normal(shape, dtype=np.float32) for _ in range(2))
    rounded = tuple(row.astype(np.float16) for row in rows)
    original_reference = reference(query, rows)
    rounded_reference = reference(query, rounded)

    caches = {
        storage: tuple(np.full((kv_heads, capacity, dim), np.nan, dtype=dtype) for _ in range(2))
        for storage, dtype in (("fp32", np.float32), ("fp16", np.float16))
    }
    for storage, cache in caches.items():
        if live > 1:
            prefix = tuple(np.ascontiguousarray(row[:, :-1]) for row in rows)
            append(writers[storage], cache, prefix, 0)
        last = tuple(np.ascontiguousarray(row[:, -1:]) for row in rows)
        append(writers[storage], cache, last, live - 1)
    outputs = {name: np.full_like(query, np.nan) for name in decode}
    calls = {
        name: prepare_decode(fn, name, query, caches[name.split("_")[0]], live, outputs[name])
        for name, fn in decode.items()
    }

    checks = {}
    for name, call in calls.items():
        invoke(call)
        expected = original_reference if name == "fp32" else rounded_reference
        # Split reduction also rounds Q and stores half-precision partial values.
        limit = 5e-3 if name == "fp16_split" else 1e-4
        checks[name] = compare(outputs[name], expected, limit)
    if "fp16_legacy_baseline" in outputs:
        checks["fp16_legacy_bitwise"] = {
            "pass": bool(np.array_equal(outputs["fp16_legacy"].view(np.uint32),
                                        outputs["fp16_legacy_baseline"].view(np.uint32)))
        }

    for storage, cache in caches.items():
        expected = rows if storage == "fp32" else rounded
        checks[f"{storage}_append_contents"] = {
            "pass": all(np.array_equal(actual[:, :live], wanted) for actual, wanted in zip(cache, expected))
        }
        checks[f"{storage}_append_unused_tail"] = {
            "pass": all(bool(np.isnan(buffer[:, live:]).all()) for buffer in cache)
        }
    guard = np.full_like(query, -123.0)
    function, args = prepare_decode(decode["fp16_split"], "fp16_split", query, caches["fp16"], capacity + 1, guard)
    checks["split_rejects_over_capacity"] = {
        "pass": function(*args) != 0 and bool(np.all(guard == -123.0))
    }

    samples = {name: [] for name in calls}
    if repeats and all(check["pass"] for check in checks.values()):
        names = list(calls)
        for batch in range(repeats):
            # Alternate order, including the position of candidate vs baseline.
            order = names if batch % 2 == 0 else list(reversed(names))
            for name in order:
                function, args = calls[name]
                invoke(calls[name])
                start = time.perf_counter_ns()
                for _ in range(iterations):
                    status = function(*args)
                    if status not in (None, 0):
                        raise RuntimeError(f"{function.__name__} returned status {status}")
                samples[name].append((time.perf_counter_ns() - start) / iterations / 1000)

    # Interleave distinct histories. Rewinding the first leaves a populated
    # stale suffix. The second reader must reproduce its earlier result.
    replacement = tuple(rng.standard_normal((kv_heads, 1, dim), dtype=np.float32) for _ in range(2))
    for storage, cache in caches.items():
        second = tuple(buffer.copy() for buffer in cache)
        append(writers[storage], second, tuple(-row for row in replacement), 0)
        append(writers[storage], cache, replacement, 0)
        rounded_replacement = tuple(row.astype(cache[0].dtype) for row in replacement)
        expected = reference(query, rounded_replacement)
        for name, fn in decode.items():
            if name.split("_")[0] != storage:
                continue
            before = np.full_like(query, np.nan)
            invoke(prepare_decode(fn, name, query, second, live, before))
            fresh = np.full_like(query, np.nan)
            invoke(prepare_decode(fn, name, query, cache, 1, fresh))
            invoke(prepare_decode(fn, name, query, second, live, outputs[name]))
            checks[f"{name}_rewind"] = compare(fresh, expected, 5e-3 if name == "fp16_split" else 1e-4)
            checks[f"{name}_other_cache"] = {
                "pass": bool(np.array_equal(before.view(np.uint32), outputs[name].view(np.uint32)))
            }

    return {
        "live": live,
        "capacity": capacity,
        "checks": checks,
        "fp16_storage_rounding": compare(rounded_reference, original_reference, 5e-3),
        "kv_bytes": {storage: sum(buffer.nbytes for buffer in cache) for storage, cache in caches.items()},
        "warm_kernel_us": {
            name: {"samples": values, "median": statistics.median(values)}
            for name, values in samples.items() if values
        },
        "pass": all(check["pass"] for check in checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--legacy-baseline", type=Path, help="Compare the legacy provider to a previous engine build.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=[1, 256, 257, 1024, 1025, 4096])
    parser.add_argument("--geometry", type=int, nargs=3, metavar=("Q_HEADS", "KV_HEADS", "DIM"),
                        default=(8, 2, 128))
    parser.add_argument("--repeats", type=int, default=0, help="Timing batches per history; zero runs X-Ray only.")
    parser.add_argument("--iterations", type=int, default=20, help="Calls per timed batch.")
    parser.add_argument("--seed", type=int, default=4321)
    args = parser.parse_args()
    heads, kv_heads, dim = args.geometry
    if min(args.contexts) <= 0 or min(args.geometry) <= 0 or heads % kv_heads or args.repeats < 0 or args.iterations < 1:
        parser.error("positive contexts, dimensions and iterations, divisible head grouping, and nonnegative repeats required")

    path = args.library.resolve(strict=True)
    library = ct.CDLL(str(path))
    library.ck_get_num_threads.argtypes = []
    library.ck_get_num_threads.restype = ct.c_int
    writers = {name: bind(library, symbol, 5) for name, symbol in APPEND.items()}
    decode = {name: bind(library, symbol, 7 if name == "fp16_split" else 6, name == "fp16_split")
              for name, symbol in DECODE.items()}
    stamp = path.parent / ".ck_build_flags"
    with path.open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    cpuinfo = Path("/proc/cpuinfo")
    cpu = {}
    if cpuinfo.exists():
        for line in cpuinfo.read_text().split("\n\n", 1)[0].splitlines():
            key, _, value = line.partition(":")
            if key.strip() in {"model name", "flags", "Features"}:
                cpu[key.strip()] = value.strip()
    report = {
        "host": platform.node(),
        "machine": platform.machine(),
        "cpu": cpu,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "library": str(path),
        "library_sha256": digest,
        "build_flags": stamp.read_text().strip() if stamp.exists() else None,
        "threads": library.ck_get_num_threads(),
        "providers": DECODE,
        "append_providers": APPEND,
        "geometry": {"query_heads": heads, "kv_heads": kv_heads, "head_dim": dim},
        "seed": args.seed,
        "numpy_version": np.__version__,
        "timing": {"batches": args.repeats, "calls_per_batch": args.iterations,
                   "includes": "one decode provider call plus ctypes and loop overhead"},
        "histories": [],
    }
    if args.legacy_baseline:
        baseline = args.legacy_baseline.resolve(strict=True)
        with baseline.open("rb") as binary:
            report["legacy_baseline"] = {"path": str(baseline), "sha256": hashlib.file_digest(binary, "sha256").hexdigest()}
        decode["fp16_legacy_baseline"] = bind(ct.CDLL(str(baseline)), DECODE["fp16_legacy"], 6)
    rng = np.random.default_rng(args.seed)
    try:
        for live in args.contexts:
            report["histories"].append(
                check_history(writers, decode, rng, args.geometry, live, live + 13, args.repeats, args.iterations)
            )
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        report["pass"] = len(report["histories"]) == len(args.contexts) and all(
            history["pass"] for history in report["histories"]
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
