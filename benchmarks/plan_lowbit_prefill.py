"""Measure dense low-bit panels against the one-row result on the same host."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.run_muse_glimmer_gguf_v8 import Decoder, PROJECTIONS, bind_engine
from version.v8.scripts.performance_planner_v8 import lowbit_panel, summarize

WIDTHS = {"muse": 6656, "qwen3": 4096, "gemma3": 2560, "llama3": 4096, "nemotron9_attn_out": 5120}
KINDS = ("IQ1_S", "IQ1_M", "Q2_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q3_K", "IQ3_XXS", "IQ3_S", "IQ4_XS")


def geometries():
    # Include the 32x4 tile boundaries and partial M/N tiles. Nemotron's
    # 4480-wide embedding is not divisible by 256, so use its attention output.
    for family, width in WIDTHS.items():
        for kind in KINDS:
            yield f"{family}/{kind}", kind, 32, 65 if family in ("gemma3", "llama3") else 64, width
            if kind.startswith(("IQ2_", "IQ3_")):
                for rows in (31, 33):
                    yield f"{family}/{kind}/m{rows}", kind, rows, 67, width


def panel(lib, kind, m, n, k, repeats):
    plan = lowbit_panel(kind, m, n, k)
    rng = np.random.default_rng(271)
    block, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[kind]]
    w = rng.integers(0, 256, (n, k // block, size), dtype=np.uint8)
    if w.nbytes != plan["payload_bytes"]["weights"] or PROJECTIONS[kind][1] != plan["activation"]:
        raise ValueError(f"planner layout mismatch for {kind}")
    if kind == "IQ1_M":
        w[:, :, 49:56:2] &= 15
        w[:, :, 53] |= 64
        w[:, :, 55] |= 48
    else:
        offset = {"Q2_K": 80, "Q3_K": 108}.get(kind, 0)
        w[:, :, offset : offset + 2] = (
            rng.uniform(0.001, 0.07, (n, k // block, 1)).astype("<f2").view(np.uint8)
        )
        if kind == "Q2_K":
            w[:, :, 82:84] = [0, 48]
    x = rng.standard_normal((m, k), dtype=np.float32)
    decoder = Decoder.__new__(Decoder)
    decoder.lib = lib
    decoder.w = {"w": w.reshape(n, -1)}
    decoder.kinds = {"w": kind}
    expected = np.vstack([decoder.project(row[None], "w")[0] for row in x])
    if not np.isfinite(expected).all():
        raise ValueError(f"non-finite reference {kind}")
    samples = []
    for rep in range(repeats + 1):
        start = time.perf_counter_ns()
        (y,) = decoder.project(x, "w")
        elapsed = time.perf_counter_ns() - start
        np.testing.assert_array_equal(y.view("u4"), expected.view("u4"))
        if rep:
            samples.append(elapsed / 1e6)
    return dict(
        plan=plan, output_sha256=hashlib.sha256(expected).hexdigest(), **summarize(plan, samples)
    )


def compare(old, new, limit):
    if not math.isfinite(limit) or limit < 0 or old["host"] != new["host"]:
        raise ValueError("invalid threshold or unmatched host settings")
    expected = {name: lowbit_panel(t, m, n, k) for name, t, m, n, k in geometries()}
    if set(old["runs"]) != set(expected) or set(new["runs"]) != set(expected):
        raise ValueError("incomplete panel suite")
    failures = []
    for name, row in new["runs"].items():
        ref = old["runs"][name]
        if (ref["plan"] != expected[name] or row["plan"] != expected[name]
                or ref["output_sha256"] != row["output_sha256"]):
            raise ValueError(f"changed projection contract for {name}")
        for sample in (ref, row):
            samples = sample["samples_ms"]
            if len(samples) < 5 or summarize(row["plan"], samples)["median_ms"] != sample["median_ms"]:
                raise ValueError(f"invalid timing for {name}")
        ratio = row["median_ms"] / ref["median_ms"]
        if ratio > 1 + limit:
            failures.append(f"{name} latency increased {ratio-1:.1%}")
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", type=Path, default=ROOT / "build/libckernel_engine.so")
    p.add_argument("--out", type=Path, default=ROOT / "build/lowbit.json")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--limit", type=float, default=0.15)
    args = p.parse_args()
    if args.iters < 1 or (
        args.baseline and (args.iters < 5 or args.out.resolve() == args.baseline.resolve())
    ):
        p.error("use distinct files and at least five repeats for latency comparisons")
    os.environ.setdefault("CK_NUM_THREADS", "1")
    lib = bind_engine(args.lib.resolve())
    host = dict(
        node=platform.node(),
        machine=platform.machine(),
        affinity=sorted(os.sched_getaffinity(0)),
        threads=os.environ["CK_NUM_THREADS"],
    )
    runs = {name: panel(lib, t, m, n, k, args.iters) for name, t, m, n, k in geometries()}
    report = dict(host=host, runs=runs, engine_sha256=hashlib.sha256(args.lib.read_bytes()).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(runs)} panels matched individual rows")
    if args.baseline:
        failures = compare(json.loads(args.baseline.read_text()), report, args.limit)
        if failures:
            raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
