"""Check common quantized GEMMs. Compare warm times only with a pinned baseline."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.sweep_projection_contracts import SYMBOLS, measure
from version.v8.scripts.performance_planner_v8 import direct_k_panel

# Full hidden widths, narrow output panels to keep the oracle cheap in CI.
# The two 4096-wide families exercise aligned and residual tiles respectively.
PANELS = {"muse": (64, 6656), "gemma3": (65, 2560), "qwen3": (64, 4096), "llama3": (65, 4096)}
FORMATS = ("q4_k", "q5_k", "q5_0", "q6_k", "q8_0")


def cases():
    for family, (n, k) in PANELS.items():
        for kind in FORMATS:
            for m in (1, 32):
                yield family, kind, m, n, k


def validated(report):
    expected = set(cases())
    rows = {}
    for row in report["runs"]:
        key = row["family"], row["weight"], *row["shape"]
        if key not in expected or row["symbol"] != SYMBOLS[key[1]]:
            raise ValueError(f"unexpected or duplicate projection {key}")
        expected.remove(key)
        times = row["samples_ns"]
        if len(times) < 5 or any(type(t) is not int or t <= 0 for t in times):
            raise ValueError(f"invalid samples for {key}")
        rows[key] = row["output_sha256"], statistics.median(times)
    if expected:
        raise ValueError("missing projection cases")
    return rows


def compare(reference, current, limit):
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("invalid regression allowance")
    if reference["environment"] != current["environment"]:
        raise ValueError("baseline requires matching CPU, affinity, ABI and threads")
    before, after = validated(reference), validated(current)
    failures = []
    for key, (digest, elapsed) in after.items():
        old_digest, old = before[key]
        if digest != old_digest:
            raise ValueError(f"output changed for {key}")
        if (elapsed - old) / old > limit:
            failures.append(f"{key} median latency increased {elapsed/old-1:.1%}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, default=ROOT / "build/libckernel_engine.so")
    parser.add_argument("--out", type=Path, default=ROOT / "build/quantized-projections.json")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--limit", type=float, default=0.15)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args()
    if args.iters < 5 or (args.baseline and args.baseline.resolve() == args.out.resolve()):
        parser.error("use at least five samples and separate baseline and output paths")
    cpu = next(
        (
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        platform.machine(),
    )
    env = dict(
        cpu=cpu,
        machine=platform.machine(),
        affinity=sorted(os.sched_getaffinity(0)),
        threads=os.getenv("CK_NUM_THREADS", "auto"),
        abi="dyadic-panel-v1",
    )
    lib = ctypes.CDLL(str(args.lib.resolve()))
    runs = [
        dict(family=family, **measure(lib, kind, m, n, k, args.iters, amplitude=1))
        for family, kind, m, n, k in cases()
    ]
    for row in runs:
        if row["weight"] == "q5_k":
            row["single_worker_plan"] = direct_k_panel(row["weight"], *row["shape"])
    report = dict(
        environment=env, runs=runs, library_sha256=hashlib.sha256(args.lib.read_bytes()).hexdigest()
    )
    validated(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(runs)} exact projection panels")
    if args.baseline:
        failures = compare(json.loads(args.baseline.read_text()), report, args.limit)
        if failures:
            raise SystemExit("\n".join(failures))
        print(f"All median latencies within {args.limit:.1%} of baseline")


if __name__ == "__main__":
    main()
