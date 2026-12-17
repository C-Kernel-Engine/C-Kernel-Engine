"""Compare matched-thread CKE and repacked GGML graphs at multiple prompt lengths."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import platform
import hashlib
import statistics
import subprocess
import sys


# Seven iterations of a short prompt can finish in under two milliseconds,
# making worker scheduling dominate the sample on shared runners. Time both
# implementations over the same longer window at every prompt length.
REPEATS = 32


def measure(binary, tokens, threads, limit):
    env = dict(os.environ, CK_NUM_THREADS=str(threads), CK_THREADPOOL_CAPACITY=str(threads),
               CK_Q4K_LLAMA_THREADS=str(threads), OMP_NUM_THREADS="1",
               CK_Q4K_PERF_M=str(tokens), CK_Q4K_PERF_N="2048", CK_Q4K_PERF_K="2048",
               CK_Q4K_PERF_REPEATS=str(REPEATS))
    # Enforce the limit on the median of three independent process runs.
    env.pop("CK_Q4K_LLAMA_MAX_RATIO", None)
    case = dict(tokens=tokens, samples=[], passed=False)
    for _ in range(3):
        result = subprocess.run([binary, "--perf"], capture_output=True, text=True, env=env)
        match = re.search(rf"Q4_K performance: M={tokens} N=2048 K=2048 repeats={REPEATS} "
                          r"ck_ms=([0-9.]+) llama_ms=([0-9.]+) ck_over_llama=([0-9.]+)", result.stdout)
        exact = f"bit_exact ({tokens * 2048} values) [PASS]"
        if result.returncode or not match or exact not in result.stdout:
            case["error"] = f"Missing exact production result or exit {result.returncode}"
            print(result.stdout, result.stderr, file=sys.stderr)
            return case
        ck, llama, ratio = map(float, match.groups())
        if not all(math.isfinite(v) and v > 0 for v in (ck, llama, ratio)):
            case["error"] = "Invalid timing"
            return case
        case["samples"].append(dict(ck_ms=ck, llama_ms=llama, ck_over_llama=ratio))
    case["median_ratio"] = statistics.median(s["ck_over_llama"] for s in case["samples"])
    case["passed"] = case["median_ratio"] <= limit
    return case


def compare_baseline(report, baseline, allowed_pct):
    if not math.isfinite(allowed_pct) or allowed_pct < 0:
        raise ValueError("Expected a finite nonnegative regression budget")
    for key in ("schema", "host", "cpu", "affinity", "llama_revision", "ggml_cpu_sha256",
                "threads", "n", "k", "repeats"):
        if report[key] != baseline[key]:
            raise ValueError(f"Incompatible baseline field {key}")
    if [c["tokens"] for c in report["cases"]] != [c["tokens"] for c in baseline["cases"]]:
        raise ValueError("Incompatible baseline prompt lengths")
    for case, previous in zip(report["cases"], baseline["cases"]):
        samples = previous["samples"]
        if not previous["passed"] or len(samples) != 3 or not all(
                math.isfinite(s["ck_ms"]) and s["ck_ms"] > 0 for s in samples):
            raise ValueError(f"Invalid baseline samples at M={case['tokens']}")
        if case.get("error"):
            continue
        prior = statistics.median(s["ck_ms"] for s in samples)
        current = statistics.median(s["ck_ms"] for s in case["samples"])
        case["baseline_ms"] = prior
        case["change_pct"] = 100 * (current / prior - 1)
        case["passed"] &= current <= prior * (1 + allowed_pct / 100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("llama", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    threads = int(os.getenv("CK_Q4K_PERF_THREADS", "4"))
    limit = float(os.getenv("CK_Q4K_LLAMA_MAX_RATIO", "2.5"))
    if threads < 1 or not math.isfinite(limit) or limit <= 0 or os.getenv("CK_GGML_TRACE") == "1":
        parser.error("Require positive threads and ratio with tracing disabled")
    if not (args.llama / ".git").exists():
        parser.error("Expected a llama.cpp checkout")
    revision = subprocess.check_output(["git", "-C", args.llama, "rev-parse", "HEAD"], text=True).strip()
    if revision != os.getenv("LLAMA_CPP_COMMIT", revision):
        parser.error("llama.cpp revision mismatch")
    cases = []
    for tokens in (16, 32, 64, 128, 256, 1028):
        case = measure(args.binary, tokens, threads, limit)
        cases.append(case)
    cpu = platform.machine()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    lib = args.llama / "build/bin/libggml-cpu.so"
    report = dict(schema=1, llama_revision=revision, threads=threads, max_ratio=limit,
                  ggml_cpu_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
                  host=platform.node(), cpu=cpu, affinity=sorted(os.sched_getaffinity(0))
                  if hasattr(os, "sched_getaffinity") else None,
                  n=2048, k=2048, repeats=REPEATS, cases=cases)
    baseline = os.getenv("CK_Q4K_BASELINE")
    if baseline:
        if Path(baseline).resolve() == args.output.resolve():
            parser.error("Save the baseline separately from the current output")
        report["allowed_pct"] = float(os.environ["CK_Q4K_MAX_REGRESSION_PCT"])
        compare_baseline(report, json.loads(Path(baseline).read_text()), report["allowed_pct"])
    for case in cases:
        delta = f" change={case['change_pct']:+.2f}%" if "change_pct" in case else ""
        print(f"prefill M={case['tokens']} N=2048 K=2048 CK/GGML time "
              f"{case.get('median_ratio', case.get('error'))} limit={limit}{delta} "
              f"[{'PASS' if case['passed'] else 'FAIL'}]", flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if all(c["passed"] for c in cases) else 1


if __name__ == "__main__":
    sys.exit(main())
