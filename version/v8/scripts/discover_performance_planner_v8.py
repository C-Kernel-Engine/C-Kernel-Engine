"""Offline performance planner inventory. Does not load the engine or run a probe."""
import argparse
import ast
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
DRIVER = "benchmarks/plan_q6_prefill.py"
GUIDE = "docs/site/q6-prefill-roofline.html"
POLICY = [
    "Advisory only. Preserve valid reductions and all exact and tolerance gates.",
    "Reproduce the first numerical divergence before tuning. A faster route cannot authorize different math.",
    "Profiles require matching affinity, workers, cache topology and build. Pin one CPU per core within one L3 domain.",
    "Warm and cold limits are hypotheses. Use hardware counters and full application timings before promotion.",
]
# Separate planner capabilities from adjacent tools. Presence is source evidence only.
ENTRIES = [
    ("precision", "planner", "benchmarks/plan_precision_sensitivity.py",
     'make performance-plan-precision PLAN_ARGS="--report build/deit/report.json --history"',
     "Rank DeiT, Qwen, Gemma and Nemotron precision probes. Compare native accuracy, arena bytes and latency.", "local SQLite ledger"),
    ("kernel-oracles", "related", "version/v8/scripts/xray_kernel_ledger_v8.py",
     "python3 version/v8/scripts/xray_kernel_ledger_v8.py --provider ssm_conv1d_backward_ref",
     "Inspect registered reductions, serial oracle results, target ISA and threads in the planner ledger.",
     "local SQLite ledger"),
    ("ledger", "planner", "version/v8/scripts/performance_ledger_v8.py",
     "make performance-ledger PLAN_QUERY=q8",
     "Search prior wins and rejected tiles before benchmarking. Use --history-only on vision, Q6 slabs and Q4 segments.",
     "docs/notes/artifacts/performance-ledger and local cache"),
    ("q6-slab", "planner", "benchmarks/plan_q6_slab.py",
     'taskset -c 2-7 make performance-plan-q6-slab PLAN_ARGS="--shape 128 2560 10496 --workers 6 --history-only"',
     "Check exact integer-slab Q6_K projection history before measuring four-row weight reuse.",
     "build/q6-slab.json"),
    ("vision-tiles", "planner", "benchmarks/plan_vision_tiles.py",
     'taskset -c 2-7 make performance-plan-vision-tiles PLAN_ARGS="--shape q8 512 1152 1152 --workers 6 --history-only"',
     "Compare exact FP16 and Q8 worker geometry and scheduling. Remove --history-only to rerun.",
     "build/vision-tiles.json"),
    ("q8-contract", "planner", "benchmarks/plan_q8_contract.py",
     "taskset -c 8-15 python benchmarks/plan_q8_contract.py --pair build/pair.so --wide build/wide.so --header build/q8.h",
     "Fit effective Q8 rates and validate predictions on separate projection shapes.",
     "build/q8.h"),
    ("runtime-qualification", "planner", "benchmarks/runtime_qualification.py",
     "python benchmarks/runtime_qualification.py",
     "Audit paired CPU measurements against both llama.cpp builds or PyTorch for training.",
     "stdout JSON"),
    ("runtime-workflow", "related", "benchmarks/check_runtime_workflow.py",
     "python benchmarks/check_runtime_workflow.py build/workloads.json",
     "Run trusted CLI, REPL, raw or harness adapters with an independent output fixture.",
     "SQLite runtime_trials_v1"),
    ("training-phases", "related", "benchmarks/bench_training_phases.py",
     "CK_NUM_THREADS=1 taskset -c 0 python benchmarks/bench_training_phases.py --library build/libckernel_engine.so",
     "Check RMSNorm forward and backward plus AdamW parameters and moments against PyTorch.",
     "SQLite runtime_trials_v1"),
    ("packed-q4", "planner", "benchmarks/plan_q4_prefill.py",
     'make performance-plan-q4 PLAN_ARGS="--workers 16 --iters 20 --header build/q4.h"',
     "Verify packed Q4_K geometry for Muse, Gemma, Qwen and Llama on VNNI.", "build/q4-plan.json"),
    ("q4-segments", "planner", "benchmarks/plan_q4_segments.py",
     'taskset -c 0-5 make performance-plan-q4-segments PLAN_ARGS="--rows 4 128 18 --shape 4096 4096 --workers 6"',
     "Include first-use packing, all rows and teardown. Compare CPU occupancy, pool time and exact outputs.",
     "build/q4-segments.json"),
    ("quantized-panels", "related", "benchmarks/gate_quantized_projections.py",
     "make gate-quantized-projections",
     "Check full-width decode and prefill panels with optional pinned latency baseline.",
     "build/quantized-projections.json"),
    ("engine-pair", "related", "benchmarks/replay_engine_pair.py",
     "python benchmarks/replay_engine_pair.py BUNDLE OLD/libckernel_engine.so NEW/libckernel_engine.so --output pair.json",
     "Check generated CPU prefill and forced decode logits before comparing phase medians.", "pair.json"),
    ("arm-q5", "planner", "benchmarks/plan_arm_q5.py",
     'make performance-plan-arm-q5 PLAN_ARGS="--iters 15"',
     "Compare Q5_K GEMV builds on Linux AArch64 dot-product CPUs. Pin each core class and cache domain. "
     "Require generic lane order, exact output bytes and a gain on fresh data.",
     "build/arm_q5_plan.json"),
    ("projections", "related", "benchmarks/sweep_projection_contracts.py",
     'make performance-plan-projections PLAN_ARGS="--iters 15"',
     "Check exact dyadic FP32, FP16, BF16, Q8_0, Q5_0, Q4_K, Q5_K and Q6_K products on CPU builds.",
     "build/projection_contracts.json"),
    ("lowbit-panels", "planner", "benchmarks/plan_lowbit_prefill.py",
     'make performance-plan-lowbit PLAN_ARGS="--iters 15"',
     "Verify IQ1 through IQ4 and Q2_K and Q3_K prefill across Muse, Gemma, Qwen and Llama.",
     "build/lowbit.json"),
    ("mixed-prefill", "planner", "benchmarks/plan_mixed_prefill.py",
     'make performance-plan-mixed PLAN_ARGS="--call-ir path/to/lowered_prefill_call.json --rows 128 --placement"',
     "Measure prepared Q5_K prefill geometry, parallel activation rows and Q4_K packed panels by CPU mask. "
     "Use --q4-x16 for AVX512 VNNI and --header on one placement for compiled replay.",
     "build/mixed_prefill.json"),
    ("placement", "planner", "benchmarks/plan_cpu_placement.py",
     'make performance-plan-placement PLAN_ARGS="--singles --iters 15"',
     "Measure CPU masks by core class and L3 domain on heterogeneous ARM or x86 Linux. "
     "Compare checksummed read rates and exact Q6 projection outputs before considering affinity.",
     "build/cpu_placement.json"),
    ("matched-gemv", "related", "benchmarks/bench_matched_gemv.cpp",
     "taskset -c 5 make performance-plan-gemv",
     "Choose an available CPU. Compare Q4_K, Q5_K, Q6_K, Q5_0 and Q8_0 against a built llama.cpp CPU oracle. "
     "Check activation bytes and output differences before comparing warm medians. Differences return nonzero.",
     "build/gemv.jsonl, build/gemv.sha256"),
    ("workflow-gate", "related", "version/v8/scripts/bringup_checklist_v8.py",
     'make bringup-checklist ACTION=workflow MODEL=qwen2 BRINGUP_ARGS="--workflow-bundle BUNDLE --workflow-ledger perf.sqlite3"',
     "Check long-context service performance and retain matched trials in SQLite.", "build/bringup-report.json"),
    ("repo-workflow", "related", "benchmarks/replay_repo_workflow.py",
     "python -m benchmarks.replay_repo_workflow BUNDLE --prompt 16384 --output-tokens 128 --out review.jsonl",
     "Measure repository scan, resident tool suffix, compaction and matched cold requests.", "review.jsonl"),
    ("provider-impact", "planner", "version/v8/scripts/xray_performance_attribution_v8.py",
     "python3 version/v8/scripts/xray_performance_attribution_v8.py --ck-profile trace.json --call-ir lowered_prefill_call.json --ck-wall-ms 100 --plan-speedup 2 --json-out impact.json",
     "Replace example wall time with the same serial invocation. Rank conditional gains per provider before geometry tuning.",
     "performance_plan.providers"),
    ("geometry", "planner", DRIVER,
     'taskset -c 0-7 make performance-plan-q6 PLAN_ARGS="--threads 8 --profile build/cpu.json --geometry --m 8 32 64 --n 1024 --k 5120 --iters 20"',
     "Rank M4 tiles, require byte parity and held-out timing gains, then compile and replay on fresh data.",
     "cases[].geometry, verified_header"),
    ("compare", "planner", DRIVER,
     'make performance-plan-q6 PLAN_ARGS="--threads 4 --m 4 63 64 --iters 20"',
     "Compare Q6_K x Q8_K prefill routes on Linux. Inspect geometry, actual tile, worker budget and row byte parity.",
     "build/q6_performance_plan.json"),
    ("calibrate", "planner", DRIVER,
     'taskset -c 0,2,4,6 make performance-plan-q6 PLAN_ARGS="--threads 4 --calibrate build/target.json"',
     "Replace example CPUs first. Measure cache and DRAM read rates plus a Q6 compute proxy. Save raw samples.",
     "build/target.json"),
    ("hierarchy", "planner", DRIVER,
     'taskset -c 0,2,4,6 make performance-plan-q6 PLAN_ARGS="--threads 4 --profile build/target.json --usable-cache 0.8"',
     "Reuse calibration on the same CPUs. Compare cold and warm L1/L2/L3 cache and DRAM roofline estimates.",
     "cases[].measurements.default.hierarchy"),
    ("lowered", "planner", DRIVER,
     'make performance-plan-q6 PLAN_ARGS="--from-lowered path/to/lowered_prefill_call.json --m 4 64"',
     "Read eligible static Q6 shapes from lowered IR. The benchmark uses synthetic tensors.",
     "lowered_sha256"),
    ("amdahl", "planner", DRIVER,
     'make performance-plan-q6 PLAN_ARGS="--share 0.25"',
     "Replace 0.25 with the measured critical-path wall-time fraction for the operation.",
     "cases[].measurements.*.conditional_application_speedup"),
    ("intellect4", "planner", "benchmarks/plan_intellect4.py",
     'make performance-plan-intellect4 PLAN_ARGS="--memory-gib 160 --reserve-gib 24 --bandwidth-gbs 60"',
     "Compare resident GGUF bytes and routed reads. Add --benchmark IQ2_XS for generated single-expert CPU timings.",
     "profiles, synthetic_single_expert"),
    ("dispatch-sweep", "related", "benchmarks/sweep_q6k_prefill_dispatch.py",
     "make test-q6k-prefill-dispatch-sweep-quick",
     "Characterize scheduling. A checksum cannot certify numerical parity.", "timings"),
    ("routing-exact", "related", "benchmarks/bench_q6k_prefill_tile.py",
     "make test-q6k-prefill-routing-exact",
     "Verify Q6 scheduling against the row reference. Preserve reduction order and independent arithmetic tests.", "row_exact"),
    ("xray", "related", "version/v8/scripts/xray_performance_attribution_v8.py",
     "python3 version/v8/scripts/xray_performance_attribution_v8.py --help",
     "Attribute generated call times with X-Ray. Use --require-parity with matching capture evidence.",
     "call timing report"),
    ("q6-xray", "related", "benchmarks/q6_xray_report.py",
     "python3 benchmarks/q6_xray_report.py capture --help",
     "Compare calibrated Q6 estimates with generated prefill calls. Use dashboard to compare hosts.",
     "cke.q6.xray.v1"),
    ("profiler", "related", "scripts/profile_v8_prefill_roofline.sh",
     "bash scripts/profile_v8_prefill_roofline.sh --help",
     "Inspect optional Intel Advisor and VTune workflows. Check tools and model artifacts separately.",
     "external profiler reports"),
]


def inventory(root=ROOT, query=""):
    makefile = (root / "Makefile").read_text()
    targets = set(re.findall(r"^([\w-]+):", makefile, re.MULTILINE))
    def options(source):
        if not source.is_file():
            return []
        return sorted({arg.value for call in ast.walk(ast.parse(source.read_text()))
                       if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "add_argument"
                       for arg in call.args if isinstance(arg, ast.Constant)
                       and isinstance(arg.value, str) and arg.value.startswith("--")})

    flags = options(root / DRIVER)
    entries = []
    for name, kind, path, command, summary, output in ENTRIES:
        target = re.search(r"\bmake ([\w-]+)", command)
        missing = []
        if not (root / path).is_file():
            missing.append(path)
        if target and target[1] not in targets:
            missing.append(target[1])
        if kind == "planner":
            available = flags if path == DRIVER else options(root / path)
            missing.extend(sorted(set(re.findall(r"--[\w-]+", command)) - set(available)))
        item = dict(id=name, kind=kind, path=path, command=command, summary=summary, output=output,
                    source_available=not missing, missing=missing)
        if all(term in json.dumps(item).casefold() for term in query.casefold().split()):
            entries.append(item)
    return dict(schema="cke.performance.discovery.v1", advisory_only=True,
                scope="Serial X-Ray provider impact, Q4_K and Q6_K x Q8_K prefill and INTELLECT-4 expert traffic. Source inventory only. No hardware or tool availability check.",
                guide=GUIDE, policy=POLICY, flags=flags, entries=entries,
                unavailable=["automatic compiler selection", "IR Visualizer import", "automatic PMU ingestion"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=os.getenv("PLAN_QUERY", ""))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = inventory(query=args.query)
    if args.json or os.getenv("PLAN_FORMAT") == "json":
        print(json.dumps(report, indent=2))
    else:
        print(report["scope"])
        print(*POLICY, sep="\n")
        for item in report["entries"]:
            print(f"\n{item['id']} [{item['kind']}]  {item['summary']}")
            print("  " + (item["command"] if item["source_available"] else "Missing " + ", ".join(item["missing"])))
            print("  Output  " + item["output"])
        print("\nGuide  " + GUIDE)
        print("Unavailable  " + ", ".join(report["unavailable"]))
        if not report["entries"]:
            print("No matching entries")
    return 0 if report["entries"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
