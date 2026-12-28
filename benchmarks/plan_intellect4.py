"""Plan residency and routed expert traffic. Optional synthetic CPU timings."""
import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

from version.v8.scripts.intellect4_preflight import FORMATS, expert_circuit, gguf, inventory
from version.v8.scripts.performance_planner_v8 import summarize
from version.v8.scripts.intellect4_performance import plan

def benchmark(triple, repetitions):
    """Time only the generated program. Reuse one synthetic expert across runs."""
    import numpy as np
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


    graph, config, schema = expert_circuit(triple)
    rng = np.random.default_rng(44)
    weights = {}
    for key, ((n, k), kind) in schema.items():
        name = kind.lower()
        size = gguf.ggml_row_bytes(FORMATS[name], 256)
        blocks = rng.integers(0, 256, (n*(k//256), size), dtype=np.uint8)
        if name == "iq1_m":
            blocks[:, 49::2] &= 15
            blocks[:, 49::2] |= np.array([0, 0, 32, 16], np.uint8)
        else:
            offset = {"q2_k": 80, "q3_k": 108}.get(name, 0)
            blocks[:, offset:offset+2] = [0, 18]
            if name in ("q2_k", "q4_k", "q5_k"):
                blocks[:, offset+2:offset+4] = [0, 12]
        weights[key] = blocks.ravel()
    with tempfile.TemporaryDirectory() as tmp:
        run, arena, view, _ = compile_checked_weight_graph(
            Path(tmp), graph, weights, schema, source_config=config)
        view("input")[:] = rng.standard_normal(4096)
        samples = []
        for _ in range(repetitions + 1):
            start = time.perf_counter_ns()
            status = run(arena, len(arena))
            samples.append((time.perf_counter_ns()-start)/1e6)
            if status or not np.isfinite(view("output")).all() or not np.any(view("output")):
                raise RuntimeError(f"invalid generated output for {triple}, status={status}")
        weight_bytes = sum(x.nbytes for x in weights.values())
        work = dict(ideal_bytes=weight_bytes, equivalent_ops=6*4096*2048, estimate_ms=None)
        return {"gate_up_down": triple, "weight_bytes": weight_bytes, **summarize(work, samples[1:])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-gib", type=float, default=160)
    parser.add_argument("--reserve-gib", type=float, default=24)
    parser.add_argument("--bandwidth-gbs", type=float, default=60)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--ledger", type=Path, help="Include recorded native request evidence (read-only)")
    parser.add_argument("--benchmark", choices=sorted(inventory()))
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("positive repetitions required")
    result = plan(args.memory_gib, args.reserve_gib, args.bandwidth_gbs, args.context)
    if args.ledger:
        from version.v8.scripts.intellect4_history import history
        result["native_requests"] = history(args.ledger)
    if args.benchmark:
        layers = inventory()[args.benchmark]
        result["synthetic_single_expert"] = {
            "platform": platform.platform(), "requested_threads": os.getenv("CK_NUM_THREADS", "auto"),
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "profile": args.benchmark, "shape": [1, 4096, 2048],
            "measurements": [dict(benchmark(t, args.repetitions), layers=layers.count(t))
                             for t in sorted(set(layers))]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
