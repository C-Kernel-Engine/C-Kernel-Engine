"""Run the same prefill and 8 decode steps as bench_muse_glimmer_llama.cpp."""

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from run_muse_glimmer_gguf_v8 import Decoder, bind_engine
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from performance_planner_v8 import gqa_ring_plan


def quality(scores, reference):
    """Apply the generated-session budget at every Muse prediction point."""
    if (scores.ndim != 2 or scores.shape != reference.shape or scores.shape[0] != 9
            or not scores.shape[1] or not np.isfinite(scores).all() or not np.isfinite(reference).all()):
        raise ValueError("invalid logits")
    norms = np.linalg.norm(reference.astype(np.float64), axis=1)
    if np.any(norms == 0):
        raise ValueError("zero reference norm")
    errors = np.linalg.norm(scores.astype(np.float64) - reference, axis=1) / norms
    matches = int(np.sum(scores.argmax(axis=1) == reference.argmax(axis=1)))
    return {"top1": matches, "relative_l2": errors.tolist(),
            "passed": matches == 9 and bool(np.all(errors <= .01))}


def main():
    import gguf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--reference", type=Path, help="stdout of bench_muse_glimmer_llama")
    parser.add_argument("--reference-engine", choices=("llama", "ik"), default="llama")
    parser.add_argument("--rollover-ids", type=Path, help="2304 whitespace-separated token IDs")
    parser.add_argument("--library", type=Path, default=ROOT / "build/libckernel_engine.so")
    parser.add_argument("--trials", type=int, help="measured requests after one warmup")
    parser.add_argument("--reference-logits", type=Path, help="CK_MUSE_LOGITS warmup dump")
    parser.add_argument("--require-quality", action="store_true",
                        help="require repeatable logits, identical tokens and <=1%% relative L2")
    args = parser.parse_args()
    if args.require_quality and not (args.reference and args.reference_logits):
        parser.error("--require-quality needs --reference and --reference-logits")
    trials = args.trials if args.trials is not None else (1 if args.rollover_ids else 5)
    if trials < 1:
        parser.error("expected positive trials")
    lib = bind_engine(args.library.resolve())
    reader = gguf.GGUFReader(args.model)
    results = []
    prompt = [200000, *range(951, 982)]
    if args.rollover_ids:
        prompt = list(map(int, args.rollover_ids.read_text().split()))
        if len(prompt) != 2304 or any(not 0 <= token < 202048 for token in prompt):
            parser.error("expected exactly 2304 valid token IDs")
    for rep in range(trials + 1):
        outputs = []
        decoder = Decoder(reader, lib, 2560 if args.rollover_ids else 512)
        start = time.perf_counter()
        offset = 0
        while offset + 256 < len(prompt):
            decoder.step(prompt[offset:offset+256], logits=False)
            offset += 256
        outputs.append(decoder.step(prompt[offset:]))
        ids = [int(np.argmax(outputs[-1]))]
        mid = time.perf_counter()
        for _ in range(8):
            outputs.append(decoder.step(ids[-1:]))
            ids.append(int(np.argmax(outputs[-1])))
        end = time.perf_counter()
        results.append({"ids": ids, "pp": len(prompt) / (mid - start), "tg": 8 / (end - mid)})
        scores = np.stack(outputs)
        results[-1]["sha256"] = hashlib.sha256(scores).hexdigest()
        if args.reference_logits and rep == 0:
            data = args.reference_logits.read_bytes()
            if len(data) != scores.size * 4:
                raise ValueError("expected nine FP32 reference vectors")
            comparison = quality(scores, np.frombuffer(data, dtype=np.float32).reshape(scores.shape))
    report = {"cke": results}
    if args.reference:
        ref = []
        for line in args.reference.read_text().splitlines():
            fields = line.split()
            if len(fields) != 13 or fields[9::2] != ["pp", "tg"]:
                raise ValueError("invalid reference result")
            ref.append(
                {"ids": list(map(int, fields[:9])), "pp": float(fields[10]), "tg": float(fields[12])}
            )
        if len(ref) != len(results):
            raise ValueError(f"expected {len(results)} reference runs")
        if any(not np.isfinite(r[k]) or r[k] <= 0 for r in ref for k in ("pp", "tg")):
            raise ValueError("invalid reference throughput")
        report[args.reference_engine] = ref
    for name, runs in list(report.items()):
        report[name + "_warm_median"] = {
            key: statistics.median(r[key] for r in runs[1:]) for key in ("pp", "tg")
        }
        report[name + "_warm_median"]["request_seconds"] = statistics.median(
            len(prompt) / r["pp"] + 8 / r["tg"] for r in runs[1:]
        )
    report["repeatable"] = len({r["sha256"] for r in results}) == 1
    if args.reference_logits:
        report["warmup_quality"] = comparison
    if args.rollover_ids:
        report["attention_plan"] = {
            name: [gqa_ring_plan(256, 32, 2, 128, pos, capacity)
                   for pos in range(0, len(prompt), 256)]
            for name, capacity in (("sliding", 2048), ("global", 2560))
        }
    print(json.dumps(report, indent=2))
    if args.require_quality and not (comparison["passed"] and report["repeatable"]):
        raise SystemExit("logit quality or repeatability gate failed")
    if args.reference and any(a["ids"] != b["ids"] for a, b in zip(results, ref)):
        raise SystemExit("greedy token mismatch")


if __name__ == "__main__":
    main()
