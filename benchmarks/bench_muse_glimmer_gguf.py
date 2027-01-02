"""Run the same prefill and 8 decode steps as bench_muse_glimmer_llama.cpp."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from native_feedback import GreedyTrace
from run_muse_glimmer_gguf_v8 import Decoder, bind_engine
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from performance_planner_v8 import gqa_ring_plan
import runtime_ledger as ledger


def record(results, references, model, prompt, database, *,
           library=ROOT / "build/libckernel_engine.so", match_q4=False, history=None, numeric=None, baseline=None):
    report = {"cke": results}
    engines = {"cke": results}
    if baseline:
        engines["default"] = baseline
    files = {}
    for name, path in references.items():
        if path is None:
            continue
        rows = []
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) != 13 or fields[9::2] != ["pp", "tg"]:
                raise ValueError("invalid reference result")
            rows.append(dict(ids=list(map(int, fields[:9])), pp=float(fields[10]), tg=float(fields[12])))
        if len(rows) != len(results):
            raise ValueError(f"expected {len(results)} reference runs")
        if any(not np.isfinite(r[k]) or r[k] <= 0 for r in rows for k in ("pp", "tg")):
            raise ValueError("invalid reference throughput")
        files[name] = ledger.fingerprint(path)
        engines[name] = rows
        report["llama" if name == "llama.cpp" else name] = rows
    match = all(row["ids"] == results[0]["ids"] for runs in engines.values() for row in runs)
    ctx = dict(ledger.host(), model=ledger.fingerprint(model), prompt=prompt,
               engine=ledger.fingerprint(library), match_q4=match_q4,
               references=files, history=history, numerical=numeric,
               x8_tail=os.getenv("CK_EXPERIMENTAL_Q4_X8_TAIL_REUSE"),
               x8_decode=os.getenv("CK_EXPERIMENTAL_Q4_X8_DECODE_REUSE"),
               transient_tail=os.getenv("CK_EXPERIMENTAL_TRANSIENT_Q4_TAIL"),
               protocol="fixed history" if history else "separate process series, greedy top one")
    ctx.update(paired=bool(baseline), cache_type={"cke": "f32", "llama.cpp": "f32", "ik_llama.cpp": "f16"},
               top1_match=match, greedy_match=match and (
                   history is None or results[0]["ids"][:8] == history))
    identifiers = {}
    for phase, tokens in (("pp", len(prompt)), ("tg", 8)):
        times = {name: [tokens/r[phase] for r in runs[1:]] for name, runs in engines.items()}
        identifiers[phase] = ledger.save("muse-glimmer-1.5", phase, ctx, times, engines,
                                        verified=False, path=database)
    return report, identifiers, match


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


def scheduler_counts():
    """Read Linux thread CPU time and runnable delay outside the timed region."""
    try:
        return {p.name: tuple(map(int, (p / "schedstat").read_text().split()[:2]))
                for p in Path("/proc/self/task").iterdir()}
    except (OSError, ValueError):
        return None


def main():
    import gguf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--reference", type=Path, help="stdout of bench_muse_glimmer_llama")
    parser.add_argument("--ik-reference", type=Path, help="stdout from the IK build")
    parser.add_argument("--database", type=Path, default=ledger.database())
    parser.add_argument("--reference-engine", choices=("llama", "ik"), default="llama")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt-ids", type=Path, help="1 to 11000 prompt IDs")
    parser.add_argument("--fixed-history", action="store_true",
                        help="last eight IDs in --prompt-ids are forced decode inputs")
    prompts.add_argument("--rollover-ids", type=Path, help="2304 whitespace-separated token IDs")
    parser.add_argument("--match-q4", action="store_true", help="experimental Q4_K flash numerical replay")
    parser.add_argument("--pair-default", action="store_true",
                        help="alternate --match-q4 and the default decoder in one resident process")
    parser.add_argument("--library", type=Path, default=ROOT / "build/libckernel_engine.so")
    parser.add_argument("--trials", type=int, help="measured requests after one warmup")
    parser.add_argument("--ik-logits", type=Path, help="additional IK warmup vectors for the joint gate")
    parser.add_argument("--reference-logits", type=Path, help="CK_MUSE_LOGITS warmup dump")
    parser.add_argument("--require-quality", action="store_true",
                        help="require repeatable logits, identical tokens and <=1%% relative L2")
    args = parser.parse_args()
    if args.pair_default and not args.match_q4:
        parser.error("--pair-default requires --match-q4")
    if args.fixed_history and not args.prompt_ids:
        parser.error("--fixed-history needs --prompt-ids")
    if args.ik_logits and not (args.ik_reference and args.reference_logits):
        parser.error("--ik-logits requires --ik-reference and --reference-logits")
    if args.reference_engine == "ik" and args.ik_reference:
        parser.error("ambiguous IK references")
    if args.require_quality and args.ik_reference and not args.ik_logits:
        parser.error("--require-quality with --ik-reference needs --ik-logits")
    if args.require_quality and not (args.reference and args.reference_logits):
        parser.error("--require-quality needs --reference and --reference-logits")
    trials = args.trials if args.trials is not None else (1 if args.rollover_ids or args.prompt_ids else 5)
    if trials < 1:
        parser.error("expected positive trials")
    lib = bind_engine(args.library.resolve())
    sampler = ct.CDLL(str(ROOT / "build/libck_session_v8.so"))
    reader = gguf.GGUFReader(args.model)
    results = []
    prompt = [200000, *range(951, 982)]
    history = None
    source = args.rollover_ids or args.prompt_ids
    if source:
        prompt = list(map(int, source.read_text().split()))
        if any(not 0 <= token < 202048 for token in prompt):
            parser.error("invalid token ID")
        if args.rollover_ids and len(prompt) != 2304:
            parser.error("expected exactly 2304 valid token IDs")
        if args.fixed_history:
            prompt, history = prompt[:-8], prompt[-8:]
        if not 1 <= len(prompt) <= 11000:
            parser.error("expected 1 to 11000 prompt tokens")
    capacity = max(512, (len(prompt) + 8 + 255) // 256 * 256)

    def request(match_q4):
        outputs = []
        decoder = Decoder(reader, lib, capacity, match_q4=match_q4)
        before = scheduler_counts() if args.pair_default else None
        start = time.perf_counter()
        offset = 0
        while offset + 256 < len(prompt):
            decoder.step(prompt[offset:offset+256], logits=False)
            offset += 256
        outputs.append(decoder.step(prompt[offset:]))
        mid = None

        def decode(token):
            nonlocal mid
            if mid is None:
                mid = time.perf_counter()
            step = len(outputs) - 1
            outputs.append(decoder.step([history[step] if history else token]))
            return outputs[-1]

        trace = GreedyTrace(sampler, 9)
        scores = outputs[0]
        while (token := trace.advance(scores)) is not None:
            scores = decode(token)
        ids = trace.result()
        end = time.perf_counter()
        after = scheduler_counts() if args.pair_default else None
        scores = np.stack(outputs)
        row = {"ids": ids, "pp": len(prompt) / (mid - start), "tg": 8 / (end - mid),
               "sha256": hashlib.sha256(scores).hexdigest()}
        if before and after and before.keys() == after.keys():
            cpu, wait = (sum(after[t][i] - before[t][i] for t in before) for i in (0, 1))
            if cpu > 0 and wait >= 0:
                row["wait_share"] = wait / (cpu + wait)
        return row, scores

    comparisons = {}
    baseline = []
    for rep in range(trials + 1):
        order = (True, False) if rep % 2 == 0 else (False, True)
        for match in (order if args.pair_default else (args.match_q4,)):
            row, scores = request(match)
            if match != args.match_q4:
                baseline.append(row)
                continue
            results.append(row)
            if rep == 0:
                for engine, path in [(args.reference_engine, args.reference_logits), ("ik", args.ik_logits)]:
                    if path is None:
                        continue
                    data = path.read_bytes()
                    if len(data) != scores.size * 4:
                        raise ValueError("expected nine FP32 reference vectors")
                    ref = np.frombuffer(data, dtype=np.float32).reshape(scores.shape)
                    comparisons[engine] = dict(quality(scores, ref),
                                               sha256=hashlib.sha256(data).hexdigest())
    refs = {"llama.cpp": args.reference, "ik_llama.cpp": args.ik_reference}
    if args.reference_engine == "ik":
        refs = {"ik_llama.cpp": args.reference}
    report, keys, match = record(results, refs, args.model, prompt, args.database,
                                 library=args.library, match_q4=args.match_q4, history=history,
                                 numeric=comparisons, baseline=baseline)
    if args.reference_engine == "ik" and args.reference:
        report["ik"] = report.pop("ik_llama.cpp")
    if baseline:
        report["default"] = baseline
    for name, runs in list(report.items()):
        report[name + "_warm_median"] = {
            key: statistics.median(r[key] for r in runs[1:]) for key in ("pp", "tg")
        }
        report[name + "_warm_median"]["request_seconds"] = statistics.median(
            len(prompt) / r["pp"] + 8 / r["tg"] for r in runs[1:]
        )
    if baseline:
        report["default_repeatable"] = len({r["sha256"] for r in baseline}) == 1
        report["paired_ids_match"] = all(a["ids"] == b["ids"] for a, b in zip(results, baseline))
    report["match_q4"] = args.match_q4
    report["repeatable"] = len({r["sha256"] for r in results}) == 1
    if args.reference_logits:
        report["warmup_quality"] = comparisons[args.reference_engine]
        report["quality_by_engine"] = comparisons
    passed = match and report["repeatable"] and all(v["passed"] for v in comparisons.values())
    report["joint_quality"] = passed and set(comparisons) == {"llama", "ik"}
    if args.rollover_ids:
        report["attention_plan"] = {
            name: [gqa_ring_plan(256, 32, 2, 128, pos, capacity)
                   for pos in range(0, len(prompt), 256)]
            for name, capacity in (("sliding", 2048), ("global", 2560))
        }
    report.update(trials=keys, top1_match=match, prompt_tokens=len(prompt), fixed_history=history)
    if history:
        report["greedy_history"] = all(row["ids"][:8] == history for row in results)
    else:
        report["greedy_match"] = match
    print(json.dumps(report, indent=2))
    if args.require_quality and baseline and not (report["paired_ids_match"] and report["default_repeatable"]):
        raise SystemExit("paired baseline mismatch")
    if args.require_quality and not passed:
        raise SystemExit("logit quality or repeatability gate failed")
    if not match:
        raise SystemExit("top-one token mismatch")


if __name__ == "__main__":
    main()
