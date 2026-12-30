"""Run the same prefill and 8 decode steps as bench_muse_glimmer_llama.cpp."""

import argparse
import ctypes as ct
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
from native_feedback import greedy_replay
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from performance_planner_v8 import gqa_ring_plan
import runtime_ledger as ledger


def record(results, references, model, prompt, database, *,
           library=None, baseline=None, match_q4=False, quality_result=None, primary="llama.cpp"):
    report = {"cke": results}
    engines = {"cke": results}
    if baseline:
        report["default"] = baseline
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
        label = "llama" if name == "llama.cpp" else ("ik" if primary == "ik_llama.cpp" else name)
        report[label] = rows
    match = all(row["ids"] == results[0]["ids"] for engine, runs in engines.items()
                if engine != "default" for row in runs)
    ctx = dict(ledger.host(), model=ledger.fingerprint(model), prompt=prompt,
               engine=ledger.fingerprint(library or ROOT / "build/libckernel_engine.so"),
               references=files, protocol="separate process series, greedy top one")
    ctx.update(cache_type={"cke": "f32", "llama.cpp": "f32", "ik_llama.cpp": "f16"},
               greedy_match=match)
    ctx.update(match_q4=match_q4, paired=bool(baseline))
    if quality_result is not None:
        ctx.update(logit_reference=primary, warmup_quality=quality_result)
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
    parser.add_argument("--reference-engine", choices=("llama", "ik"), default="llama")
    parser.add_argument("--ik-reference", type=Path, help="stdout from the CK_MUSE_IK build")
    parser.add_argument("--database", type=Path, default=ledger.database())
    parser.add_argument("--rollover-ids", type=Path, help="2304 whitespace-separated token IDs")
    parser.add_argument("--match-q4", action="store_true", help="short Q4_K flash numerical replay")
    parser.add_argument("--pair-default", action="store_true",
                        help="alternate --match-q4 and the default decoder in one resident process")
    parser.add_argument("--library", type=Path, default=ROOT / "build/libckernel_engine.so")
    parser.add_argument("--trials", type=int, help="measured requests after one warmup")
    parser.add_argument("--reference-logits", type=Path, help="CK_MUSE_LOGITS warmup dump")
    parser.add_argument("--require-quality", action="store_true",
                        help="require repeatable logits, identical tokens and <=1%% relative L2")
    args = parser.parse_args()
    if args.ik_reference and args.reference_engine == "ik":
        parser.error("use either --ik-reference or --reference-engine ik")
    if args.pair_default and not args.match_q4:
        parser.error("--pair-default requires --match-q4")
    if args.match_q4 and args.rollover_ids:
        parser.error("--match-q4 is limited to short prompts")
    if args.require_quality and not (args.reference and args.reference_logits):
        parser.error("--require-quality needs --reference and --reference-logits")
    trials = args.trials if args.trials is not None else (1 if args.rollover_ids else 5)
    if trials < 1:
        parser.error("expected positive trials")
    lib = bind_engine(args.library.resolve())
    sampler = ct.CDLL(str(ROOT / "build/libck_session_v8.so"))
    reader = gguf.GGUFReader(args.model)
    results = []
    prompt = [200000, *range(951, 982)]
    if args.rollover_ids:
        prompt = list(map(int, args.rollover_ids.read_text().split()))
        if len(prompt) != 2304 or any(not 0 <= token < 202048 for token in prompt):
            parser.error("expected exactly 2304 valid token IDs")

    def request(match_q4):
        outputs = []
        decoder = Decoder(reader, lib, 2560 if args.rollover_ids else 512, match_q4=match_q4)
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
            outputs.append(decoder.step([token]))
            return outputs[-1]

        ids = greedy_replay(sampler, outputs[0], 9, decode)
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

    baseline = []
    for rep in range(trials + 1):
        order = (True, False) if rep % 2 == 0 else (False, True)
        for match in (order if args.pair_default else (args.match_q4,)):
            row, scores = request(match)
            if match != args.match_q4:
                baseline.append(row)
                continue
            results.append(row)
            if args.reference_logits and rep == 0:
                data = args.reference_logits.read_bytes()
                if len(data) != scores.size * 4:
                    raise ValueError("expected nine FP32 reference vectors")
                comparison = quality(scores, np.frombuffer(data, dtype=np.float32).reshape(scores.shape))
    primary = "llama.cpp" if args.reference_engine == "llama" else "ik_llama.cpp"
    references = {primary: args.reference}
    if args.ik_reference:
        references["ik_llama.cpp"] = args.ik_reference
    report, keys, greedy_match = record(
        results, references, args.model, prompt, args.database, library=args.library,
        baseline=baseline, match_q4=args.match_q4, primary=primary,
        quality_result=comparison if args.reference_logits else None,
    )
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
        report["warmup_quality"] = comparison
    if args.rollover_ids:
        report["attention_plan"] = {
            name: [gqa_ring_plan(256, 32, 2, 128, pos, capacity)
                   for pos in range(0, len(prompt), 256)]
            for name, capacity in (("sliding", 2048), ("global", 2560))
        }
    report.update(trials=keys, greedy_match=greedy_match)
    print(json.dumps(report, indent=2))
    if args.require_quality and baseline and not (report["paired_ids_match"] and report["default_repeatable"]):
        raise SystemExit("paired baseline mismatch")
    if args.require_quality and not (comparison["passed"] and report["repeatable"]):
        raise SystemExit("logit quality or repeatability gate failed")
    if not greedy_match:
        raise SystemExit("greedy token mismatch")


if __name__ == "__main__":
    main()
