"""Run the same prefill and 8 decode steps as bench_muse_glimmer_llama.cpp."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from run_muse_glimmer_gguf_v8 import Decoder, bind_engine
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from performance_planner_v8 import gqa_ring_plan
import runtime_ledger as ledger


def record(results, references, model, prompt, database):
    report = {"cke": results}
    engines = {"cke": results}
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
        files[name] = ledger.fingerprint(path)
        engines[name] = rows
        report["llama" if name == "llama.cpp" else name] = rows
    match = all(row["ids"] == results[0]["ids"] for runs in engines.values() for row in runs)
    ctx = dict(ledger.host(), model=ledger.fingerprint(model), prompt=prompt,
               engine=ledger.fingerprint(ROOT / "build/libckernel_engine.so"),
               references=files, protocol="separate process series, greedy top one")
    ctx.update(cache_type={"cke": "f32", "llama.cpp": "f32", "ik_llama.cpp": "f16"},
               greedy_match=match)
    identifiers = {}
    for phase, tokens in (("pp", len(prompt)), ("tg", 8)):
        times = {name: [tokens/r[phase] for r in runs[1:]] for name, runs in engines.items()}
        identifiers[phase] = ledger.save("muse-glimmer-1.5", phase, ctx, times, engines,
                                        verified=False, path=database)
    return report, identifiers, match


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--reference", type=Path, help="stdout of bench_muse_glimmer_llama")
    parser.add_argument("--ik-reference", type=Path, help="stdout from the CK_MUSE_IK build")
    parser.add_argument("--database", type=Path, default=ledger.database())
    parser.add_argument("--rollover-ids", type=Path, help="2304 whitespace-separated token IDs")
    args = parser.parse_args()
    lib = bind_engine(ROOT / "build/libckernel_engine.so")
    reader = gguf.GGUFReader(args.model)
    results = []
    prompt = [200000, *range(951, 982)]
    if args.rollover_ids:
        prompt = list(map(int, args.rollover_ids.read_text().split()))
        if len(prompt) != 2304 or any(not 0 <= token < 202048 for token in prompt):
            parser.error("expected exactly 2304 valid token IDs")
    for _ in range(2 if args.rollover_ids else 6):
        decoder = Decoder(reader, lib, 2560 if args.rollover_ids else 512)
        start = time.perf_counter()
        offset = 0
        while offset + 256 < len(prompt):
            decoder.step(prompt[offset:offset+256], logits=False)
            offset += 256
        ids = [int(np.argmax(decoder.step(prompt[offset:])))]
        mid = time.perf_counter()
        for _ in range(8):
            ids.append(int(np.argmax(decoder.step(ids[-1:]))))
        end = time.perf_counter()
        results.append({"ids": ids, "pp": len(prompt) / (mid - start), "tg": 8 / (end - mid)})
    report, keys, match = record(results, {"llama.cpp": args.reference, "ik_llama.cpp": args.ik_reference},
                                 args.model, prompt, args.database)
    for name, runs in list(report.items()):
        report[name + "_warm_median"] = {
            key: statistics.median(r[key] for r in runs[1:]) for key in ("pp", "tg")
        }
    if args.rollover_ids:
        report["attention_plan"] = {
            name: [gqa_ring_plan(256, 32, 2, 128, pos, capacity)
                   for pos in range(0, len(prompt), 256)]
            for name, capacity in (("sliding", 2048), ("global", 2560))
        }
    report.update(trials=keys, greedy_match=match)
    print(json.dumps(report, indent=2))
    if not match:
        raise SystemExit("greedy token mismatch")


if __name__ == "__main__":
    main()
