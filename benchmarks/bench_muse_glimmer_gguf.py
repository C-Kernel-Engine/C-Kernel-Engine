"""Run the same 32-token prefill and 8 decode steps as bench_muse_glimmer_llama.cpp."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from run_muse_glimmer_gguf_v8 import Decoder, bind_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--reference", type=Path, help="stdout of bench_muse_glimmer_llama")
    args = parser.parse_args()
    lib = bind_engine(ROOT / "build/libckernel_engine.so")
    reader = gguf.GGUFReader(args.model)
    results = []
    prompt = [200000, *range(951, 982)]
    for _ in range(6):
        decoder = Decoder(reader, lib, 512)
        start = time.perf_counter()
        ids = [int(np.argmax(decoder.step(prompt)))]
        mid = time.perf_counter()
        for _ in range(8):
            ids.append(int(np.argmax(decoder.step(ids[-1:]))))
        end = time.perf_counter()
        results.append({"ids": ids, "pp": 32 / (mid - start), "tg": 8 / (end - mid)})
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
            raise ValueError("expected six reference runs")
        report["llama"] = ref
    for name, runs in list(report.items()):
        report[name + "_warm_median"] = {
            key: statistics.median(r[key] for r in runs[1:]) for key in ("pp", "tg")
        }
    print(json.dumps(report, indent=2))
    if args.reference and any(a["ids"] != b["ids"] for a, b in zip(results, ref)):
        raise SystemExit("greedy token mismatch")


if __name__ == "__main__":
    main()
