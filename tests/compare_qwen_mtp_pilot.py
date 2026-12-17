"""Compare proposals on identical, held-out teacher histories, excluding target runtime."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tests.capture_qwen_mtp_teacher import digest
from tests.train_qwen_mtp_pilot import load
from version.v8.scripts.qwen35_nextn_v8 import NextNSession


def lookup(history):
    for length in range(min(4, len(history) - 1), 0, -1):
        for end in range(len(history) - 1, length - 1, -1):
            if history[end - length : end] == history[-length:]:
                return history[end]
    return None


def main():
    import torch
    from safetensors.torch import load_file

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "companion", "teacher", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    meta, table, requests = load(args.teacher)
    del table
    if (
        digest(args.config) != meta["hashes"]["config.json"]
        or digest(args.companion) != meta["draft_sha256"]
    ):
        raise ValueError("teacher and publisher draft mismatch")
    config = json.loads(args.config.read_text())["text_config"]
    tensors = {
        k: v.view(torch.uint16).numpy() for k, v in load_file(args.companion).items()
    }
    bits = np.load(args.teacher / "table.npy", mmap_mode="r")
    results = []
    args.out.mkdir(parents=True)
    for r, a, (hidden, tokens, labels) in requests:
        if r["split"] != "test":
            continue
        start = r["prompt_len"]
        session = NextNSession(
            args.out / r["group"], config, tensors, bits, len(a["ids"]), 1
        )
        for token, h in zip(a["ids"][1:start], a["prefix"], strict=True):
            session.advance(int(token), h)
        elapsed = []
        proposals = []
        lookups = []
        for i, (token, h) in enumerate(zip(tokens, hidden, strict=True)):
            lookups.append(lookup(a["ids"][: start + i + 1].tolist()))
            before = perf_counter()
            proposals.append(session.advance(int(token), h))
            elapsed.append(perf_counter() - before)
        item = {
            "group": r["group"],
            "labels": labels.tolist(),
            "publisher": proposals,
            "lookup": lookups,
            "proposal_s": elapsed,
        }
        results.append(item)
        print(item, flush=True)
        del session
    (args.out / "baseline.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
