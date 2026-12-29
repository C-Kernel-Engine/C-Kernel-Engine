"""Replay the baseline offline and optionally compare cached continuation with prefill."""

import argparse
import ctypes
import json
import os
from pathlib import Path

import torch
from tokenizers import Tokenizer

from compare import read
from fp8_reference import Checkpoint, dense, step


def replay():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--continue-greedy",
        action="store_true",
        help="allow fetching additional weights for one more greedy token",
    )
    args = parser.parse_args()
    os.environ["LING_OFFLINE"] = "1"
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0))))
    cp = Checkpoint()
    cfg = json.loads(Path("config.json").read_text())
    lib = ctypes.CDLL("./providers.so")
    tokens, layers, expected = read("fp8")
    states = [{} for _ in range(72)]

    def forward(ids, cache, label):
        records = []

        def log(row):
            records.append(row)
            print(label, row["layer"], row["seconds"], flush=True)

        logits = step(cp, lib, cfg, cache, ids, dense, log)
        if not logits.isfinite().all():
            raise ValueError(label)
        return logits, records

    actual, rows = forward(tokens, states, "offline")
    torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)
    if [r["ids"] for r in rows] != [r["ids"] for r in layers]:
        raise ValueError("offline routing changed")
    print("Offline replay matched all logits and routes.", flush=True)
    if not args.continue_greedy:
        return
    first = actual.argmax().item()
    os.environ["LING_OFFLINE"] = "0"
    cached, rows = forward([first], states, "cached")
    cached.numpy().tofile("continuation.f32")
    os.environ["LING_OFFLINE"] = "1"
    prefill, batch = forward(tokens + [first], [{} for _ in range(72)], "prefill")
    mismatch = [
        i
        for i, (r, b) in enumerate(zip(rows, batch, strict=True))
        if set(r["ids"][-1] if r["ids"] else [])
        != set(b["ids"][-1] if b["ids"] else [])
    ]
    rel = (cached - prefill).norm() / prefill.norm()
    ids = tokens + [first, cached.argmax().item()]
    print(
        json.dumps(
            {
                "ids": ids,
                "text": Tokenizer.from_file("tokenizer.json").decode(ids),
                "route_differences": mismatch,
                "logit_relative_l2": rel.item(),
                "max_absolute": (cached - prefill).abs().max().item(),
            }
        )
    )
    if mismatch or rel > 1e-4 or cached.argmax() != prefill.argmax():
        raise ValueError("continuation mismatch")


if __name__ == "__main__":
    replay()
