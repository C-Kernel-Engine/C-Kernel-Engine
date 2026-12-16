"""Offline paired evaluation of residual adapters on frozen NextN output states."""

import argparse
import json
from pathlib import Path

import numpy as np

from tests.capture_qwen_mtp_teacher import agreement, digest
from tests.mtp_domain_prompts import PROMPTS
from tests.mtp_training_fixture import DraftHead, Trainer, initialize
from tests.train_qwen_mtp_pilot import load
from version.v8.scripts.qwen35_nextn_v8 import NextNSession


def publisher(folder, config, tensors, bits, a):
    """Only the verified prefix and current token enter the draft."""
    ids = a["ids"]
    start = len(a["prefix"]) + 1
    session = NextNSession(folder, config, tensors, bits, len(ids), 1)
    for token, h in zip(ids[1:start], a["prefix"], strict=True):
        session.advance(int(token), h)
    states, proposals = [], []
    for token, h in zip(ids[start:-1], a["hidden"][:-1], strict=True):
        proposals.append(session.advance(int(token), h))
        states.append(session.view("draft_hidden")[0].copy())
    return np.stack(states), np.array(proposals, np.int32)


def teacher_disputes(requests):
    disputes = {}
    for r, a, _ in requests:
        if "divergence" in r:
            detail = r["divergence"]
            n = agreement(detail["cached"], detail["full"])
            if (
                r["split"] != "test"
                or n != detail["index"]
                or n == len(detail["full"])
                or n < 2
                or a["replay"].tolist() != detail["cached"][:n]
            ):
                raise ValueError("invalid teacher divergence boundary")
            disputes[r["group"]] = detail
    return disputes


def selections(records):
    train = [key for key, row in records.items() if row["split"] == "train"]
    arms = {
        "code": [key for key in train if key.startswith("code_")],
        "mixed": [key for key in train if key.endswith("_0")],
    }
    if len(train) != 9 or any(len(keys) != 5 for keys in arms.values()):
        raise ValueError("incomplete training split")
    lengths = {len(records[key]["labels"]) for key in train}
    if len(lengths) != 1 or min(lengths) < 1:
        raise ValueError("unequal training budgets")
    return arms


def summarize(traces):
    totals = {}
    for key, trace in traces.items():
        if trace["split"] != "test":
            continue
        domain = key.split("_")[0]
        row = totals.setdefault(domain, {"prompts": 0, "positions": 0})
        row["prompts"] += 1
        labels = trace["labels"]
        row["positions"] += len(labels)
        for arm in ("publisher", "code", "mixed"):
            for field in (
                [arm] if arm == "publisher" else [arm, arm + "_gained", arm + "_lost"]
            ):
                row.setdefault(field, 0)
            for base, proposal, label in zip(
                trace["publisher"], trace[arm], labels, strict=True
            ):
                hit = proposal == label
                row[arm] += hit
                if hit != (base == label):
                    row[arm + ("_gained" if hit else "_lost")] += 1
    return totals


def experiment(records, table, out, engine, steps):
    """Fit a bottleneck correction immediately before the frozen vocabulary table."""
    arms = selections(records)
    width = table.shape[1]
    weights = initialize(width, 32, 42)
    weights["up.weight"].fill(0)
    traces = {
        key: {
            "split": r["split"],
            "labels": r["labels"].tolist(),
            "publisher": r["proposals"].tolist(),
        }
        for key, r in records.items()
    }
    runs = {}
    for name, keys in arms.items():
        features, tokens, labels = [
            np.concatenate([records[k][field] for k in keys])
            for field in ("states", "tokens", "labels")
        ]
        trainer = Trainer(out / name / "train", len(tokens), table, weights, engine)
        try:
            losses = [
                trainer.train_step(features, tokens, labels, 0.001)
                for _ in range(steps)
            ]
            learned = trainer.snapshot()  # checks the frozen projection
        finally:
            trainer.close()
        path = out / name / "adapter.npz"
        np.savez(path, **learned)
        runs[name] = {
            "training": keys,
            "rows": len(tokens),
            "losses": losses,
            "sha256": digest(path),
        }
        print(name, runs[name], flush=True)

    # Use identical generated projection kernels for the control and both adapters.
    for arm in ("identity", *arms):
        params = weights
        if arm != "identity":
            with np.load(out / arm / "adapter.npz") as saved:
                params = dict(saved)
        heads = {}
        for key, row in records.items():
            n = len(row["tokens"])
            if n not in heads:
                heads[n] = DraftHead(out / arm / str(n), n, table, params, engine)
            logits = heads[n].predict(row["states"], row["tokens"])
            ids = logits.argmax(1).tolist()
            if arm == "identity":
                if ids != traces[key]["publisher"]:
                    raise ValueError(f"zero adapter changed publisher IDs for {key}")
            else:
                traces[key][arm] = ids
    return {
        "scope": "teacher_forced_one_step",
        "rank": 32,
        "seed": 42,
        "lr": 0.001,
        "runs": runs,
        "requests": traces,
        "held_out": summarize(traces),
    }


def main():
    import torch
    from safetensors.torch import load_file

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "config", "companion", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--engine", type=Path, default=Path("build/libckernel_engine.so")
    )
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100:
        parser.error("expected 1 to 100 updates")
    meta, table, requests = load(args.teacher, prompts=PROMPTS)
    disputes = teacher_disputes(requests)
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
    args.out.mkdir(parents=True)
    records = {}
    for r, a, (_, tokens, labels) in requests:
        key = r["group"]
        states, proposals = publisher(args.out / key, config, tensors, bits, a)
        records[key] = {
            "split": r["split"],
            "tokens": tokens,
            "labels": labels,
            "states": states,
            "proposals": proposals,
        }
        print(key, int((proposals == labels).sum()), len(labels), flush=True)
    report = experiment(records, table, args.out, args.engine, args.steps)
    report.update(
        teacher_disputes=disputes,
        teacher_sha256=digest(args.teacher / "manifest.json"),
        companion_sha256=meta["draft_sha256"],
        engine_sha256=digest(args.engine),
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["held_out"])


if __name__ == "__main__":
    main()
