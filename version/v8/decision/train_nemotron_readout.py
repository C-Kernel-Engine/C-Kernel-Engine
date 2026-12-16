"""Adapt selected language-head rows on frozen, freshly computed marker states."""
import argparse
import json
from pathlib import Path

import numpy as np

from version.v8.decision.nemotron_decision import run
from version.v8.decision.run_bison_backbone import widen
from version.v8.decision.train_karpo_readout import ReadoutTrainer


def train(capture, answers, output, steps, learning_rate):
    if not 1 <= steps <= 1000 or not 0 < learning_rate <= 1:
        raise ValueError("invalid training schedule")
    names = [name for name, _, _ in capture["answers"]]
    if not isinstance(answers, dict) or set(names) != set(answers):
        raise ValueError("supply one target option name per question")
    counts, targets = [], []
    for name, _, options in capture["answers"]:
        if [token for _, token in options] != capture["tokens"][:len(options)]:
            raise ValueError("training requires a shared prefix of label tokens")
        counts.append(len(options))
        targets.append([label for label, _ in options].index(answers[name]))
    record = capture["selected"], np.asarray(counts, np.int32), np.asarray(targets, np.int32)
    initial = widen(capture["weight"])
    with ReadoutTrainer(output, initial, len(names)) as trainer:
        losses = []
        for _ in range(steps):
            losses.append(trainer.run(record, learning_rate=learning_rate))
        losses.append(trainer.run(record))
        gradient = trainer.snapshot(gradient=True)
        learned = trainer.snapshot()
    if not all(np.isfinite(a).all() for a in (losses, gradient, learned)):
        raise ValueError("nonfinite training result")
    np.savez(output / "readout.npz", weight=learned, tokens=capture["tokens"])
    return losses, gradient


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "request", "answers", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--expand-modelopt", action="store_true")
    args = parser.parse_args()
    capture = {}
    args.output.mkdir(parents=True)
    run(args.checkpoint, json.loads(args.request.read_text()), args.output / "forward",
        mixed_weights=args.expand_modelopt, capture=capture)
    losses, _ = train(capture, json.loads(args.answers.read_text()), args.output / "training",
                      args.steps, args.learning_rate)
    print(json.dumps({"readout_losses": losses}))
