"""Check every committed target row of multiple requests on a single loaded checkpoint."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from scripts.zaya_checkpoint import prepare


def check(engine, path):
    with np.load(path, allow_pickle=False) as data:
        prompt = data["prompt_ids"][0].tolist()
        expected = data["expected_ids"].tolist()
        reference = data["logits"]
    if (
        not expected
        or reference.shape != (len(expected), engine.vocab)
        or not np.isfinite(reference).all()
        or reference.argmax(axis=1).tolist() != expected
    ):
        raise ValueError(f"invalid reference {path}")
    ids, rows, sizes = [], [], []
    for committed, target, _ in engine.blocks(prompt, len(expected)):
        rows.append(torch.from_numpy(target[: len(committed)]).view(torch.bfloat16).float().numpy())
        ids.extend(committed)
        sizes.append(len(committed))
    actual = np.concatenate(rows)
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise ValueError("missing or nonfinite target rows")
    delta = np.abs(actual - reference)
    over = (delta > 0.02 + 0.02 * np.abs(reference)).sum(axis=1).tolist()
    result = dict(
        reference=str(path),
        prompt_tokens=len(prompt),
        ids=ids,
        expected=expected,
        blocks=sizes,
        max_abs=delta.max(axis=1).tolist(),
        over=over,
        passed=ids == expected and not any(over),
    )
    print(json.dumps(result), flush=True)
    return result["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, action="append")
    parser.add_argument("--context-len", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as root:
        engine = prepare(args.checkpoint, Path(root) / "resident", args.context_len)
        results = [check(engine, path) for path in args.reference]
        if not all(results):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
