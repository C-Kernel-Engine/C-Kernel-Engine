"""Compare retained raw vocabulary rows only over identical token histories."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from version.v8.scripts.compare_first_token_logits_v8 import compare_logits


def metrics(cke_rows, cke, oracle, reference):
    """llama_token_replay retains the last forced row and its greedy continuation."""
    prefix = oracle["tokens"]
    generated = oracle["greedy_generated"]
    vocab = oracle["n_vocab"]
    if oracle.get("ok") is not True or not prefix or not generated or type(vocab) is not int or vocab <= 1:
        raise ValueError("successful oracle, a forced prefix and full vocabulary are required")
    before = oracle["tokens_before"]
    after = oracle["tokens_after"]
    if (oracle.get("prefix_token_count") != 0 or oracle.get("prefix_text_pos") != len(before)
            or before + after != prefix):
        raise ValueError("oracle token history contains a non-text prefix or unexpected position")
    first = len(prefix) - 1
    if (cke.shape != (first + len(generated), vocab)
            or reference.shape != (len(generated), vocab)
            or len(cke_rows) != len(cke)):
        raise ValueError("incomplete or incompatible vocabulary rows")
    for pos, row in enumerate(cke_rows):
        if row["position"] != pos or row["argmax"] != int(np.argmax(cke[pos])):
            raise ValueError("CKE trace disagrees with its retained logit bytes")
    if not np.isfinite(cke).all() or not np.isfinite(reference).all():
        raise ValueError("nonfinite vocabulary rows")
    if [row["token_id"] for row in cke_rows[:len(prefix)]] != prefix:
        raise ValueError("forced token IDs differ")
    if reference.argmax(axis=1).tolist() != generated:
        raise ValueError("oracle trace disagrees with its retained logit bytes")
    comparisons, skipped = [], []
    divergence = None
    for step, ref in enumerate(reference):
        pos = first + step
        if step and cke_rows[pos]["token_id"] != cke_rows[pos - 1]["argmax"]:
            raise ValueError("CKE generated token does not follow its retained argmax")
        if divergence is not None:
            skipped.append(pos)
            continue
        compared = compare_logits(cke[pos], ref, 8)
        comparisons.append({"position": pos, "token_id": cke_rows[pos]["token_id"], **compared})
        if cke_rows[pos]["argmax"] != generated[step]:
            divergence = {"position": pos, "cke": cke_rows[pos]["argmax"], "oracle": generated[step]}
    return {"forced_token_ids": prefix,
            "cke_greedy_ids": [row["argmax"] for row in cke_rows[first:]], "oracle_greedy_ids": generated,
            "first_sampling_divergence": divergence, "compared_rows": comparisons,
            "different_history_positions": skipped, "numerical_acceptance": "NOT_DECLARED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cke-trace", type=Path, required=True)
    parser.add_argument("--cke-logits", type=Path, required=True)
    parser.add_argument("--oracle-trace", type=Path, required=True)
    parser.add_argument("--oracle-logits", type=Path, required=True)
    args = parser.parse_args()
    oracle = json.loads(args.oracle_trace.read_text())
    rows = [row for line in args.cke_trace.read_text().splitlines()
            if "position" in (row := json.loads(line))]
    vocab = oracle["n_vocab"]
    if type(vocab) is not int or vocab <= 1:
        parser.error("invalid vocabulary extent")

    def read(path):
        if path.stat().st_size % (vocab * 4):
            parser.error(f"{path} does not contain complete FP32 vocabulary rows")
        return np.fromfile(path, dtype="<f4").reshape(-1, vocab)

    print(json.dumps(metrics(rows, read(args.cke_logits), oracle, read(args.oracle_logits)), indent=2))


if __name__ == "__main__":
    main()
