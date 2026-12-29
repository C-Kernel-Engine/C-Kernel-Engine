"""Compare native routed decoders on identical input histories.

Use already validated traces with one ordered group per layer and one FP32
vocabulary file per step. The first prediction may diverge. Later logits
are comparable only with teacher forcing or a common greedy prefix.
"""

import argparse
from array import array
import math
import sys
import json
from pathlib import Path


if __package__:
    from .compare_first_token_logits_v8 import compare_logits
else:
    from compare_first_token_logits_v8 import compare_logits


def trace(path):
    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]
    if not records or not records[-1].get("prompt"):
        raise ValueError("missing native request summary")
    summary = records.pop()
    steps = []
    groups = []
    for row in records:
        if row.get("step") != len(steps):
            raise ValueError("unexpected step order")
        if "layer" in row:
            ids = row["ids"]
            if (
                row["layer"] != len(groups)
                or not isinstance(ids, list)
                or any(type(i) is not int or i < 0 for i in ids)
                or len(ids) != len(set(ids))
            ):
                raise ValueError("invalid ordered expert group")
            groups.append(ids)
        else:
            if not groups or not any(groups):
                raise ValueError("missing expert choices")
            if steps and list(map(len, groups)) != list(map(len, steps[0][2])):
                raise ValueError("inconsistent route geometry")
            steps.append((row["token"], row["next_id"], groups))
            groups = []
    prompt = summary["prompt"]
    tokens = prompt + [s[1] for s in steps[len(prompt) - 1 :]]
    if (
        groups
        or len(steps) < len(prompt)
        or tokens != summary["tokens"]
        or tokens[:-1] != [s[0] for s in steps]
    ):
        raise ValueError("inconsistent input history")
    return summary, steps


def scores(path, vocab):
    values = array("f")
    if values.itemsize != 4:
        raise ValueError("float32 storage required")
    with path.open("rb") as f:
        values.fromfile(f, vocab)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def kl_divergence(x, y):
    """KL(reference || candidate) after stable softmax, in nats."""
    x_peak, y_peak = max(x), max(y)
    log_x = math.log(math.fsum(math.exp(v - x_peak) for v in x))
    log_y = math.log(math.fsum(math.exp(v - y_peak) for v in y))
    delta = math.fsum(
        math.exp(a - x_peak - log_x) * ((a - x_peak) - (b - y_peak) + log_y - log_x)
        for a, b in zip(x, y, strict=True)
    )
    return max(0.0, delta)


def compare(reference_log, reference, candidate_log, candidate, *, top_k=10):
    left, a = trace(reference_log)
    right, b = trace(candidate_log)
    if len(a) != len(b) or left.get("mlp_policy") != right.get("mlp_policy"):
        raise ValueError("different step counts or MLP policies")
    result = []
    vocab = None
    for t, ((token, ref_id, groups), (other, pred, actual)) in enumerate(zip(a, b)):
        if token != other:
            raise ValueError(
                f"different input history at step {t}, use teacher forcing"
            )
        if list(map(len, groups)) != list(map(len, actual)):
            raise ValueError("inconsistent route geometry")
        path = reference / f"{t}.f32"
        alt = candidate / f"{t}.f32"
        if vocab is None:
            vocab = path.stat().st_size // 4
        if (
            not 1 <= top_k <= vocab
            or path.stat().st_size != vocab * 4
            or alt.stat().st_size != vocab * 4
            or any(type(v) is not int for v in (token, other, ref_id, pred))
            or not 0 <= token < vocab
        ):
            raise ValueError("invalid vocabulary or token")
        x, y = scores(path, vocab), scores(alt, vocab)
        diff = compare_logits(y, x, top_k)
        if x.index(max(x)) != ref_id or y.index(max(y)) != pred:
            raise ValueError("trace prediction inconsistent with logits")
        result.append(
            dict(
                step=t,
                input_id=token,
                reference_id=ref_id,
                candidate_id=pred,
                cosine=diff["cosine"],
                top_k_overlap=diff["topk_overlap_count"],
                kl_reference_to_candidate_nats=kl_divergence(x, y),
                retained_experts=sum(
                    len(set(i) & set(j)) for i, j in zip(groups, actual)
                ),
                choices=sum(map(len, groups)),
            )
        )
    return dict(
        top_k=top_k,
        steps=result,
        reference_plan=left.get("mapping_plan"),
        candidate_plan=right.get("mapping_plan"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference_log", "reference", "candidate_log", "candidate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--top-k", default=10, type=int)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
