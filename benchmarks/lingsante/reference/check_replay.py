"""Compare two native greedy steps to an offline FP8 reference."""

import argparse
import json
from pathlib import Path

import numpy as np


def logits(path):
    scores = np.fromfile(path, dtype="<f4").astype(np.float64)
    if path.stat().st_size != 157184 * 4 or not np.isfinite(scores).all():
        raise ValueError(f"invalid logits in {path}")
    return scores


def records(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]


def compare(reference, outputs, log):
    original = records(reference / "fp8.log")
    tokens = next(r["tokens"] for r in original if "tokens" in r)
    if len(tokens) != 1:
        raise ValueError("expected a single initial token")
    routes = [r for r in original if "layer" in r]
    layers = list(range(72))
    if [r["layer"] for r in routes] != layers:
        raise ValueError("incomplete reference")
    native = records(log)
    results = []
    token = tokens[0]
    for step, filename in enumerate(("fp8-0.f32", "continuation.f32")):
        rows = [r for r in native if r.get("step") == step and "layer" in r]
        if [r["layer"] for r in rows] != layers:
            raise ValueError(f"incomplete step {step}")
        if step == 0:
            for a, b in zip(routes, rows):
                if (a["ids"][0] if a["ids"] else []) != b["ids"]:
                    raise ValueError(f"routing mismatch at layer {a['layer']}")
        expected = logits(reference / filename)
        actual = logits(outputs / f"{step}.f32")
        [record] = [r for r in native if r.get("step") == step and "next_id" in r]
        prediction = int(expected.argmax())
        diff = actual - expected
        peak = float(np.max(np.abs(diff)))
        relative = float(np.linalg.norm(diff) / max(np.linalg.norm(expected), 1e-12))
        if (
            record["token"] != token
            or record["next_id"] != prediction
            or actual.argmax() != prediction
            or peak > 1e-4
            or relative > 1e-5
        ):
            raise ValueError((step, record, prediction, peak, relative))
        results.append(dict(**record, max_abs=peak, relative_l2=relative))
        token = prediction
    return dict(steps=results, first_step_routes_matched=68 * 8)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["reference", "outputs", "log"]:
        p.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2))
