"""Compare aligned fresh-prefill layer tensors and locate the first mismatch."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(native, oracle):
    summary = {}
    for key in oracle:
        if key not in native:
            raise ValueError(f"native trace is missing {key}")
        actual = native[key]
        expected = oracle[key]
        if actual.dtype == np.uint16:
            actual = (actual.astype(np.uint32) << 16).view(np.float32)
        if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f"trace shape or finite-value mismatch for {key}")
        error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        index = tuple(int(i) for i in np.unravel_index(error.argmax(), error.shape))
        summary[key] = {
            "max_abs": float(error[index]), "rms": float(np.sqrt(np.mean(error * error))),
            "different": int(np.count_nonzero(error)), "elements": error.size,
            "max_error_index": index, "actual": float(actual[index]), "expected": float(expected[index]),
        }
    if not summary:
        raise ValueError("empty oracle trace")
    return {"first_difference": next((key for key, item in summary.items() if item["different"]), None),
            "layers": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("oracle", type=Path)
    args = parser.parse_args()
    with np.load(args.native, allow_pickle=False) as native, np.load(args.oracle, allow_pickle=False) as oracle:
        print(json.dumps(compare(native, oracle), indent=2))


if __name__ == "__main__":
    main()
