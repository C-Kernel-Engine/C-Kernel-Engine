"""Offline oracle for captured checked entries with distinct activation slots.

Compare the projections from the generated entry with independent GGML decode
and FP64 dot products. This isolates packed arithmetic from quantization loss.
Only run on trusted local bundles and the pinned reference library.
"""

import argparse
import ctypes as c
import json
from pathlib import Path

import numpy as np

from stage import Stage, load

FORMATS = {"iq1_s": 50, "iq2_xxs": 66, "iq3_xxs": 98, "q4_K": 144, "q6_K": 210}


def check(folder, library):
    stage = Stage(folder, False)
    with (folder / "arena.bin").open("rb", buffering=0) as f:
        if f.readinto(stage.buf) != len(stage.buf) or f.read(1):
            raise ValueError("wrong capture size")
    stage()
    result = {}
    for op in load(folder / "call.json")["operations"]:
        matched = [
            fmt
            for fmt in FORMATS
            if op["function"] == f"linear_rows_{fmt.lower()}_checked_f32"
        ]
        if not matched:
            continue
        (fmt,) = matched
        args = {a["name"]: a for a in op["args"]}

        def slot(key):
            return np.frombuffer(stage.view(args[key]["buffer_ref"]), dtype="<f4")

        x, y = slot("input"), slot("output")
        rows, k, n = [int(args[key]["expr"]) for key in ("rows", "width", "channels")]
        weight = args["weight"]["weight_ref"]
        entry = stage.weights[weight]
        stride = k // 256 * FORMATS[fmt]
        start = entry["abs_offset"]
        if (
            min(k, n, rows) < 1
            or k % 256
            or x.size != rows * k
            or y.size != rows * n
            or entry["dtype"].lower() != fmt.lower()
            or entry["size"] != n * stride
            or not 0 <= start <= len(stage.buf) - n * stride
        ):
            raise ValueError(weight)
        decode = getattr(library, "dequantize_row_" + fmt)
        decode.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
        decode.restype = None
        gold = np.empty((rows, n), dtype=np.float64)
        x64 = x.reshape(rows, k).astype(np.float64)
        for first in range(0, n, 256):
            block = np.empty((min(256, n - first), k), dtype=np.float32)
            decode(stage.ptr + start + first * stride, block.ctypes.data, block.size)
            gold[:, first : first + len(block)] = x64 @ block.astype(np.float64).T
        gold = gold.ravel()
        if not np.isfinite(gold).all() or not np.isfinite(y).all():
            raise ValueError(weight)
        np.testing.assert_allclose(y, gold, atol=1e-6, rtol=2e-6, err_msg=weight)
        result[op["idx"]] = dict(
            weight=weight,
            format=fmt,
            outputs=y.size,
            max_abs=float(abs(y - gold).max()),
        )
    if not result:
        raise ValueError("no supported packed projections")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ggml", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    library = c.CDLL(str(args.ggml.resolve()))
    for folder in args.folders:
        print(
            json.dumps(dict(folder=str(folder), checks=check(folder, library))),
            flush=True,
        )
