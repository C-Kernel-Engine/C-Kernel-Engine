"""Compile, execute and compare an offline camera-to-pose replay."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from version.v8.alpamayo2.generate import SHARDS, compile_graph, load



FIELDS = (
    "path_m",
    "peak_speed_m_s",
    "peak_acceleration_m_s2",
    "peak_jerk_m_s3",
    "peak_yaw_rate_rad_s",
    "max_course_heading_gap_rad",
    "net_yaw_rad",
    "final_left_m",
)


def measure(library, poses):
    fn = library.ck_edge_metrics
    fn.argtypes = [
        np.ctypeslib.ndpointer(dtype=dtype, shape=shape, flags="C_CONTIGUOUS")
        for dtype, shape in (
            (np.float32, (64, 3)),
            (np.float32, (64, 3, 3)),
            (np.float64, (len(FIELDS),)),
        )
    ]
    result = np.empty(len(FIELDS), np.float64)
    status = fn(
        np.ascontiguousarray(poses["xyz"]), np.ascontiguousarray(poses["rot"]), result
    )
    if status or not np.isfinite(result).all():
        raise ValueError(f"invalid trajectory, status {status}")
    return dict(zip(FIELDS, result.tolist()))


def straight_review(metrics, navigation, threshold_deg=15.0):
    """Flag heading change for review without inferring lane geometry."""
    if not 0 < threshold_deg <= 180:
        raise ValueError("invalid review angle")
    if navigation.strip().casefold() != "continue straight":
        return None
    return {
        "threshold_deg": threshold_deg,
        "review": abs(math.degrees(metrics["net_yaw_rad"])) > threshold_deg,
    }

def inputs(path):
    with np.load(path) as data:
        values = []
        for name, shape, dtype in (
            ("rgb", (22, 900, 1600, 3), "uint8"),
            ("grids", (22, 3), "int64"),
            ("ids", (None,), "int32"),
            ("xyz", (20, 3), "float32"),
            ("rot", (20, 3, 3), "float32"),
            ("noise", (64, 2), "float32"),
        ):
            array = data[name]
            if (
                array.dtype != dtype
                or array.ndim != len(shape)
                or any(d and d != n for d, n in zip(shape, array.shape))
                or not np.isfinite(array).all()
            ):
                raise ValueError(f"invalid {name}")
            values.append(np.ascontiguousarray(array))
    rgb, grid, ids, xyz, rot, noise = values
    if np.any(grid < 1) or np.any(grid > 64) or not 1 <= len(ids) <= 4096:
        raise ValueError("out of bounds")
    return rgb, rgb.size, grid.astype(np.int32), ids, len(ids), xyz, rot, noise


def evaluate(native, oracle):
    if (
        oracle["ids"].ndim != 1
        or not 1 <= len(oracle["ids"]) <= 256
        or oracle["ids"][-1] != 135084
        or 135084 in oracle["ids"][:-1]
    ):
        raise ValueError("expected reasoning through the first trajectory anchor")
    if not np.array_equal(native["ids"], oracle["ids"]):
        raise ValueError(f"generated tokens differ: {native['ids']} vs {oracle['ids']}")
    errors = {}
    for key, shape in (("velocity", (10, 64, 2)), ("xyz", (64, 3)), ("rot", (64, 3, 3))):
        for result in (native, oracle):
            if result[key].shape != shape or not np.isfinite(result[key]).all():
                raise ValueError(f"invalid {key}")
        errors[key] = np.abs(native[key] - oracle[key])
    metrics = {
        "velocity_max_abs": errors["velocity"].max(axis=(1, 2)).tolist(),
        "max_distance_m": float(np.linalg.norm(errors["xyz"], axis=1).max()),
        "max_rotation_abs": float(errors["rot"].max()),
    }
    print(metrics)
    if (
        max(metrics["velocity_max_abs"]) > 0.001
        or metrics["max_distance_m"] > 0.001
        or metrics["max_rotation_abs"] > 0.0001
    ):
        raise ValueError("oracle tolerance exceeded")
    return metrics


def pack(shard):
    path, base, elements, layout = shard
    data = np.memmap(path, dtype="<u2", offset=base, mode="r")
    result = np.empty(elements, np.float32)
    start = 0
    for src, shape, physical, packed in layout:
        source = data[src : src + int(np.prod(shape))].reshape(shape)
        if shape != physical:
            source = np.pad(source, [(0, p - n) for p, n in zip(physical, shape)])
        if packed:
            source = source.reshape(-1, 16, physical[1]).transpose(0, 2, 1)
        dest = result[start : start + source.size].reshape(source.shape)
        np.left_shift(source, 16, out=dest.view(np.uint32), dtype=np.uint32)
        start += source.size
    return result


def infer(model, folder, runs=1, *, reuse_vision=False):
    """Yield generated C outputs. This path requires only the checkpoint and inputs.npz."""
    data = inputs(folder / "inputs.npz")
    weights, layouts = load(model)
    arrays = [pack(shard) for shard in layouts]
    print("loaded", len(weights))
    library = ctypes.CDLL(str(compile_graph(weights, folder).resolve()))
    entry = library.ck_edge_series if reuse_vision else library.ck_edge
    ids = np.empty(256, np.int32)
    velocity = np.empty((10, 64, 2), np.float32)
    xyz = np.empty((64, 3), np.float32)
    rot = np.empty((64, 3, 3), np.float32)
    stages = np.zeros(4, np.float64)
    params = (*arrays, *data, ids, velocity, xyz, rot, stages)
    entry.argtypes = [
        ctypes.c_int
        if isinstance(x, int)
        else np.ctypeslib.ndpointer(dtype=x.dtype, shape=x.shape, flags="C_CONTIGUOUS")
        for x in params
    ]
    if reuse_vision:
        features = np.empty((22, 192, 2048), np.float32)
        entry.argtypes += [np.ctypeslib.ndpointer(dtype=np.float32, shape=features.shape,
                                                 flags="C_CONTIGUOUS"), ctypes.c_size_t, ctypes.c_int]
    for index in range(runs):
        extra = (features, features.size, int(index > 0)) if reuse_vision else ()
        start = time.perf_counter()
        count = entry(*params, *extra)
        seconds = time.perf_counter() - start
        if count <= 0:
            raise RuntimeError(f"native inference failed with status {count}")
        result = {
            "ids": ids[:count].copy(),
            "xyz": xyz.copy(),
            "rot": rot.copy(),
            "velocity": velocity.copy(),
        }
        if not all(np.isfinite(t).all() for t in result.values()):
            raise ValueError("nonfinite native output")
        yield result, seconds, stages.tolist(), data[4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--reuse-vision", action="store_true",
                        help="Reuse vision outputs only for repetitions of this same fixed recording")
    args = parser.parse_args()
    if args.reuse_vision and args.runs < 2:
        parser.error("--reuse-vision requires at least two runs")
    if args.runs < 1:
        parser.error("--runs must be positive")
    folder = args.folder
    digest = hashlib.sha256((folder / "inputs.npz").read_bytes()).hexdigest()
    with np.load(folder / "oracle.npz") as archive:
        oracle = dict(archive)
    if str(oracle["input_sha256"]) != digest:
        raise ValueError("reference belongs to different inputs")
    cpus = sorted(os.sched_getaffinity(0))
    elapsed, breakdown, checks = [], [], []
    first = None
    for result, seconds, stages, tokens in infer(args.model, folder, args.runs, reuse_vision=args.reuse_vision):
        if args.reuse_vision:
            if first is None:
                first = result
            elif any(not np.array_equal(first[key], result[key]) for key in first):
                raise ValueError("vision reuse changed native outputs")
        elapsed.append(seconds)
        breakdown.append(stages)
        print(elapsed, stages, result["ids"], result["xyz"][-1])
        checks.append(evaluate(result, oracle))
    np.savez(folder / "native.npz", **result, seconds=elapsed, stages=breakdown, input_sha256=digest)
    library = ctypes.CDLL(str((folder / "generated.so").resolve()))
    diagnostics = {}
    for label, poses in (("native", result), ("reference", oracle)):
        summary = measure(library, poses)
        diagnostics[label] = {
            "metrics": summary,
            "straight_review": straight_review(summary, str(oracle["navigation"])),
        }
    print(diagnostics)
    metrics = {
        "vision_cache_hits": [bool(args.reuse_vision and i) for i in range(args.runs)],
        "vision_cache_bytes": 22 * 192 * 2048 * 4 if args.reuse_vision else 0,
        "trajectory": diagnostics,
        "seconds": elapsed,
        "oracle_seconds": oracle["seconds"].tolist(),
        "oracle_preparation_seconds": oracle["preparation"].tolist(),
        "stages": ["vision_and_history", "prefill", "decode", "expert_and_poses"],
        "stage_seconds": breakdown,
        "generated_ids": result["ids"].tolist(),
        "checks": checks,
        "input_sha256": digest,
        "shard_sha256": SHARDS,
        "prompt_tokens": tokens,
        "scene": str(oracle["scene"]),
        "offset": float(oracle["offset"]),
        "seed": int(oracle["seed"]),
        "navigation": str(oracle["navigation"]),
        "cpus": cpus,
        "generated_c_sha256": hashlib.sha256((folder / "generated.c").read_bytes()).hexdigest(),
        "library_sha256": hashlib.sha256((folder / "generated.so").read_bytes()).hexdigest(),
    }
    (folder / "report.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
