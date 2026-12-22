"""Cheap shape diagnostics before hashing. Only the verified index authorizes packing."""

import json
import struct
from math import prod


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint key {key}")
        result[key] = value
    return result


def headers(folder, spec):
    tensors = {}
    for name in spec["artifacts"]:
        if not name.endswith(".safetensors"):
            continue
        path = folder / name
        with path.open("rb") as f:
            prefix = f.read(8)
            if len(prefix) != 8:
                raise ValueError(f"truncated checkpoint header {name}")
            length = struct.unpack("<Q", prefix)[0]
            size = path.stat().st_size - 8 - length
            if not 0 < length <= 100_000_000 or size < 0:
                raise ValueError(f"invalid checkpoint header length {name}")
            data = json.loads(f.read(length), object_pairs_hook=_unique)
        spans = []
        for key, row in data.items():
            if key == "__metadata__":
                continue
            if key in tensors:
                raise ValueError(f"duplicate checkpoint key {key}")
            start, end = row["data_offsets"]
            if type(start) is not int or type(end) is not int or not 0 <= start <= end <= size:
                raise ValueError(f"invalid checkpoint extent for {key}")
            shape = row["shape"]
            if not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape):
                raise ValueError(f"invalid checkpoint shape for {key}")
            spans.append((start, end, key))
            tensors[key] = (path, 8 + length + start, end - start, shape, row["dtype"])
        cursor = 0
        for start, end, key in sorted(spans):
            if start != cursor:
                raise ValueError(f"checkpoint gap or overlap at {key}")
            cursor = end
        if cursor != size:
            raise ValueError(f"unclaimed bytes in {name}")
    return tensors


def bank_shape(seq, pattern):
    axes = seq.template["bank_views"][pattern.split("*.", 1)[1]]
    shape = []
    for axis in axes:
        dim, _, divisor = axis.partition("/")
        n, remainder = divmod(seq.d[dim], int(divisor or 1))
        if n <= 0 or remainder:
            raise ValueError(f"inexact bank axis {axis} for {pattern}")
        shape.append(n)
    return shape


def parts(seq, key, tensors, total):
    """Validate every physical view using the same rules as the packed writer."""
    pattern = seq.names[key]
    shape, dtype = seq.graph.weights[key]
    count = shape[0] if "*" in pattern else 1
    expected = bank_shape(seq, pattern) if "*" in pattern else shape
    storage = "U8" if dtype == "I8" else dtype
    for j in range(count):
        name = pattern.replace("*", str(j))
        if name not in tensors:
            raise ValueError(f"missing checkpoint tensor {name}")
        path, offset, size, physical, actual = tensors[name]
        if physical != expected or size * count != total or actual != storage:
            raise ValueError(
                f"{name} expected {expected} {storage} x {count} ({total} bytes), "
                f"got {physical} {actual} ({size} bytes per tensor)"
            )
        yield name, path, offset, size


def preflight(seq, tensors):
    for key, (shape, dtype) in seq.graph.weights.items():
        total = prod(shape) * {"BF16": 2, "F32": 4, "I8": 1}[dtype]
        for _ in parts(seq, key, tensors, total):
            pass
