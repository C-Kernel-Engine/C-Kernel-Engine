"""Read a bounded TZF3 archive. Keep linear INT4 codes packed."""

import math
import struct

import numpy as np


def load_tzf(data, *, dense=()):
    if len(data) > 128 * 1024**2 or data[:4] != b"TZF3":
        raise ValueError("expected an uncompressed TZF3 archive")
    pos = 4

    def take(n):
        nonlocal pos
        if n > len(data) - pos:
            raise ValueError("truncated archive")
        start = pos
        pos += n
        return memoryview(data)[start:pos]

    def number(fmt="I"):
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def string():
        return bytes(take(number("H"))).decode()

    def count():
        n = number()
        if n > 65536:
            raise ValueError("excessive table size")
        return n

    def table(read):
        values = {}
        for _ in range(count()):
            key = string()
            if key in values:
                raise ValueError("duplicate entry")
            values[key] = read()
        return values

    cfg = table(lambda: number("i"))
    text = table(string)
    tensors = {}
    shapes = {}
    for _ in range(count()):
        key = string()
        tag = number("B")
        rank = number("B")
        if not key or ":" in key or key in shapes or tag > 1 or rank > 8:
            raise ValueError("invalid tensor header")
        shape = tuple(number() for _ in range(rank))
        shapes[key] = shape
        n = math.prod(shape)
        if n < 1 or n > 2**26:
            raise ValueError("invalid tensor shape")
        if not tag:
            take(-pos % 4)
            value = np.frombuffer(take(n * 4), "<f4")
        else:
            bits, group, storage = number("B"), number(), number("B")
            if bits not in (4, 8) or not shape or not 0 < group <= 65536 or storage > 1:
                raise ValueError("invalid grouped encoding")
            rows = shape[0]
            width = n // rows
            stride = (width + group - 1) // group * group
            total = rows * stride
            take(-pos % 4)
            raw = np.frombuffer(take((total * bits + 7) // 8), np.int8)
            take(-pos % 4)
            scale = np.frombuffer(
                take(total // group * (2 if storage else 4)),
                "<f2" if storage else "<f4",
            ).astype(np.float32)
            if not np.isfinite(scale).all():
                raise ValueError("invalid scale")
            if bits == 4 and group == 64 and rank == 2 and key not in dense:
                tensors[key + ":codes"] = raw
                tensors[key + ":scale"] = scale
                continue
            if bits == 4:
                q = np.empty(raw.size * 2, np.int8)
                q[::2] = (raw & 15) - 8
                q[1::2] = ((raw >> 4) & 15) - 8
                raw = q[:total]
            value = (
                (raw.reshape(-1, group) * scale[:, None])
                .reshape(rows, stride)[:, :width]
                .flatten()
            )
        if not np.isfinite(value).all():
            raise ValueError("invalid float")
        tensors[key] = value
    pieces = [string() for _ in range(count())]
    if pos != len(data):
        raise ValueError("unexpected trailing bytes")
    return cfg, text, shapes, tensors, pieces
