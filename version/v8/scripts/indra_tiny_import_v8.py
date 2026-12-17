"""Read the six checksum-pinned Tiny protobuf assets using only the standard library.

This narrowly scoped wire reader is not an importer for arbitrary models.
"""

import hashlib
import struct
from dataclasses import dataclass
from math import prod


def varint(data, pos):
    x = 0
    for shift in range(0, 70, 7):
        b = data[pos]
        pos += 1
        x |= (b & 127) << shift
        if b < 128:
            return (x if x < 1 << 63 else x - (1 << 64)), pos
    raise ValueError("invalid varint")


def fields(data):
    result = {}
    pos = 0
    while pos < len(data):
        key, pos = varint(data, pos)
        ty = key & 7
        if ty == 0:
            value, pos = varint(data, pos)
        else:
            if ty == 2:
                size, pos = varint(data, pos)
            elif ty in (1, 5):
                size = 8 if ty == 1 else 4
            else:
                raise ValueError("unsupported wire type")
            if size < 0 or pos + size > len(data):
                raise ValueError("truncated field")
            value = data[pos : pos + size]
            pos += size
        result.setdefault(key >> 3, []).append(value)
    return result


def ints(values):
    for v in values:
        if isinstance(v, int):
            yield v
        else:
            pos = 0
            while pos < len(v):
                n, pos = varint(v, pos)
                yield n


@dataclass
class Tensor:
    shape: tuple
    values: object = None
    slot: str | None = None
    dtype: int = 1

    def reshape(self, shape):
        if prod(shape) != prod(self.shape):
            raise ValueError(f"reshape {self.shape} to {shape}")
        return Tensor(tuple(shape), self.values, self.slot, self.dtype)


def tensor(d):
    shape = tuple(ints(d.get(1, [])))
    ty = d[2][0]
    if 9 not in d:
        vals = list(ints(d[7]))
    elif ty == 22:
        vals = [((v >> s) & 15 ^ 8) - 8 for v in d[9][0] for s in (0, 4)][: prod(shape)]
    else:
        vals = struct.unpack(
            "<" + str(prod(shape)) + {1: "f", 3: "b", 7: "q", 9: "?", 10: "e"}[ty],
            d[9][0],
        )
    if len(vals) != prod(shape):
        raise ValueError("tensor storage mismatch")
    return Tensor(shape, vals, dtype=ty)


def attr(raw):
    a = fields(raw)
    k = a[1][0].decode()
    if 2 in a:
        v = struct.unpack("<f", a[2][0])[0]
    elif 3 in a:
        v = a[3][0]
    elif 4 in a:
        v = a[4][0].decode()
    elif 5 in a:
        v = tensor(fields(a[5][0]))
    else:
        v = tuple(ints(a[8]))
    return k, v


def read_graph(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("unrecognized checkpoint")
    graph = fields(fields(raw)[7][0])
    initial = {}
    for t in map(fields, graph[5]):
        initial[t[8][0].decode()] = tensor(t)
    nodes = []
    for n in map(fields, graph[1]):
        nodes.append(
            (
                n[4][0].decode(),
                tuple(x.decode() for x in n.get(1, ())),
                tuple(x.decode() for x in n[2]),
                dict(map(attr, n.get(5, []))),
            )
        )
    return initial, nodes


def dequantize(weight, scale, axis, block_size=0):
    shape = weight.shape
    width = shape[axis]
    tail = prod(shape[axis + 1 :])
    if scale.dtype not in (1, 10) or weight.dtype not in (3, 22):
        raise ValueError("unsupported quantization")

    def factors(i):
        group, channel = divmod(i // tail, width)
        if not block_size:
            return channel
        return (group * scale.shape[axis] + channel // block_size) * tail + i % tail

    # The publisher rounds dequantized constants to FP16 before widening.
    values = (w * scale.values[factors(i)] for i, w in enumerate(weight.values))
    fmt = "<" + str(len(weight.values)) + ("e" if scale.dtype == 10 else "f")
    return Tensor(
        shape, struct.unpack(fmt, struct.pack(fmt, *values)), dtype=scale.dtype
    )
