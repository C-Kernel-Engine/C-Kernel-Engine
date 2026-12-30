"""Exercise a wide MLA entry near context boundaries using a repeated prefix.

The history is synthetic. Tiling an eight-position replay allows a compact
FP64 softmax oracle without allocating a second full-length reference cache.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from stage import Stage

HEADS = 64
ROW = HEADS * 320 * 4


def values(stage, name):
    return np.frombuffer(stage.view(name), dtype="<f4")


def check(short, long, lengths):
    ref = Stage(short, False)
    test = Stage(long, False)
    if len(ref.view("cache")) < 8 * ROW or not lengths:
        raise ValueError("eight history rows required")
    with (short / "arena.bin").open("rb", buffering=0) as f:
        if f.readinto(ref.buf) != len(ref.buf):
            raise ValueError("incomplete capture")
    for name, entry in test.weights.items():
        src = ref.weights[name]
        if (src["size"], src["dtype"]) != (entry["size"], entry["dtype"]):
            raise ValueError(name)
        a, b = src["abs_offset"], entry["abs_offset"]
        memoryview(test.buf)[b : b + src["size"]] = memoryview(ref.buf)[
            a : a + src["size"]
        ]
    hidden = values(ref, "hidden").copy()
    for t in range(8):
        values(ref, "hidden")[:] = np.roll(hidden, t)
        ref(position=struct.pack("<i", t))
        ref.view("cache")[:] = ref.view("next_cache")
    tile = values(ref, "cache")[: 8 * HEADS * 320].reshape(8, HEADS, 320)
    cache = values(test, "cache").reshape(-1, HEADS, 320)
    candidate = values(test, "next_cache").reshape(cache.shape)
    values(test, "hidden")[:] = hidden
    for length in lengths:
        if not 9 <= length <= len(cache):
            raise ValueError(length)
        pos = length - 1
        count = pos // 8
        cache[: count * 8].reshape(count, *tile.shape)[:] = tile
        cache[count * 8 : pos] = tile[: pos % 8]
        cache[pos] = np.nan
        test(position=struct.pack("<i", pos))
        for i in range(0, pos, 128):
            end = min(i + 128, pos)
            if not np.array_equal(candidate[i:end], cache[i:end]):
                raise ValueError("corrupt cache prefix")
        if not np.isnan(cache[pos]).all():
            raise ValueError("candidate overwrote input cache")
        q = values(test, "q_b_proj").reshape(HEADS, 192).astype(np.float64)
        kv = values(test, "kv_b_proj").reshape(HEADS, 256).astype(np.float64)
        theta = pos * 6000000.0 ** (-np.arange(32) / 32)

        def rotate(x):
            a, b = x[..., ::2], x[..., 1::2]
            return np.stack(
                [
                    a * np.cos(theta) - b * np.sin(theta),
                    a * np.sin(theta) + b * np.cos(theta),
                ],
                axis=-1,
            ).reshape(x.shape)

        q[:, 128:] = rotate(q[:, 128:])
        rope = rotate(values(test, "kv_a_proj_with_mqa")[-64:].astype(np.float64))
        latest = np.concatenate(
            (kv[:, :128], np.broadcast_to(rope, (HEADS, 64)), kv[:, 128:]), axis=1
        )
        np.testing.assert_array_equal(candidate[pos, :, :128], kv[:, :128])
        np.testing.assert_array_equal(candidate[pos, :, 192:], kv[:, 128:])
        np.testing.assert_allclose(
            candidate[pos, :, 128:192], latest[:, 128:192], rtol=2e-3, atol=2e-3
        )
        history = np.concatenate([tile, latest[None]], axis=0)
        freq = np.append(count + (np.arange(8) < pos % 8), 1)
        scores = np.einsum("thk,hk->th", history[:, :, :192], q) / np.sqrt(192)
        prob = np.exp(scores - scores.max(axis=0)) * freq[:, None]
        prob /= prob.sum(axis=0)
        gate = values(test, "g_proj").astype(np.float64)
        gold = np.einsum("th,thv->hv", prob, history[:, :, 192:]) / (
            1 + np.exp(-gate[:, None])
        )
        out = values(test, "context").reshape(gold.shape)
        error = np.linalg.norm(out - gold) / np.linalg.norm(gold)
        if not np.isfinite(error) or error > 1e-3:
            raise ValueError((length, error))
        print(
            json.dumps(
                dict(
                    positions=length,
                    heads=HEADS,
                    relative_l2=error,
                    max_abs=abs(out - gold).max(),
                )
            ),
            flush=True,
        )
    try:
        test(position=struct.pack("<i", len(cache)))
    except RuntimeError as exc:
        if exc.args[0] != ("mla", -2):
            raise
    else:
        raise ValueError("accepted over-capacity append")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short", type=Path)
    parser.add_argument("long", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192, 32768])
    args = parser.parse_args()
    check(args.short, args.long, args.lengths)
