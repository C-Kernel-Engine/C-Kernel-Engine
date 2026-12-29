"""Check an isolated direct Q4 probe against the production x8 dispatch on Ryzen."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np


def dispatch(path):
    fn = ct.CDLL(str(path.resolve())).gemv_q4_k_q8_k_repacked_parallel_dispatch
    fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_int]
    fn.restype = None
    return fn


def check(library, probe):
    reference, candidate = dispatch(library), dispatch(probe)
    if ct.cast(reference, ct.c_void_p).value == ct.cast(candidate, ct.c_void_p).value:
        raise ValueError("expected separate dispatch symbols")
    rng = np.random.default_rng(73)
    # Keep weight addresses live until process exit for the reference identity cache.
    live = []
    cases = 0
    for rows in (1, 7, 8, 9, 65, 513):
        for width in (256, 512, 5120, 17408):
            blocks = width // 256
            w = rng.integers(256, size=(rows, blocks, 144), dtype=np.uint8)
            live.append(w)
            w[:, :, :4].view(np.float16)[:] = rng.uniform(-1, 1, size=(rows, blocks, 2))
            x = np.zeros((blocks, 292), dtype=np.uint8)
            x[:, :4].view(np.float32)[:] = rng.uniform(-1, 1, size=(blocks, 1))
            q = x[:, 4:260].view(np.int8)
            q[:] = rng.integers(-127, 128, size=q.shape)
            x[:, 260:].view(np.int16)[:] = q.reshape(blocks, 16, 16).sum(axis=2)
            outputs = []
            for fn in (reference, candidate):
                out = np.full(rows + 2, np.nan, dtype=np.float32)
                fn(out[1:].ctypes.data, w.ctypes.data, x.ctypes.data, rows, width)
                if not np.isfinite(out[1:-1]).all() or not np.isnan(out[[0, -1]]).all():
                    raise ValueError((rows, width, "invalid result or boundary write"))
                outputs.append(out.tobytes())
            if outputs[0] != outputs[1]:
                raise ValueError((rows, width, "output bits differ"))
            cases += 1
    print(f"{cases} bitwise matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    check(args.library, args.probe)
