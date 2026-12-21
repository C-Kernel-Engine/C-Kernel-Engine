#!/usr/bin/env python3
import ctypes
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_softplus_head_gate_broadcasts_over_channels() -> None:
    library = Path(os.environ.get("CK_BUILD_DIR", ROOT / "build")) / "libckernel_engine.so"
    lib = ctypes.CDLL(str(library))
    fn = lib.attn_gate_softplus_mul_forward
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    fn.restype = None
    x = (ctypes.c_float * 12)(*range(1, 13))
    gate_values = [-2.0, 0.0, 3.0, 21.0]
    gate = (ctypes.c_float * 4)(*gate_values)
    out = (ctypes.c_float * 12)()
    fn(x, gate, out, 2, 2, 3)

    expected = []
    for row in range(2):
        for head in range(2):
            value = gate_values[row * 2 + head]
            scale = value if value > 20.0 else math.log1p(math.exp(value))
            for channel in range(3):
                expected.append(float(x[row * 6 + head * 3 + channel]) * scale)
    for got, want in zip(out, expected):
        assert math.isclose(got, want, rel_tol=2e-6, abs_tol=2e-6)
