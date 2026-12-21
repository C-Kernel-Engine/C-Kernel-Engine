"""Direct numerical checks for providers previously covered through larger graphs."""

import ctypes as ct
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
SIZE = ct.c_size_t


@pytest.fixture(scope="module")
def engine():
    return ct.CDLL(str(ROOT / "build/libckernel_engine.so"))


@pytest.mark.parametrize("symbol", [
    "rmsnorm_rows_checked_f32",
    "rmsnorm_f32_square_f64_sum_rows_checked",
])
def test_rms_reduction(engine, symbol):
    run = getattr(engine, symbol)
    run.argtypes = [F32, SIZE, SIZE, F32, SIZE, F32, SIZE, SIZE, SIZE, SIZE, ct.c_float]
    width = 65
    x = np.ones((3, width + 2), dtype="f4")
    x[0, 0] = 8192  # FP32 accumulation loses subsequent unit squares.
    x[1] = 0
    x[2] = np.arange(x.shape[1]) - 32
    gamma = np.linspace(-2, 2, width, dtype="f4")
    y = np.full((3, width + 3), -91, dtype="f4")

    def invoke():
        return run(x, x.size, x.shape[1], gamma, width, y, y.size, y.shape[1], 3, width, 1e-6)

    assert invoke() == 0
    values = x[:, :width]
    squares = values**2
    narrow = np.add.accumulate(squares, axis=1)[:, -1] / np.float32(width)
    wide = squares.mean(axis=1, dtype="f8").astype("f4")
    assert narrow[0] != wide[0]
    mean = narrow if symbol == "rmsnorm_rows_checked_f32" else wide
    scale = np.float32(1) / np.sqrt(mean + np.float32(1e-6))
    np.testing.assert_array_equal(y[:, :width], values * scale[:, None] * gamma)
    np.testing.assert_array_equal(y[:, width:], -91)
    before = y.copy()
    x[0, 0], x[-1, width - 1] = 1, np.nan
    assert invoke() != 0
    np.testing.assert_array_equal(y, before)


def test_factored_rope(engine):
    run = engine.rope_precompute_cache_factored
    run.argtypes = [F32, F32, ct.c_int, ct.c_int, ct.c_float, ct.c_int, ct.c_char_p, ct.c_float, F32]
    run.restype = None
    factors = np.array([1, 2, 0.5, 3], dtype="f4")
    for base in (10000, 500000, 1000000):
        cos, sin = np.full((2, 17, 4), np.nan, dtype="f4")
        run(cos, sin, 17, 16, base, 8, b"linear", 2, factors)
        angles = np.arange(17)[:, None] / 2 / base**(np.arange(4) / 4) / factors
        np.testing.assert_allclose(cos, np.cos(angles), atol=2e-6, rtol=0)
        np.testing.assert_allclose(sin, np.sin(angles), atol=2e-6, rtol=0)


def test_unit_guidance(tmp_path):
    so = tmp_path / "guidance.so"
    subprocess.run([os.environ.get("CC", "cc"), "-shared", "-fPIC", "-O2", "-Iinclude",
                    "src/kernels/diffusion_inference_checked.c", "-lm", "-o", str(so)],
                   cwd=ROOT, check=True)
    run = ct.CDLL(str(so)).ck_diffusion_unit_guidance_checked
    run.argtypes = [F32, F32, np.ctypeslib.ndpointer(dtype=np.float64), SIZE, SIZE]
    x = np.array([-1.25, 1e-12, 0, 400], dtype="f4")
    y = np.full(x.size, np.nan)
    scale = np.ones(1, dtype="f4")
    assert run(x, scale, y, x.size, 1) == 0
    np.testing.assert_array_equal(y, x.astype("f8"))
    before = y.copy()
    x[0], scale[0] = 2, 1.01
    assert run(x, scale, y, x.size, 1) != 0
    np.testing.assert_array_equal(y, before)
