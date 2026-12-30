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


@pytest.mark.parametrize("symbol", [
    "add_forward_f32", "add_forward_bf16", "add_scaled_forward_bf16",
    "add_inplace_bf16", "add_scaled_inplace_bf16", "relu_forward",
    "relu_forward_bf16", "relu_forward_inplace_bf16", "sigmoid_forward",
    "gelu_pytorch_erf_f32_inplace", "axpy_f32", "axpy_zero_f32",
    "scal_copy_f32", "moe_accumulate_expert_f32",
])
def test_generated_elementwise(tmp_path, symbol):
    """Replay the map with an odd tail and exactly representable BF16 operands."""
    import math
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    n, alpha = 37, -0.5
    a = np.arange(-18, 19, dtype="f4") / 4
    b = np.roll(a, 9)
    bf16 = symbol.endswith("_bf16")
    pointer = "uint16_t *" if bf16 else "float *"

    def encode(values):
        return (values.view("u4") >> 16).astype("u2") if bf16 else values.copy()

    left, right, out = [encode(np.pad(v, 1, constant_values=99))
                        for v in (a, b, np.full_like(a, np.nan))]
    original = left.copy()
    bindings = {}
    if symbol.startswith("add_"):
        scaled = "scaled" in symbol
        expected = a + (alpha if scaled else 1) * b
        inplace = "inplace" in symbol
        if inplace:
            out = left
        bindings.update(a=(pointer if inplace else "const " + pointer, left[1:]),
                        b=("const " + pointer, right[1:]), y=(pointer, out[1:]),
                        alpha=("float", alpha), n=("size_t", n))
    elif symbol.startswith(("relu", "sigmoid", "gelu")):
        if symbol.startswith("relu"):
            expected = np.maximum(a, 0)
        elif symbol.startswith("sigmoid"):
            expected = 1 / (1 + np.exp(-a.astype("f8")))
        else:
            expected = [x * 0.5 * (1 + math.erf(x / math.sqrt(2))) for x in a.tolist()]
        if "inplace" in symbol:
            out = left
        bindings.update(input=("const " + pointer, left[1:]), output=(pointer, out[1:]),
                        data=(pointer, left[1:]), n=("size_t", n))
    else:
        expected = alpha * b
        if symbol in ("axpy_f32", "moe_accumulate_expert_f32"):
            out = left
            expected += a
        if symbol == "moe_accumulate_expert_f32":
            bindings.update(output=(pointer, out[1:]), expert_output=("const " + pointer, right[1:]),
                            routing_weight=("float", alpha), hidden_dim=("int", n))
        else:
            bindings.update(y=(pointer, out[1:]), x=("const " + pointer, right[1:]),
                            alpha=("float", alpha), n=("int", n))

    params = []
    call, args = _provider_call("leaf", symbol, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_leaf", "params": params}, [call],
        mode="prefill", provider_warnings="report")
    assert run(*args) == 0
    np.testing.assert_array_equal(out[[0, -1]], original[[0, -1]])
    np.testing.assert_array_equal(right, encode(np.pad(b, 1, constant_values=99)))
    if out is not left:
        np.testing.assert_array_equal(left, original)
    if bf16:
        np.testing.assert_array_equal(out[1:-1], encode(expected))
    else:
        np.testing.assert_allclose(out[1:-1], expected, rtol=1e-6, atol=1e-7)
