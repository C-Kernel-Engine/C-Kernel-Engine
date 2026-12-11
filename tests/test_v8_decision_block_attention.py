"""Exercise decision block masks across KV offsets and unequal head counts."""
import ctypes as C
from pathlib import Path

import numpy as np
import pytest

ENGINE = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"


def bf16(x):
    bits = x.view("u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("u2")


def widen(x):
    return (x.astype("u4") << 16).view("f4")


@pytest.mark.parametrize(("past", "rows"), [(0, 5), (9, 5), (19, 67)])
def test_block_attention(past, rows):
    if not ENGINE.is_file():
        pytest.skip("build the C kernel library first")
    lib = C.CDLL(str(ENGINE))
    kernel = lib.ck_attention_decision_block
    kernel.argtypes = [C.c_void_p] * 4 + [C.c_int] * 7
    kernel.restype = C.c_int
    rng = np.random.default_rng(107)
    capacity, width, stride, heads, kv_heads = 96, 16, 20, 4, 2
    q = rng.normal(size=(heads, rows, stride)).astype("f4")
    k = bf16(rng.normal(size=(kv_heads, capacity, stride)).astype("f4"))
    v = bf16(rng.normal(size=(kv_heads, capacity, stride)).astype("f4"))
    # Unwritten cache positions must never enter the reduction.
    k[:, past + rows:] = 0x7fc0
    v[:, past + rows:] = 0x7fc0
    guard = np.full(q.size + 32, 72, dtype="f4")
    out = guard[16:-16].reshape(q.shape)
    fn = lambda n: kernel(q.ctypes.data, k.ctypes.data, v.ctypes.data, out.ctypes.data,
                          heads, kv_heads, rows, past, n, width, stride)
    assert fn(past + rows - 1) != 0
    assert np.all(guard == 72)
    assert fn(capacity) == 0
    repeated_k = np.repeat(widen(k[:, :past + rows, :width]), heads // kv_heads, axis=0)
    repeated_v = np.repeat(widen(v[:, :past + rows, :width]), heads // kv_heads, axis=0)
    score = q[:, :, :width] @ repeated_k.transpose(0, 2, 1) / np.sqrt(width)
    prob = np.exp(score - score.max(axis=-1, keepdims=True))
    expected = (prob / prob.sum(axis=-1, keepdims=True)) @ repeated_v
    np.testing.assert_allclose(out[:, :, :width], expected, atol=.004, rtol=.004)
    assert np.all(out[:, :, width:] == 0)
    assert np.all(guard[:16] == 72) and np.all(guard[-16:] == 72)


@pytest.mark.parametrize(("rows", "outputs", "width"), [(2, 13, 129), (3, 9, 256), (1, 1, 3)])
def test_accurate_projection_tiles_preserve_fp64_order(rows, outputs, width):
    if not ENGINE.is_file():
        pytest.skip("build the C kernel library first")
    lib = C.CDLL(str(ENGINE))
    kernel = lib.gemm_nt_bf16_accurate_storage_row_range
    kernel.argtypes = [C.c_void_p] * 4 + [C.c_int] * 5
    kernel.restype = None
    rng = np.random.default_rng(17)
    x = rng.normal(size=(rows, width)).astype("f4")
    weights = bf16(rng.normal(size=(outputs, width)).astype("f4"))
    bias = rng.normal(size=outputs).astype("f4")
    y = np.empty((rows, outputs), dtype="f4")
    kernel(x.ctypes.data, weights.ctypes.data, bias.ctypes.data, y.ctypes.data,
           rows, outputs, width, 0, rows)
    wx = widen(weights).astype("f8")
    xx = widen(bf16(x)).astype("f8")
    even = np.zeros((rows, outputs), dtype="f8")
    odd = np.zeros_like(even)
    for col in range(width):
        (odd if col % 2 else even)[:] += xx[:, col:col + 1] * wx[None, :, col]
    expected = widen(bf16(((even + odd) + bias).astype("f4")))
    np.testing.assert_array_equal(y.view("u4"), expected.view("u4"))
