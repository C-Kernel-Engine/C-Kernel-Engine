"""Check Q4_K batch dispatch against the public GEMV on identical packed blocks."""
import ctypes as ct
import os
from pathlib import Path

import numpy as np


def _library():
    default = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"
    return ct.CDLL(str(os.environ.get("CK_Q4_BATCH_LIB", default)))


def test_batch_reuse():
    lib = _library()
    gemm = lib.gemm_nt_q4_k_q8_k
    gemv = lib.gemv_q4_k_q8_k
    gemm.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
    gemv.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2
    gemm.restype = gemv.restype = None
    rng = np.random.default_rng(1885)
    for rows, cols, depth in [(1, 17, 256), (2, 15, 512), (15, 32, 1024),
                              (16, 16, 256), (17, 33, 5120), (32, 1025, 1024),
                              (128, 64, 6144), (129, 65, 6144)]:
        blocks = depth // 256
        w = rng.integers(256, size=(cols, blocks, 144), dtype=np.uint8)
        w[:, :, :4].view(np.float16)[:] = rng.uniform(-1, 1, (cols, blocks, 2))
        x = rng.integers(256, size=(rows, blocks, 292), dtype=np.uint8)
        x[:, :, :4].view(np.float32)[:] = rng.uniform(-1, 1, (rows, blocks, 1))
        qs = x[:, :, 4:260].view(np.int8).reshape(rows, blocks, 16, 16)
        x[:, :, 260:].view(np.int16)[:] = qs.sum(axis=-1)
        expected = np.empty((rows, cols), dtype=np.float32)
        for dst, src in zip(expected, x):
            gemv(dst.ctypes.data, w.ctypes.data, src.ctypes.data, cols, depth)
        for bias in (None, rng.standard_normal(cols).astype(np.float32)):
            guarded = np.full(rows * cols + 2, np.nan, dtype=np.float32)
            out = guarded[1:-1].reshape(rows, cols)
            gemm(x.ctypes.data, w.ctypes.data, None if bias is None else bias.ctypes.data,
                 out.ctypes.data, rows, cols, depth)
            assert np.isnan(guarded[[0, -1]]).all()
            ref = expected if bias is None else expected + bias
            np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32),
                                          err_msg=str((rows, cols, depth)))


def test_strict_batch_reuse():
    lib = _library()
    previous = lib.ck_strict_parity_enabled()
    try:
        lib.ck_set_strict_parity(1)
        test_batch_reuse()
    finally:
        lib.ck_set_strict_parity(previous)


if __name__ == "__main__":
    test_batch_reuse()
    test_strict_batch_reuse()
