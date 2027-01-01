"""Exercise the block-reduction experiment independently of the adapter."""
import ctypes as ct
from pathlib import Path
import subprocess

import numpy as np
import pytest

from benchmarks.audit_q8_projection import errors, fixture


def test_diagnostic_oracles():
    x, w, original, packed = fixture(8, 16, 256, 75)
    d = w[:, :2].copy().view(np.float16)
    q = w[:, 2:].view(np.int8)
    ref = x.astype(float) @ (q.astype(float) * d).reshape(16, 256).T
    np.testing.assert_array_equal(ref, original)
    assert not np.array_equal(original, packed)
    assert errors(packed, original, packed)['q8_input']['rmse'] == 0
    assert errors(np.array([np.nan]), original, packed) == {'finite': False}


def test_native_block16(tmp_path):
    flags = Path('/proc/cpuinfo').read_text().splitlines()
    features = next((line.split() for line in flags if line.startswith('flags')), [])
    if not {'avx512_vnni', 'avx512bw', 'f16c'} <= set(features):
        pytest.skip('requires AVX-512 VNNI')
    source = """
#include <vector>
#include <cstring>
#include <cstdint>
#include "q8_block16.h"
extern "C" int run(const void *a, const void *w, const float *bias, float *out, int m, int n, int k) {
    return ck_q8_block16(a, w, bias, out, m, n, k);
}
"""
    so = tmp_path/'block.so'
    include = Path(__file__).resolve().parents[1]/'src'/'kernels'
    subprocess.run(['g++', '-O3', '-march=native', '-I', str(include), '-shared', '-fPIC',
                    '-x', 'c++', '-', '-o', str(so)], input=source, text=True, check=True)
    fn = ct.CDLL(str(so)).run
    fn.argtypes = [ct.c_void_p]*4 + [ct.c_int]*3
    fn.restype = ct.c_int
    for shape in [(7, 16, 32), (8, 17, 32), (8, 16, 31), (8, 16, 3104)]:
        assert not fn(None, None, None, None, *shape)
    rng = np.random.default_rng(76)
    for m, n, k in [(8, 16, 256), (32, 48, 1024), (40, 16, 3072), (512, 32, 3072), (128, 64, 2048), (16, 16, 3072)]:
        def blocks(rows):
            raw = rng.integers(-128, 128, (rows, k//32, 34), dtype=np.int8)
            raw[:, :, :2].view(np.float16)[:] = rng.uniform(-1, 1, (rows, k//32, 1))
            return raw

        a, w = blocks(m), blocks(n)
        expected = np.zeros((m, n), dtype=np.float32)
        for b in range(k//32):
            dot = a[:, b, 2:].astype(np.int32) @ w[:, b, 2:].astype(np.int32).T
            da, dw = [v[:, b, :2].view(np.float16).astype(float) for v in (a, w)]
            expected = (expected + dot * (da * dw.T)).astype(np.float32)
        out = np.full(m*n+2, np.nan, dtype=np.float32)
        for bias in (None, rng.standard_normal(n).astype(np.float32)):
            out.fill(np.nan)
            assert fn(a.ctypes.data, w.ctypes.data, None if bias is None else bias.ctypes.data,
                      out[1:].ctypes.data, m, n, k)
            assert np.isnan(out[[0,-1]]).all()
            ref = expected if bias is None else expected + bias
            np.testing.assert_array_equal(out[1:-1], ref.ravel())
