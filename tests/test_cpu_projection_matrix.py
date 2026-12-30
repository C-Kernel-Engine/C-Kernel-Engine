"""Check common-scale fixtures and Q5 prefill against individual dot products."""
import ctypes as ct
from pathlib import Path

import numpy as np
import pytest

from benchmarks.compare_projection_cpu import FORMATS, reference_files, max_error
from tests.projection_cpu_oracle import fixture


@pytest.mark.parametrize('kind', FORMATS)
def test_projection_layout_and_common_scales(kind):
    x, w, expected = fixture(kind, 4, 8, 512)
    sizes = (1024, 512, 512, 272, 176, 144, 176, 210)
    assert w.nbytes == 8*2*sizes[FORMATS.index(kind)]
    assert np.array_equal(expected, expected.astype('f4'))
    if kind.startswith('q'):
        np.testing.assert_array_equal(abs(x.reshape(-1, 32)).max(1), 127/16)


@pytest.mark.parametrize('m,n,k', [(4, 2, 32), (8, 16, 1024), (5, 16, 96), (8, 17, 512)])
def test_q5_native_tiles_match_individual_dot_products(m, n, k):
    library = Path(__file__).resolve().parents[1]/'build/libckernel_engine.so'
    if not library.exists():
        pytest.skip('requires native engine')
    lib = ct.CDLL(str(library))
    dot = lib.vec_dot_q5_0_q8_0
    dot.argtypes = [ct.c_int] + [ct.c_void_p]*3
    dot.restype = None
    gemm = lib.gemm_nt_q5_0_q8_0
    gemm.argtypes = [ct.c_void_p]*4 + [ct.c_int]*3
    gemm.restype = None
    rng = np.random.default_rng(74)
    a, b = [rng.integers(0, 256, (rows, k//32, size), dtype=np.uint8)
            for rows, size in ((m, 34), (n, 22))]
    for data in (a, b):
        data[:, :, :2].view(np.float16)[:] = rng.uniform(-.05, .05, (len(data), k//32, 1))
    expected = np.empty((m, n), np.float32)
    for i in range(m):
        for j in range(n):
            dot(k, expected[i,j:].ctypes.data, b[j].ctypes.data, a[i].ctypes.data)
    for bias in [None, rng.standard_normal(n, dtype=np.float32)]:
        out = np.full(m*n+2, np.nan, np.float32)
        gemm(a.ctypes.data, b.ctypes.data, None if bias is None else bias.ctypes.data,
             out[1:].ctypes.data, m, n, k)
        assert np.isnan(out[[0,-1]]).all()
        assert out[1:-1].tobytes() == (expected if bias is None else expected + bias).tobytes()


@pytest.mark.parametrize("kind", ["q4_k", "q6_k"])
def test_isolated_oracle(tmp_path, kind):
    x, w, expected, diagnostic = fixture(kind, 2, 8, 256, diagnostic=True)
    actual, converted = reference_files(tmp_path, kind, 2, 8, 256)
    assert (tmp_path / "x").read_bytes() == x.tobytes()
    assert (tmp_path / "w").read_bytes() == w.tobytes()
    assert bytes(actual) == expected.tobytes()
    assert (None if converted is None else bytes(converted)) == (
        None if diagnostic is None else diagnostic.tobytes())
    assert max_error(expected.flatten(), actual) == 0
    assert max_error([float("nan")], [0.0]) is None
    assert max_error([1.5], [0.5]) == 1.0
