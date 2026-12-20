"""Test both registered causal FP32-query entries against independent tensor math."""
import ctypes as C
from pathlib import Path
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def engine():
    subprocess.run(["make", "-s", "build/libckernel_engine.so"], cwd=ROOT, check=True)
    return C.CDLL(str(ROOT / "build/libckernel_engine.so"))


@pytest.mark.parametrize("dim", [7, 64, 96, 128])
@pytest.mark.parametrize("prescale", [False, True])
def test_causal_fp32_query_strided(engine, dim, prescale):
    import torch

    h, g, t, capacity, width = 4, 2, 17, 23, dim + 3
    rng = np.random.default_rng(6119)
    q = rng.standard_normal((h, t, width), dtype=np.float32)
    k, v = rng.standard_normal((2, g, capacity, width), dtype=np.float32)
    k[:, t:] = np.nan
    v[:, t:] = np.nan
    query = torch.from_numpy(q[:, :, :dim])
    keys, values = [torch.from_numpy(x[:, :t, :dim]).half().float().repeat_interleave(h // g, 0)
                    for x in (k, v)]
    mask = torch.ones(t, t, dtype=torch.bool).triu(1)
    scale = np.float32(1) / np.sqrt(np.float32(dim))
    scores = (query * scale) @ keys.transpose(1, 2) if prescale else (query @ keys.transpose(1, 2)) * scale
    expected = (scores.masked_fill(mask, -torch.inf).softmax(-1) @ values).numpy()
    scratch = np.empty((2, *k.shape), dtype=np.float32)
    result = np.full_like(q, np.nan)
    prefill = engine.attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_workspace
    decode = engine.attention_forward_decode_head_major_gqa_flash_f16kv_fp32
    if prescale:
        prefill = engine.attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_prescale_workspace
        decode = engine.attention_forward_decode_head_major_gqa_flash_f16kv_fp32_prescale
    decode.argtypes = [C.c_void_p] * 4 + [C.c_int] * 6
    prefill.argtypes = decode.argtypes + [C.c_void_p, C.c_size_t]
    prefill.restype = decode.restype = None
    prefill(q.ctypes.data, k.ctypes.data, v.ctypes.data, result.ctypes.data,
            h, g, t, dim, width, capacity, scratch.ctypes.data, scratch.nbytes)
    np.testing.assert_allclose(result[:, :, :dim], expected, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(result[:, :, dim:], 0)
    for i in range(t):
        row = np.ascontiguousarray(q[:, i])
        actual = np.full_like(row, np.nan)
        decode(row.ctypes.data, k.ctypes.data, v.ctypes.data, actual.ctypes.data,
               h, g, i + 1, capacity, dim, width)
        np.testing.assert_allclose(actual[:, :dim], expected[:, i], atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(actual[:, dim:], 0)


def test_factored_recursive_theta(engine):
    n, width = 51, 64
    factors = np.linspace(1, 8, width // 2, dtype=np.float32)
    c, s = np.zeros((2, n, width // 2), dtype=np.float32)
    fn = engine.rope_precompute_cache_factored_llama_cpu
    fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_float, C.c_int, C.c_char_p, C.c_float, C.c_void_p]
    fn.restype = None
    fn(c.ctypes.data, s.ctypes.data, n, width, 500000, width, b"none", 1, factors.ctypes.data)
    step = np.float32(500000 ** (-2 / width))
    theta = np.arange(n, dtype=np.float32)
    for i, factor in enumerate(factors):
        np.testing.assert_allclose(c[:, i], np.cos(theta / factor), atol=1e-7, rtol=0)
        np.testing.assert_allclose(s[:, i], np.sin(theta / factor), atol=1e-7, rtol=0)
        theta *= step
