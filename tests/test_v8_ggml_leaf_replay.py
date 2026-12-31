"""Check the GGML diagnostic adapters against independent dense arithmetic."""
import ctypes
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def ggml_cpu():
    root = Path(__file__).resolve().parents[1]
    path = root / "third_party/oracles/llama.cpp/build/bin/libggml-cpu.so"
    return ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


@pytest.mark.parametrize("provider", [
    "ck_attention_full_ggml_graph_oracle_multihead",
    "ck_attention_head_full_ggml_graph_oracle_regular",
    "ck_gemm_nt_f16_ggml_oracle",
])
def test_ggml_leaf(tmp_path, provider, ggml_cpu):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    rng = np.random.default_rng(982)

    def data(*shape):
        return (rng.integers(-8, 9, shape) / 16).astype("f4")

    if "gemm" in provider:
        a, b, bias = data(3, 64), data(7, 64).astype("f2"), data(7)
        expected = a.astype("f8") @ b.T + bias
        bindings = dict(A=("const float *", a), B=("const void *", b.ctypes.data),
                        bias=("const float *", bias), M=("int", 3), N=("int", 7), K=("int", 64))
        output = "C"
    else:
        multi = "multihead" in provider
        h, n, d = 3 if multi else 1, 7, 16
        q, k, v = data(3, h, n, d)
        scores = q.astype("f8") @ k.transpose(0, 2, 1) / 4
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        expected = (p / p.sum(axis=-1, keepdims=True)) @ v
        suffix = "" if multi else "_head"
        bindings = {key + suffix: ("const float *", array) for key, array in zip("qkv", (q, k, v))}
        bindings.update(num_heads=("int", h), num_kv_heads=("int", h), head_dim=("int", d),
                        aligned_head_dim=("int", d), kv_stride_tokens=("int", n),
                        num_tokens=("int", n), scale=("float", .25))
        output = "output" if multi else "out_head"
    actual = np.full_like(expected, np.nan, dtype="f4")
    bindings[output] = "float *", actual
    params = []
    call, args = _provider_call("oracle", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_ggml_leaf", "params": params}, [call], provider_warnings="report")
    # GGML parity helpers return one on success and zero when unavailable.
    assert run(*args) == 1
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
