"""Check Sapphire Rapids providers under Intel SDE with independent dense data."""
import re

import numpy as np
import pytest

from tests.test_v8_quantized_leaf_replay import _activations, _weights


def _run(tmp_path, provider, inputs):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.cross_provider_replay_v8 import replay_cross

    params = []
    call, args = _provider_call("spr", provider, inputs, params)
    return replay_cross(tmp_path, dict(function="ck_spr_leaf", params=params), call,
                        {p["name"]: a for p, a in zip(params, args)}, "sapphirerapids")


@pytest.mark.parametrize("provider", [
    "ck_fp16_to_fp32_avx512",
    "ck_fp32_to_fp16_avx512",
    "gemm_nt_q5_0_q8_0_amx",
    "gemm_nt_q8_0_q8_0_amx",
    "gemm_nt_q8_0_q8_0_avx512",
    "gemm_nt_q8_0_q8_0_vnni",
    "gemm_f16_avx512",
    "gemv_f16_avx512",
    "gemv_f16_backward_avx512",
    "gemv_q4_0_avx512",
    "gemv_q4_0_backward_avx512",
    "gemv_q4_1_avx512",
    "gemm_q4_k_avx512",
    "gemv_q4_k_avx512",
    "gemv_q4_k_backward_avx512",
    "gemv_q5_0_avx512",
    "vec_dot_q5_0_q8_0_avx512",
    "gemv_q5_1_avx512",
    "gemv_q6_k_q8_k_avx512",
    "gemv_q6_k_q8_k_avx512_vbmi",
    "gemv_q8_0_avx512",
    "gemv_q8_0_backward_avx512",
    "vec_dot_q8_0_q8_0_avx512",
])
def test_spr_leaf(tmp_path, provider):
    rng = np.random.default_rng(728)
    if provider.startswith("ck_fp"):
        half = provider.startswith("ck_fp16")
        src = rng.normal(size=71).astype("<f2" if half else "<f4")
        expected = src.astype("<f4" if half else "<f2")
        got = _run(tmp_path, provider, dict(
            src=("const uint16_t *" if half else "const float *", src.tobytes()),
            dst=("float *" if half else "uint16_t *", b"\xff"*expected.nbytes),
            n=("int", len(src))))
        assert got == expected.tobytes()
        return
    nt = provider.startswith("gemm_nt")
    m, n, k = 7, 5, 512
    rows = n if nt else m
    if "f16" in provider:
        w = rng.normal(size=(rows, k)).astype("<f2")
        weights = w.astype("f8")
    else:
        dtype = re.search("q[4568]_[01k]", provider)[0]
        width = 256 if dtype.endswith("_k") else 32
        w, dense = _weights(rng, dtype, rows*k//width)
        weights = dense.reshape(rows, k).astype("f8")
    a, x = _activations(rng, "q8_k" if "q8_k" in provider else "q8_0", max(m, n), k)
    dy = rng.normal(size=m).astype("f4")
    inputs = {key: ("int", value) for key, value in dict(M=m, N=n, K=k, n=k).items()}
    for key in ("vx", "W", "B"):
        inputs[key] = ("const uint16_t *" if "f16" in provider else "const void *", w.tobytes())
    for key in ("vy", "A", "x_q8"):
        inputs[key] = ("const void *", a.tobytes())
    for key, value in dict(X=x, x=x[0], dY=dy).items():
        inputs[key] = ("const float *", value.tobytes())
    product = x.astype("f8") @ weights.T
    if provider.startswith("vec_dot"):
        out, expected = "s", product[0, :1]
    elif nt:
        out, expected = "C", product[:m]
    elif "backward" in provider:
        out, expected = "dX", dy @ weights
    elif provider.startswith("gemm_"):
        out, expected = "Y", product[:n]
    else:
        out, expected = "y", product[0]
    inputs[out] = ("float *", np.full(expected.shape, np.nan, dtype="f4").tobytes())
    actual = np.frombuffer(_run(tmp_path, provider, inputs), "<f4")
    np.testing.assert_allclose(actual, expected.ravel(), rtol=3e-5, atol=3e-5)
