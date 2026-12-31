"""Generated diagnostic calls for dense layouts and floating-point storage."""
import numpy as np
import pytest


def _bf16(x):
    bits = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype("<u2")


def _rounded(x):
    return (_bf16(x).astype("<u4") << 16).view("<f4")


@pytest.mark.parametrize("provider", [
    "gemm_blocked_serial",
    "gemm_nt_bf16",
    "gemm_nt_bf16_accurate_storage",
    "gemm_nt_bf16_bf16_storage",
    "gemm_nt_bf16_native_bf16_storage",
    "gemm_nt_bf16_prefill_shape_safe_bf16_storage",
    "gemm_nt_f32_llama_production",
    "gemm_nt_fp32_exact",
    "gemv_bf16",
    "gemv_bf16_bf16_storage",
    "ck_fp16_to_fp32_avx",
    "ck_fp32_to_fp16_avx",
    "gemm_bias_gelu_fused",
    "gemm_bias_relu_fused",
    "gemm_bias_silu_fused",
    "gemm_swiglu_fused",
    "gemm_avx512_parallel",
    "gemm_fine_grained_parallel",
    "gemm_naive_parallel",
    "gemm_nn_avx512",
    "gemm_nn_avx512_probe",
    "gemm_nn_blocked",
    "gemm_nn_parallel",
    "gemm_nn_simd",
    "gemm_nt_f32_llama_production_native",
    "gemm_nt_f32_llama_production_output_range",
    "gemm_tn_avx512",
    "gemm_tn_blocked",
    "gemm_tn_parallel",
    "gemm_bf16_fp32out",
    "gemm_blocked_serial_bf16",
    "gemm_nn_bf16",
    "gemm_nt_bf16_native",
    "gemm_nt_bf16_accurate_storage_native",
    "gemm_nt_bf16_accurate_storage_row_range",
    "gemm_nt_bf16_bf16_storage_native",
    "gemm_nt_bf16_bf16_storage_row_range",
    "gemm_nt_bf16_prefill_shape_safe_bf16_storage_native",
    "gemm_nt_bf16_row_range",
    "gemm_tn_bf16",
    "gemv_bf16_native",
    "gemv_bf16_bf16_storage_native",
    "convert_f16_to_f32",
    "convert_f32_to_f16",
    "gemm_f16",
    "gemm_f16_backward",
    "gemm_f16_ref",
    "gemv_f16",
    "gemv_f16_backward",
    "gemv_f16_backward_ref",
    "gemv_f16_ref",
    "gemm_microkernel",
    "gemm_microkernel_blocked",
    "gemm_microkernel_blocked_bt",
    "gemm_microkernel_packed",
])
def test_dense_leaf(tmp_path, provider, monkeypatch):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    monkeypatch.setenv("CK_NUM_THREADS", "2")
    name = provider.removesuffix("_native")
    rng = np.random.default_rng(523)
    m, n, k = 7, 11, 37
    dims = dict(M=m, N=n, K=k, count=k, n=k, B_transposed=0,
                row_begin=1, row_end=m-1, output_begin=3, output_end=m*n-2)
    inputs = {field: ("size_t" if field == "count" else "int", value)
              for field, value in dims.items()}
    fp, u16 = "const float *", "const uint16_t *"

    def data(*shape):
        return rng.integers(-40, 41, shape).astype("f4") / 64

    output = "C"
    if name.startswith(("convert_", "ck_fp")):
        values = rng.normal(size=k).astype("f4")
        packed = values.astype("<f2").view("<u2")
        output = "dst"
        if "16_to_f" in name:
            inputs["src"] = (u16, packed)
            expected = packed.view("<f2").astype("f4")
        else:
            inputs["src"] = (fp, values)
            expected = packed
    elif "_f16" in name:
        w = rng.normal(size=(m, k)).astype("<f2")
        inputs["W"] = (u16, w.view("<u2"))
        vector = name.startswith("gemv")
        if "backward" in name:
            grad = data(m) if vector else data(n, m)
            inputs["dY"] = (fp, grad)
            output, expected = "dX", grad.astype("f8") @ w.astype("f8")
        else:
            x = data(k) if vector else data(n, k)
            inputs["x" if vector else "X"] = (fp, x)
            output = "y" if vector else "Y"
            expected = x.astype("f8") @ w.astype("f8").T
    elif name.startswith("gemv_bf16"):
        x, w = data(k), data(m, k)
        bits = _bf16(w)
        inputs.update(x=(fp, x), W=("const void *", bits.ctypes.data))
        output, expected = "y", w.astype("f8") @ x
        if name.endswith("storage"):
            expected = _rounded(expected)
    else:
        a, b, bias = data(m, k), data(k, n), data(n)
        expected = a.astype("f8") @ b
        if "microkernel" not in name:
            expected += bias
        if name.startswith("gemm_tn"):
            a = a.T.copy()
        elif not (name.startswith("gemm_nn") or "microkernel" in name and not name.endswith("_bt")):
            b = b.T.copy()
        if name.startswith("gemm_nt_bf16"):
            if name == "gemm_nt_bf16_prefill_shape_safe_bf16_storage":
                scratch = np.zeros((m, k), "u2")
                inputs.update(a_bf16=("uint16_t *", scratch), a_bf16_bytes=("size_t", scratch.nbytes))
            bits = _bf16(b)
            inputs.update(A=(fp, a), B=("const void *", bits.ctypes.data), bias=(fp, bias))
            if "storage" in name:
                expected = _rounded(expected)
        elif "bf16" in name:
            inputs.update(A=(u16, _bf16(a)), B=(u16, _bf16(b)), bias=(fp, bias))
            if not name.endswith("fp32out"):
                inputs["bias"] = (u16, _bf16(bias))
                expected = _bf16(expected)
        elif name == "gemm_swiglu_fused":
            up, offset = data(n, k), data(n)
            inputs.update(x=(fp, a), W_gate=(fp, b), W_up=(fp, up),
                          b_gate=(fp, bias), b_up=(fp, offset))
            output = "output"
            expected = expected / (1 + np.exp(-expected)) * (a.astype("f8") @ up.T + offset)
        else:
            inputs.update(A=(fp, a), B=(fp, b), bias=(fp, bias))
            if "relu" in name:
                expected = np.maximum(expected, 0)
            elif "silu" in name or "gelu" in name:
                slope = 1.702 if "gelu" in name else 1
                expected /= 1 + np.exp(-slope * expected)
        if name.endswith("row_range"):
            expected[[0, -1]] = np.nan
        if name.endswith("output_range"):
            expected.flat[:3] = expected.flat[-2:] = np.nan
    raw = expected.dtype == np.uint16
    dst = np.full(expected.shape, 0xffff if raw else np.nan, dtype="u2" if raw else "f4")
    inputs[output] = ("uint16_t *" if raw else "float *", dst)
    params = []
    call, args = _provider_call("dense", provider, inputs, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_dense_replay", "params": params}, [call],
        mode="backward" if "backward" in name else "prefill", provider_warnings="report",
        target_isa="avx_f16c" if name.endswith("_avx") else "portable")
    assert run(*args) == 0
    if raw:
        np.testing.assert_array_equal(dst, expected)
    else:
        np.testing.assert_allclose(dst, expected, atol=1e-6, rtol=1e-5)
