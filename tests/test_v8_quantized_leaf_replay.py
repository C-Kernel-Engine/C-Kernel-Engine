"""Independent dense oracles for generated projections and their input adjoints."""
import re

import numpy as np
import pytest


def _weights(rng, dtype, count):
    from tests.test_v8_intellect3_gguf import q4_k_blocks, q5_0_blocks
    from tests.test_v8_intellect3_decoder_block import q5_k_blocks
    from tests.test_v8_intellect3_routed_mlp import q8_0_blocks
    from tests.test_v8_q3_k_projection import q5_1_blocks

    factories = {"q4_k": q4_k_blocks, "q5_k": q5_k_blocks,
                 "q5_0": q5_0_blocks, "q5_1": q5_1_blocks, "q8_0": q8_0_blocks}
    if dtype == "q6_k":
        # Independently vary both high planes and all sixteen signed subscales.
        z = rng.integers(0, 64, (count, 2, 4, 32), dtype="u1")
        lo = (z[:, :, :2] & 15) | (z[:, :, 2:] << 4)
        hi = ((z >> 4) << np.arange(0, 8, 2, dtype="u1")[None, None, :, None]).sum(
            axis=2, dtype="u1")
        sc = rng.integers(-8, 9, (count, 16), dtype="i1")
        d = np.full((count, 1), 2**-13, dtype="<f2")
        payload = np.column_stack((lo.reshape(count, 128), hi.reshape(count, 64),
                                   sc.view("u1"), d.view("u1")))
        return payload, (z.reshape(count, 256).astype("f8") - 32) * sc.repeat(16, axis=1) * d
    if dtype in factories:
        return factories[dtype](rng, count)
    assert dtype in ("q4_0", "q4_1")
    codes = rng.integers(0, 16, (count, 32), dtype="u1")
    scale = rng.integers(1, 6, (count, 1)).astype("<f2") / np.float16(128)
    offset = -8 * scale
    header = [scale.view("u1")]
    if dtype == "q4_1":
        offset = rng.integers(-4, 4, (count, 1)).astype("<f2") / np.float16(16)
        header.append(offset.view("u1"))
    return (np.column_stack(header + [codes[:, :16] | (codes[:, 16:] << 4)]),
            scale.astype("f8") * codes + offset)


def _activations(rng, dtype, rows, k):
    width = 256 if dtype == "q8_k" else 32
    codes = rng.integers(-60, 60, (rows * k // width, width), dtype="i1")
    scale = rng.integers(1, 5, (len(codes), 1)).astype("<f4") / 256
    dense = (codes * scale).reshape(rows, k)
    if dtype == "q8_k":
        sums = codes.reshape(len(codes), 16, 16).sum(axis=-1, dtype="<i2")
        return np.column_stack([scale.view("u1"), codes.view("u1"), sums.view("u1")]), dense
    fields = [scale.astype("<f2").view("u1")]
    if dtype == "q8_1":
        fields.append((scale * codes.sum(axis=1, keepdims=True)).astype("<f2").view("u1"))
    return np.column_stack(fields + [codes.view("u1")]), dense


CASES = [
    ("gemm_nt_q4_k", "q4_k", "fp32", "portable"),
    ("gemm_nt_q4_k_q8_k", "q4_k", "q8_k", "portable"),
    ("gemm_nt_q4_k_q8_k_decode_m2", "q4_k", "q8_k", "portable"),
    ("gemm_nt_q5_0", "q5_0", "fp32", "portable"),
    ("gemm_nt_q5_0_q8_0", "q5_0", "q8_0", "portable"),
    ("gemm_nt_q5_1", "q5_1", "fp32", "portable"),
    ("gemm_nt_q5_k", "q5_k", "fp32", "portable"),
    ("gemm_nt_q6_k", "q6_k", "fp32", "portable"),
    ("gemm_nt_q6_k_q8_k", "q6_k", "q8_k", "portable"),
    ("gemm_nt_q8_0", "q8_0", "fp32", "portable"),
    ("gemm_nt_q8_0_q8_0", "q8_0", "q8_0", "portable"),
    ("gemm_nt_q8_0_q8_0_contract", "q8_0", "fp32", "portable"),
    ("gemv_fused_q5_0_bias", "q5_0", "fp32", "portable"),
    ("gemv_fused_q8_0_bias", "q8_0", "fp32", "portable"),
    ("gemv_q4_k", "q4_k", "fp32", "portable"),
    ("gemv_q4_k_q8_k", "q4_k", "q8_k", "portable"),
    ("gemv_q5_0", "q5_0", "fp32", "portable"),
    ("gemv_q5_0_q8_0", "q5_0", "q8_0", "portable"),
    ("gemv_q6_k", "q6_k", "fp32", "portable"),
    ("gemv_q6_k_q8_k", "q6_k", "q8_k", "portable"),
    ("gemv_q8_0", "q8_0", "fp32", "portable"),
    ("gemv_q8_0_q8_0", "q8_0", "q8_0", "portable"),
    ("gemv_q8_0_q8_0_contract", "q8_0", "fp32", "portable"),
    ("gemm_nt_q5_0_q8_0_ref", "q5_0", "q8_0", "portable"),
    ("gemm_nt_q8_0_q8_0_avx2", "q8_0", "q8_0", "avx2_fma"),
    ("gemm_nt_q8_0_q8_0_m2n4", "q8_0", "q8_0", "portable"),
    ("gemm_nt_q8_0_q8_0_m2n4_tile", "q8_0", "q8_0", "portable"),
    ("gemm_nt_q8_0_q8_0_ref", "q8_0", "q8_0", "portable"),
    ("gemm_nt_q4_0", "q4_0", "fp32", "portable"),
    ("gemm_q4_0", "q4_0", "fp32", "portable"),
    ("gemv_q4_0", "q4_0", "fp32", "portable"),
    ("gemv_q4_0_backward", "q4_0", "fp32", "portable"),
    ("gemv_q4_0_backward_ref", "q4_0", "fp32", "portable"),
    ("gemv_q4_0_ref", "q4_0", "fp32", "portable"),
    ("gemm_nt_q4_1", "q4_1", "fp32", "portable"),
    ("gemm_q4_1", "q4_1", "fp32", "portable"),
    ("gemv_q4_1", "q4_1", "fp32", "portable"),
    ("gemv_q4_1_backward", "q4_1", "fp32", "portable"),
    ("gemv_q4_1_backward_ref", "q4_1", "fp32", "portable"),
    ("gemv_q4_1_ref", "q4_1", "fp32", "portable"),
    ("gemm_q4_k", "q4_k", "fp32", "portable"),
    ("gemm_q4_k_ref", "q4_k", "fp32", "portable"),
    ("gemv_q4_k_avx", "q4_k", "fp32", "avx2_fma"),
    ("gemv_q4_k_backward", "q4_k", "fp32", "portable"),
    ("gemv_q4_k_backward_ref", "q4_k", "fp32", "portable"),
    ("gemv_q4_k_ref", "q4_k", "fp32", "portable"),
    ("gemm_nt_q4_k_q8_k_native", "q4_k", "q8_k", "portable"),
    ("gemm_q4_k_q8_k", "q4_k", "q8_k", "portable"),
    ("gemm_q4_k_q8_k_ref", "q4_k", "q8_k", "portable"),
    ("gemv_q4_k_q8_k_native", "q4_k", "q8_k", "portable"),
    ("gemv_q4_k_q8_k_parallel", "q4_k", "q8_k", "portable"),
    ("gemv_q4_k_q8_k_ref", "q4_k", "q8_k", "portable"),
    ("gemm_nt_q5_0_q8_0_unroll_avx", "q5_0", "q8_0", "avx2_fma"),
    ("gemv_q5_0_avx2", "q5_0", "fp32", "avx2_fma"),
    ("vec_dot_q5_0_q8_0_avx", "q5_0", "q8_0", "avx2_fma"),
    ("vec_dot_q5_0_q8_0_sse", "q5_0", "q8_0", "avx2_fma"),
    ("gemm_nt_q5_0_sse", "q5_0", "fp32", "avx2_fma"),
    ("gemm_nt_q5_0_sse_v2", "q5_0", "fp32", "avx2_fma"),
    ("gemm_nt_q5_1_native", "q5_1", "fp32", "portable"),
    ("gemm_q5_1", "q5_1", "fp32", "portable"),
    ("gemv_q5_1_native", "q5_1", "fp32", "portable"),
    ("gemv_q5_1_backward", "q5_1", "fp32", "portable"),
    ("gemv_q5_1_backward_ref", "q5_1", "fp32", "portable"),
    ("gemv_q5_1_ref", "q5_1", "fp32", "portable"),
    ("gemm_nt_q5_1_q8_1", "q5_1", "fp32", "portable"),
    ("gemm_nt_q5_1_q8_1_m2", "q5_1", "fp32", "portable"),
    ("gemm_nt_q5_1_q8_1_m4", "q5_1", "fp32", "portable"),
    ("gemm_nt_q5_1_q8_1_m8", "q5_1", "fp32", "portable"),
    ("gemm_nt_q5_1_q8_1_ref", "q5_1", "q8_1", "portable"),
    ("gemv_q5_1_q8_1_ref", "q5_1", "q8_1", "portable"),
    ("gemm_nt_q5_k_native", "q5_k", "fp32", "portable"),
    ("gemm_nt_q5_k_q8_k", "q5_k", "q8_k", "portable"),
    ("gemm_nt_q5_k_q8_k_m2", "q5_k", "fp32", "portable"),
    ("gemm_nt_q5_k_q8_k_ref", "q5_k", "q8_k", "portable"),
    ("gemm_nt_q5_k_ref", "q5_k", "fp32", "portable"),
    ("gemm_nt_q5_k_slab", "q5_k", "fp32", "portable"),
    ("gemv_q5_k_q8_k", "q5_k", "q8_k", "portable"),
    ("gemv_q5_k_q8_k_ref", "q5_k", "q8_k", "portable"),
    ("gemv_q5_k_ref", "q5_k", "fp32", "portable"),
    ("gemm_nt_q6_k_ref", "q6_k", "fp32", "portable"),
    ("gemm_q6_k", "q6_k", "fp32", "portable"),
    ("gemm_nt_q6_k_q8_k_m2", "q6_k", "q8_k", "portable"),
    ("gemm_nt_q6_k_q8_k_m4_tile", "q6_k", "q8_k", "portable"),
    ("gemm_nt_q6_k_q8_k_tile", "q6_k", "q8_k", "portable"),
    ("gemm_nt_q6_k_q8_k_tiled", "q6_k", "q8_k", "portable"),
    ("gemm_nt_q6_k_q8_k_tiled_parity", "q6_k", "q8_k", "portable"),
    ("gemm_nt_q6_k_q8_k_tiled_parity_tile", "q6_k", "q8_k", "portable"),
    ("gemm_q6_k_q8_k", "q6_k", "q8_k", "portable"),
    ("gemv_q6_k_q8_k_avx2", "q6_k", "q8_k", "avx2_fma"),
    ("gemv_q6_k_q8_k_checked_cpu", "q6_k", "q8_k", "portable"),
    ("gemv_q6_k_q8_k_parallel", "q6_k", "q8_k", "portable"),
    ("gemv_q6_k_q8_k_parallel_simd", "q6_k", "q8_k", "portable"),
    ("gemv_q6_k_q8_k_ref", "q6_k", "q8_k", "portable"),
    ("gemv_q6_k_q8_k_sse", "q6_k", "q8_k", "avx2_fma"),
    ("vec_dot_q6_k_q8_k", "q6_k", "q8_k", "portable"),
    ("gemm_nt_q6_k_sse", "q6_k", "fp32", "avx2_fma"),
    ("gemm_q8_0", "q8_0", "fp32", "portable"),
    ("gemm_q8_0_q8_0_m2n4", "q8_0", "q8_0", "portable"),
    ("gemm_q8_0_q8_0_m2n4_strided", "q8_0", "q8_0", "portable"),
    ("gemv_q8_0_avx2", "q8_0", "fp32", "avx2_fma"),
    ("gemv_q8_0_backward", "q8_0", "fp32", "portable"),
    ("gemv_q8_0_backward_ref", "q8_0", "fp32", "portable"),
    ("gemv_q8_0_parallel_simd", "q8_0", "fp32", "portable"),
    ("gemv_q8_0_q8_0_parallel", "q8_0", "q8_0", "portable"),
    ("gemv_q8_0_q8_0_parallel_simd", "q8_0", "q8_0", "portable"),
    ("gemv_q8_0_q8_0_x4", "q8_0", "q8_0", "portable"),
    ("gemv_q8_0_ref", "q8_0", "fp32", "portable"),
    ("gemv_q8_0_sse", "q8_0", "fp32", "avx2_fma"),
    ("vec_dot_q8_0_q8_0", "q8_0", "q8_0", "portable"),
    ("vec_dot_q8_0_q8_0_avx2", "q8_0", "q8_0", "avx2_fma"),
    ("vec_dot_q8_0_q8_0_ref", "q8_0", "q8_0", "portable"),
    ("gemm_nt_q8_0_q8_0_avx", "q8_0", "q8_0", "avx_f16c"),
    ("gemv_q5_0_avx", "q5_0", "fp32", "avx_f16c"),
    ("gemv_q6_k_q8_k_avx", "q6_k", "q8_k", "avx_f16c"),
    ("gemv_q8_0_avx", "q8_0", "fp32", "avx_f16c"),
    ("vec_dot_q8_0_q8_0_avx", "q8_0", "q8_0", "avx_f16c"),
    ("vec_dot_q8_0_q8_0_sse", "q8_0", "q8_0", "sse42"),
]


@pytest.mark.parametrize("provider,weight,activation,isa", CASES, ids=[case[0] for case in CASES])
def test_quantized_leaf(tmp_path, provider, weight, activation, isa):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    rng = np.random.default_rng(728)
    name = provider.removesuffix("_native")
    nt = name.startswith(("gemm_nt", "gemm_q8_0_q8_0_m2n4"))
    fixed = re.search(r"_m([248])$", name)
    width = 256 if weight.endswith("_k") else 32
    m, n, k = int(fixed[1]) if fixed else 7, 5, width * 3
    if name == "gemm_nt_q5_0_sse_v2":
        k = 512
    rows = n if nt else m
    w, dense = _weights(rng, weight, rows * k // width)
    weights = dense.reshape(rows, k).astype("f8")
    a, x = _activations(rng, activation, max(m, n), k)
    if activation == "fp32":
        # Explicit extremes let the on-the-fly Q8 quantizers represent each value exactly.
        x = rng.integers(-60, 60, x.shape).astype("f4") / 128
        x[:, ::width] = -127 / 128 if width == 256 or name == "gemm_nt_q5_0_sse_v2" else 127 / 128
    bias = rng.normal(size=n if nt else m).astype("f4")
    dy = rng.normal(size=m).astype("f4")
    dims = dict(M=m, N=n, K=k, rows=m, width=k, n=k, ith=1, nth=3, ldc=n+3,
                m0=1, m1=m-1, n0=1, n1=n-1)
    bindings = {key: ("int", value) for key, value in dims.items()}
    for key in ("vx", "B", "B_q5", "weights", "W"):
        bindings[key] = ("const void *", w.ctypes.data)
    for key in ("vy", "A_q8", "X_q8", "input", "x_q8", "A"):
        bindings[key] = ("const void *", a.ctypes.data)
    if activation == "fp32":
        bindings["A"] = ("const float *", x)
    for key, value in dict(X=x, x=x[0], dY=dy, bias=bias).items():
        bindings[key] = ("const float *", value)
    if name == "gemm_nt_q5_k":
        scratch = np.zeros(m * k * 4, "u1")
        bindings.update(scratch=("void *", scratch.ctypes.data), scratch_bytes=("size_t", scratch.nbytes))
    product = x.astype("f8") @ weights.T
    if name.startswith("vec_dot"):
        out, expected = "s", product[0, :1]
    elif nt:
        out, expected = "C", product[:m].copy()
        if name not in ("gemm_nt_q5_0_q8_0_ref", "gemm_nt_q8_0_q8_0_ref",
                        "gemm_nt_q8_0_q8_0_avx", "gemm_nt_q8_0_q8_0_avx2") and not name.startswith("gemm_q8_0_q8_0_"):
            expected += bias
        if name.startswith("gemm_nt_q6_k") and name.endswith("_tile"):
            expected[[0, -1]] = expected[:, [0, -1]] = np.nan
        elif name.endswith(("_tile", "_strided")):
            expected = np.pad(expected, ((0, 0), (0, 3)), constant_values=np.nan)
    elif "backward" in name:
        out, expected = "dX", dy @ weights
    elif name.startswith("gemm_"):
        out, expected = "Y", product[:n]
    else:
        out, expected = ("out" if "checked" in name else "y"), product[0]
        if name.startswith("gemv_fused_"):
            expected += bias
        if "parallel" in name:
            expected[:3] = expected[6:] = np.nan
    output = np.full(expected.shape, np.nan, dtype="f4")
    bindings[out] = ("float *", output)
    params = []
    call, args = _provider_call("projection", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_projection", "params": params}, [call],
        mode="backward" if "backward" in name else "decode" if name.endswith("_decode_m2") else "prefill",
        provider_warnings="report", target_isa=isa)
    assert run(*args) == 0
    np.testing.assert_allclose(output, expected, atol=1e-6, rtol=1e-5)
