"""Check block payloads and prepared projections with independent integer codes."""
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_quantized_leaf_replay import _weights, _activations


def _prepared(rng, bits, count):
    # Construct both layouts from logical codes, without calling a C packer.
    d = np.full((count, 1), 2**-12, dtype="<f2")
    if bits == 6:
        z = rng.integers(0, 64, (count, 2, 4, 32), dtype="u1")
        lo = (z[:, :, :2] & 15) | (z[:, :, 2:] << 4)
        hi = ((z >> 4) << np.arange(0, 8, 2, dtype="u1")[None, None, :, None]).sum(2, dtype="u1")
        scales = rng.integers(-8, 9, (count, 16), dtype="i1")
        codes = z.reshape(count, 256)
        raw = np.column_stack([lo.reshape(count, -1), hi.reshape(count, -1),
                               scales.view("u1"), d.view("u1")])
        packed = np.column_stack([d.view("u1"), scales.view("u1"), codes])
        return raw, packed, (codes.astype("f8") - 32) * scales.repeat(16, axis=1) * d

    raw, dense = _weights(rng, "q5_k", count)
    raw = raw.reshape(count, 176)
    small, minimum, upper = np.split(raw[:, 4:16], 3, axis=1)
    scales = np.column_stack([small & 63, (upper & 15) | ((small >> 6) << 4)])
    mins = np.column_stack([minimum & 63, (upper >> 4) | ((minimum >> 6) << 4)])
    high = np.unpackbits(raw[:, 16:48, None], axis=2, bitorder="little").transpose(0, 2, 1)
    low = raw[:, 48:].reshape(count, 4, 32)
    codes = (np.stack([low & 15, low >> 4], axis=2).reshape(count, 8, 32) | (high << 4))
    packed = np.column_stack([raw[:, :4], scales, mins, codes.reshape(count, -1)])
    return raw, packed, dense


def _q8(x, absolute=False):
    x = x.reshape(-1, 256).astype("f4")
    peaks = x[np.arange(len(x)), np.abs(x).argmax(1)][:, None]
    if absolute:
        peaks = np.abs(peaks)
    inv = np.divide(-127, peaks, out=np.zeros_like(peaks), where=peaks != 0)
    scale = np.divide(1, inv, out=np.zeros_like(inv), where=inv != 0)
    codes = np.rint(x * inv).astype("i1")
    sums = codes.reshape(-1, 16, 16).sum(2, dtype="<i2")
    return np.column_stack([scale.view("u1"), codes.view("u1"), sums.view("u1")])


def _reference(name, rng, dims, given):
    m, n, k = 5, 9, 512
    if "contract_m2" in name:
        m = 2
    dims.update(M=m, N=n, K=k, m=m, k=k, ith=0, nth=1, tokens=m, num_rows=m,
                embed_dim=64, num_heads=2, head_dim=32, n_begin=1, n_end=n-1,
                m0=1, m1=m-1, n0=1, n1=n-1, dim=k, d_model=k, aligned_embed_dim=k, eps=1e-5)

    def data(*shape):
        return (rng.integers(-60, 61, shape) / 256).astype("f4")

    if "prepare" in name:
        raw, packed, w = _prepared(rng, 5 if "q5" in name else 6, n*k//256)
        if name.startswith("ck_"):
            given["src"] = raw
            return dict(dst=packed)
        given["B_prepared"] = packed
        bias = given["bias"] = data(n)
        if "q8" in name:
            given["A_q8"], a = _activations(rng, "q8_k", m, k)
        else:
            a = given["A"] = data(m, k)
            a[:, ::256] = -127/256
        expected = a @ w.reshape(n, k).astype("f8").T + bias
        if "tile" in name:
            expected[[0, -1]] = np.nan
        if "tile" in name or "nrange" in name:
            expected[:, [0, -1]] = np.nan
        return dict(C=expected)

    if "head_major" in name:
        x = given["attn_out"] = data(2, m, 32)
        bias = given["bias"] = data(64)
        given["wo"], w = _weights(rng, "q5_0" if "q5" in name else "q8_0", 128)
        return dict(output=x.transpose(1, 0, 2).reshape(m, -1) @ w.reshape(64, 64).T + bias)
    if name.startswith("gemv_fused"):
        x = given["x"] = data(k)
        bias = given["bias"] = data(m)
        given["W"], w = _weights(rng, "q5_0" if "q5" in name else "q8_0", m*k//32)
        blocks = x.reshape(-1, 32)
        peak = np.abs(blocks).max(1, keepdims=True)
        scaled = blocks * (127 / peak)
        codes = np.sign(scaled) * np.floor(np.abs(scaled) + .5)
        restored = codes * (peak / 127).astype("f2")
        return dict(y=w.reshape(m, k) @ restored.ravel() + bias)
    if name.startswith("gemv_q4"):
        pair = "pair" in name
        given["weights" if pair else "W"], w = _weights(rng, "q4_k", m*k//256)
        values = {}
        for key, out in ([("x0", "out0"), ("x1", "out1")] if pair else [("x_q8", "y")]):
            given[key], x = _activations(rng, "q8_k", 1, k)
            values[out] = w.reshape(m, k).astype("f8") @ x.ravel()
        if "parallel_vnni" in name:
            dims.update(ith=1, nth=2)
            values["y"][:3] = np.nan
        return values
    if "contract_m2" in name:
        a = given["A"] = data(m, k)
        a[:, ::32] = 127/256
        bias = given["bias"] = data(n)
        given["B"], w = _weights(rng, "q8_0", n*k//32)
        return dict(C=a @ w.reshape(n, k).T + bias)
    if "rmsnorm" in name:
        x = given["input"] = data(m, k)
        gamma = given["gamma"] = data(k)
        x = x / np.sqrt((x*x).mean(1, keepdims=True) + dims["eps"]) * gamma
        return dict(vy=_q8(x, absolute=True))
    if "swiglu" in name:
        x = given["input"] = data(m, 2*k)
        a, b = np.split(x, 2, axis=1)
        return dict(output_q8=_q8(a / (1 + np.exp(-a)) * b))
    x = given["x"] = data(m if "batch" in name else 1, k)
    if "q8_1" in name:
        x[:, ::32] = 127/256
        codes = (x.reshape(-1, 32) * 256).astype("i1")
        scale = np.full((len(codes), 1), 1/256, dtype="<f2")
        total = (codes.sum(1, keepdims=True) / 256).astype("<f2")
        return dict(vy=np.column_stack([scale.view("u1"), total.view("u1"), codes.view("u1")]))
    x[:, 256:] = 0
    return dict(vy=_q8(x))


@pytest.mark.parametrize("provider", [
    "gemv_fused_q5_0_bias_native",
    "gemv_fused_q8_0_bias_native",
    "rmsnorm_q8_k_fused",
    "ck_gemm_nt_head_major_q5_0",
    "ck_gemm_nt_head_major_q8_0",
    "gemv_nt_q5_0_head_major_output",
    "gemv_nt_q5_0_head_major_output_avx",
    "gemv_q4_k_q8_k_amx",
    "gemv_q4_k_q8_k_avx",
    "gemv_q4_k_q8_k_parallel_simd",
    "quantize_batch_q8_k_4row_nearest_even",
    "quantize_row_q8_k_ref",
    "gemv_q4_k_q8_k_avx2",
    "gemv_q4_k_q8_k_pair_checked_cpu",
    "gemv_q4_k_q8_k_parallel_vnni",
    "gemv_q4_k_q8_k_vnni",
    "gemv_q4_k_q8_k_sse",
    "quantize_row_q8_1",
    "ck_q5_k_prepare_weight",
    "gemm_nt_q5_k_prepared",
    "gemm_nt_q5_k_prepared_m4",
    "gemm_nt_q5_k_prepared_q8_m4_nrange",
    "ck_q6_k_prepare_weight",
    "gemm_nt_q6_k_q8_k_prepared",
    "gemm_nt_q6_k_q8_k_prepared_avx512_vnni",
    "gemm_nt_q6_k_q8_k_prepared_tile",
    "gemm_nt_q8_0_q8_0_contract_m2",
    "quantize_row_q8_k_avx",
    "quantize_row_q8_k_avx2",
    "quantize_row_q8_k_avx512",
    "quantize_row_q8_k_sse",
    "swiglu_forward_q8_k",
])
def test_packing_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    given, dims = {}, {}
    expected = _reference(name, np.random.default_rng(1931), dims, given)
    bindings, storage = {}, {}
    for param in spec["call_abi"]["params"]:
        key = param["name"]
        if "cast" not in param:
            bindings[key] = ("float" if key == "eps" else "int", dims[key])
            continue
        typ = param["cast"]
        if key in given:
            array = given[key]
        else:
            array = (np.full_like(expected[key], 0xcd) if expected[key].dtype == np.uint8
                     else np.full(expected[key].shape, np.nan, dtype="f4"))
        storage[key] = array
        bindings[key] = (typ, array.ctypes.data if "void" in typ else array)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_packing_leaf", "params": params}, [call],
        mode=spec["selection"]["phases"][0], provider_warnings="report",
        target_isa="avx2_fma" if any(x in name for x in ("_avx", "_sse", "prepared", "gemv_q4")) else "portable")
    assert run(*args) == 0
    for key, reference in expected.items():
        if key in ("vy", "output_q8") and "q8_1" not in name:
            np.testing.assert_array_equal(storage[key][:, 4:], reference[:, 4:])
            np.testing.assert_allclose(storage[key][:, :4].copy().view("f4"),
                                       reference[:, :4].copy().view("f4"), rtol=1e-6, atol=0)
        elif reference.dtype == np.uint8:
            np.testing.assert_array_equal(storage[key], reference)
        else:
            np.testing.assert_allclose(storage[key], reference, atol=1e-5, rtol=1e-5)
