"""Replay packed projection dispatch through registered provider maps."""
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_low_bit_projection import GOLD, sample
from tests.test_v8_q3_k_projection import packed_blocks
from tests.test_v8_quantized_leaf_replay import _activations


def _nvfp4(rng, rows, k):
    codes = rng.integers(0, 16, (rows*k//64, 4, 16), dtype="u1")
    exponent = rng.integers(1, 8, codes.shape[:2], dtype="u1")
    mantissa = rng.integers(0, 8, exponent.shape, dtype="u1")
    scales = (exponent << 3) | mantissa
    pairs = codes[:, :, :8] | (codes[:, :, 8:] << 4)
    packed = np.column_stack((scales, pairs.reshape(len(codes), 32)))
    lookup = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    values = lookup[codes & 7] * np.where(codes & 8, -1, 1)
    factor = (1 + mantissa / 8) * np.exp2(exponent.astype(float) - 7)
    return packed, (values * factor[..., None]).reshape(rows, k)


def _reference(name, rng, dims, given):
    m, n, k = 3, 5, 512
    dims.update(m=m, n=n, k=k, rows=n, cols=k, weight_scale=.625)
    if "nvfp4" in name:
        vector = name.startswith(("vec_dot", "dequantize"))
        w, dense = _nvfp4(rng, 1 if vector else n, k)
        given["w" if "gemm" in name else "weights"] = w
        if name.startswith("dequantize"):
            return dense.ravel() * dims["weight_scale"]
        raw, a = _activations(rng, "q8_0", m if "gemm" in name else 1, k)
        given["x" if "gemm" in name else "activations"] = raw
        if vector:
            dims["n"] = k
            return (dense @ a.ravel()) * dims["weight_scale"]
        if "gemv" in name:
            scale = given["weight_scales"] = np.linspace(.5, 1.5, n, dtype="f4")
            return (dense @ a.ravel()) * scale
        product = a @ dense.T
    elif "q3_k" in name:
        given["w"], dense = packed_blocks(rng, 2*n)
        given["x"], a = _activations(rng, "q8_k", m, k)
        product = a @ dense.reshape(n, k).astype("f8").T
    else:
        dtype = name.removeprefix("gemm_nt_").split("_ordered")[0].split("_q8_k")[0]
        given["w"], x = sample(dtype)
        if "ordered" in name:
            given["x"] = x
        else:
            # The pinned GGML inputs are exact signed multiples of 1/128.
            codes = (x * 128).astype("i1").reshape(-1, 256)
            np.testing.assert_array_equal(codes.reshape(m, k) / 128, x)
            scales = np.full((len(codes), 1), 1/128, dtype="<f4")
            sums = codes.reshape(-1, 16, 16).sum(2, dtype="<i2")
            given["x"] = np.column_stack((scales.view("u1"), codes.view("u1"), sums.view("u1")))
        product = np.array(json.loads(GOLD.read_text())[dtype], dtype="f4")
    bias = given["bias"] = np.linspace(-.25, .25, n, dtype="f4")
    return product + bias


@pytest.mark.parametrize("provider", [
    "gemm_nt_iq1_m_ordered_parallel_dispatch",
    "gemm_nt_iq1_s_ordered_parallel_dispatch",
    "gemm_nt_iq2_s_q8_k_parallel_dispatch",
    "gemm_nt_iq2_xs_q8_k_parallel_dispatch",
    "gemm_nt_iq2_xxs_q8_k_parallel_dispatch",
    "gemm_nt_iq3_s_q8_k_parallel_dispatch",
    "gemm_nt_iq3_xxs_q8_k_parallel_dispatch",
    "gemm_nt_iq4_xs_ordered_parallel_dispatch",
    "gemm_nt_nvfp4_q8_0_parallel_dispatch",
    "gemm_nt_q2_k_ordered_parallel_dispatch",
    "gemm_nt_q3_k_q8_k_parallel_dispatch",
    "dequantize_row_nvfp4",
    "gemv_nvfp4_q8_0",
    "vec_dot_nvfp4_q8_0",
    "vec_dot_nvfp4_q8_0_ref",
])
def test_lowbit_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    dims, given, bindings = {}, {}, {}
    expected = _reference(name, np.random.default_rng(1997), dims, given)
    output = np.full(expected.shape, np.nan, dtype="f4")
    for param in spec["call_abi"]["params"]:
        key = param["name"]
        if "cast" not in param:
            bindings[key] = ("float" if key == "weight_scale" else "int", dims[key])
        else:
            typ = param["cast"]
            value = output if key in ("y", "output") else given[key]
            bindings[key] = (typ, value.ctypes.data if "void" in typ else value)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_lowbit_leaf", "params": params}, [call], provider_warnings="report")
    assert run(*args) == 0
    np.testing.assert_allclose(output, expected, atol=1e-6, rtol=1e-5)
