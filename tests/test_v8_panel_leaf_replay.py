"""Replay x86 tiles, block decoders and recurrent state on Sapphire Rapids."""
import json

import numpy as np
import pytest

from tests.test_v8_quantized_leaf_replay import _activations, _weights
from tests.test_v8_tiles_leaf_replay import _weights_and_tiles
from tests.test_v8_state_leaf_replay import _reference


def _case(name, rng):
    if name.startswith("gated"):
        given, dims = {}, {}
        expected = _reference(name, rng, dims, given)
        return given | dims, expected
    if name.startswith("dequant"):
        w, dense = _weights(rng, name[8:12], 1)
        if "q4_k" in name:
            return dict(block=w), dict(output=dense)
        keys = ("out_lo", "out_hi") if "q4" in name else ("out0", "out1")
        return dict(block=w), dict(zip(keys, np.split(dense.ravel(), 2)))
    if name.startswith("gemm_amx"):
        m, n, k = 19, 23, 133
        a = rng.integers(-127, 128, (m, k), dtype="i1")
        b = rng.integers(-127, 128, (n, k), dtype="i1")
        return dict(A=a, B=b, M=m, N=n, K=k), dict(C=a.astype("i4") @ b.T)
    m, n, k = 4 if name.startswith("ck_q8") else 16, 32, 512
    bias = rng.normal(size=n).astype("f4")
    inputs = dict(M=m, N=n, K=k, threads=1, active_threads=1, bias=bias)
    if name.startswith("ck_q8"):
        a, x = _activations(rng, "q8_0", m, k)
        w, dense = _weights(rng, "q8_0", n*k//32)
        if "contract" in name:
            x[:, ::32] = 127/128
            x = np.rint(x * 128) / 128
        inputs.update(A=x, a=a, A_q8=a, W=w, w=w, B=w)
        expected = x.astype("f8") @ dense.reshape(n, k).T
        if "strided" not in name:
            expected += bias
    else:
        a, x = _activations(rng, "q8_k", m, k)
        inputs["A_q8"] = a
        if "q6" in name:
            w, dense = _weights(rng, "q6_k", n*2)
            inputs.update(B=w, m0=0, m1=m, n0=0, n1=n)
            return inputs, dict(C=x @ dense.reshape(n, k).T + bias)
        w, packed, dense = _weights_and_tiles(rng, n, 16, True)
        inputs.update(w=w, weights=packed, x=a, rows=m, cols=n, stride=n, nb=2,
                      B_gate_up=w, D=n//2, B_packed_x16=packed, B_packed_vnni_x16=packed)
        expected = x @ dense.T
        if "panel" not in name:
            expected += bias
        if "gateup" in name:
            gate, up = np.split(expected, 2, axis=1)
            expected = up * gate / (1 + np.exp(-gate))
    return inputs, {"out" if name.startswith("ck_q4") else "C": expected}


@pytest.mark.parametrize("provider", [
    "gated_deltanet_autoregressive_forward_avx512",
    "dequant_q4_0_block_avx512",
    "dequant_q4_k_block_avx512",
    "dequant_q8_0_block_avx512",
    "gemm_amx_int8_core",
    "ck_q4_serial16",
    "ck_q4_vnni_panel16",
    "gemm_nt_q4_k_packed_vnni_x16_q8_k_gemv_order",
    "gemm_nt_q4_k_packed_vnni_x16_q8_k_split_min_threaded_16m",
    "gemm_nt_q4_k_packed_vnni_x16_q8_k_split_min_threaded_4m",
    "gemm_nt_q4_k_q8_k_gateup_swiglu_fused_vnni",
    "ck_q6_slab_m4_tile",
    "ck_q80_four_rows_strided",
    "ck_q8_try_m4n8",
    "ck_q80_contract_four_rows",
])
def test_panel_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import MAPS, _provider_call
    from version.v8.scripts.cross_provider_replay_v8 import replay_cross

    spec = json.loads((MAPS / (provider + ".json")).read_text())
    given, expected = _case(provider, np.random.default_rng(823))
    inputs, outputs, params = {}, [], []
    for arg in spec["call_abi"]["params"]:
        key = arg["name"]
        typ = arg.get("cast", "float" if key == "norm_eps" else "int")
        if key in expected:
            dtype = "<i4" if typ == "int32_t *" else "<f4"
            outputs.append((expected[key], dtype))
            value = b"\xff" * (expected[key].size * 4)
        else:
            value = given[key].tobytes() if "*" in typ else given[key]
        inputs[key] = typ, value
    call, args = _provider_call("tile", provider, inputs, params)
    if spec["call_abi"].get("scalar_result"):
        call["returns_status"] = False
        params.append(dict(name="result", c_type="int *"))
        args.append(bytes(4))
        outputs.append((np.array([1]), "<i4"))
    data = replay_cross(tmp_path, dict(function="ck_tile_leaf", params=params), call,
                        {p["name"]: a for p, a in zip(params, args)}, "sapphirerapids")
    for ref, dtype in outputs:
        got = np.frombuffer(data, dtype, count=ref.size)
        data = data[got.nbytes:]
        if dtype == "<i4":
            np.testing.assert_array_equal(got, ref.ravel())
        else:
            np.testing.assert_allclose(got, ref.ravel(), rtol=3e-5, atol=3e-5)
    assert not data
