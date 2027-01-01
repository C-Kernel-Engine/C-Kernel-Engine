"""Verify Q4 packing bytes, partial tiles, row tables and fused projections."""
import ctypes as ct
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_quantized_leaf_replay import _activations, _weights


def _weights_and_tiles(rng, n, width, interleave):
    # Two K blocks per row. Generate logical scales first for both layouts.
    codes = rng.integers(0, 16, (n, 2, 8, 32), dtype="u1")
    scales, mins = rng.integers(0, 64, (2, n, 2, 8), dtype="u1")
    qs = (codes[:, :, ::2] | (codes[:, :, 1::2] << 4)).reshape(n, 2, 128)
    raw = np.empty((n, 2, 144), "u1")
    raw[:, :, :4] = np.array([2**-12, 2**-11], "<f2").view("u1")
    raw[:, :, 4:8] = scales[:, :, :4] | (scales[:, :, 4:] >> 4 << 6)
    raw[:, :, 8:12] = mins[:, :, :4] | (mins[:, :, 4:] >> 4 << 6)
    raw[:, :, 12:16] = (scales[:, :, 4:] & 15) | (mins[:, :, 4:] << 4)
    raw[:, :, 16:] = qs
    dense = (codes.astype("f8") * scales[..., None] - 2.*mins[..., None]) / 4096
    packed = np.zeros(((n+width-1)//width, 2, 149*width), "u1")
    for row in range(n):
        group, lane = divmod(row, width)
        for b in range(2):
            tile = packed[group, b]
            tile[2*lane:2*lane+2] = raw[row, b, :2]
            offset = 2*(width+lane)
            tile[offset:offset+2] = raw[row, b, 2:4]
            if interleave:
                tile[4*width+lane:12*width:width] = scales[row, b]
                tile[12*width+lane:20*width:width] = mins[row, b]
                tile[20*width:-width].reshape(32, width, 4)[:, lane] = qs[row, b].reshape(32, 4)
            else:
                tile[4*width:12*width].reshape(width, 8)[lane] = scales[row, b]
                tile[12*width:20*width].reshape(width, 8)[lane] = mins[row, b]
                tile[20*width:-width].reshape(width, 128)[lane] = qs[row, b]
            tile[-width] = lane + 1
    return raw, packed, dense.reshape(n, 512)


@pytest.mark.parametrize("provider", [
    "gemm_nt_q4_k_packed_meta_x16_gateup_swiglu_fused_vnni",
    "gemm_nt_q4_k_packed_meta_x16_q8_k_llama_order",
    "gemm_nt_q4_k_packed_vnni_x8_q8_k_split_min_threaded_4m",
    "gemm_q4_k_q8_k_compact_rows4",
    "gemm_q4_k_q8_k_packed_vnni_x8_compact_order_rows4",
    "pack_q4_k_to_packed_vnni_x16",
    "pack_q4_k_to_packed_vnni_x8",
    "ck_q4_vnni_x8_decode",
    "gemm_q5_k_q8_k_compact_rows4",
])
def test_tiles_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    rng = np.random.default_rng(375)
    gate = "gateup" in name
    pack = name.startswith("pack_")
    compact = "compact" in name
    decode = name == "ck_q4_vnni_x8_decode"
    m, n, k = (1 if decode else 4 if compact else 7), 19, 512
    dims = dict(M=m, N=n, K=k, n=n, k=k, D=n, rows=m, output_dim=n, input_dim=k,
                active_threads=2, tile_m=3, output_stride=n+3)
    width = 16 if gate or name.endswith("x16") else 8
    raw, packed, w = _weights_and_tiles(rng, n, width, "meta" not in name)
    xq, x = _activations(rng, "q8_k", m, k)
    if gate:
        _, other, up = _weights_and_tiles(rng, n, width, False)
        packed = np.concatenate([packed, other])
        w = np.concatenate([w, up])
    if "q5_k" in name:
        raw, w = _weights(rng, "q5_k", n*2)
        w = w.reshape(n, k)
    bias = rng.normal(0, .1, len(w)).astype("f4")
    if pack:
        expected = packed
        out = np.full_like(packed, 255)
    else:
        expected = x.astype("f8") @ w.T
        if not compact and not decode:
            expected += bias
        if gate:
            a, b = np.split(expected, 2, axis=1)
            expected = a * b / (1 + np.exp(-a))
        if "input_rows" in spec["impl"]["c_declaration"]:
            expected = np.pad(expected, ((0, 0), (0, 3)), constant_values=np.nan)
        out = np.full(expected.shape, np.nan, "f4")
    bindings = {}
    for param in spec["call_abi"]["params"]:
        key = param["name"]
        if key in dims:
            bindings[key] = "int", dims[key]
            continue
        typ = param["cast"]
        if decode and key in ("input", "weights"):
            value = (xq if key == "input" else packed).ctypes.data
        elif key == "input_rows":
            value = (ct.c_void_p * 4)(*(row.ctypes.data for row in xq.reshape(m, -1)))
        elif key in ("C", "output", "out", "bias"):
            value = bias if key == "bias" else out
        else:
            value = {"src": raw, "dst": out, "weights": raw,
                     "A_q8": xq, "input_q8": xq}.get(key, packed).ctypes.data
        bindings[key] = typ, value
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    entry = {"function": "ck_tiles_leaf", "params": params}
    if "vnni_x8" in name and not pack:
        from tests.cross_provider_replay_v8 import replay_vnni
        buffers = dict(A_q8=xq, input_q8=xq, B_packed_vnni_x8=packed,
                       weights_packed=packed, C=out, output=out, bias=bias)
        if decode:
            buffers.update(input=xq, weights=packed, out=out)
        replay_vnni(tmp_path, entry, call, args, buffers)
    else:
        *_, run = compile_checked_provider_replay(
            tmp_path, entry, [call], target_isa="avx2_fma", provider_warnings="report")
        assert run(*args) == 0
    if pack:
        np.testing.assert_array_equal(out, expected)
    else:
        np.testing.assert_allclose(out, expected, atol=2e-6, rtol=1e-5)
