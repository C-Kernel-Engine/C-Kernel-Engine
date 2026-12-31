"""Dense reference decompositions for fused quantized and head-major kernels."""
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_quantized_leaf_replay import _weights


def _quantized(x, width=32):
    blocks = x.astype("f4").reshape(-1, width)
    peaks = np.abs(blocks).max(axis=1, keepdims=True)
    step = peaks / 127
    codes = np.rint(blocks / np.where(step > 0, step, 1))
    scale = step.astype("f2") if width == 32 else step
    return (codes * scale).reshape(x.shape)


def _reference(name, rng, dims, inputs, *, mixed=False):
    def data(key, *shape):
        inputs[key] = rng.normal(0, .25, shape).astype("f4")
        return inputs[key]

    def matrix(key, rows, cols, dtype):
        width = 256 if dtype == "q4_k" else 32
        inputs[key], w = _weights(rng, dtype, rows * cols // width)
        return w.reshape(rows, cols).astype("f8")

    def norm(x, key):
        return x * data(key, x.shape[-1]) / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5)

    def attention(q, k, v):
        score = np.einsum("hd,htd->ht", q, k.repeat(2, axis=0)) / np.sqrt(q.shape[-1])
        p = np.exp(score - score.max(axis=-1, keepdims=True))
        return np.einsum("ht,htd->hd", p / p.sum(axis=1, keepdims=True), v.repeat(2, axis=0))

    h, kv, rows = 4, 2, 3
    e = 256 if "q4k" in name else 128
    d, inter = e // h, 256
    dims.update(num_heads=h, num_kv_heads=kv, aligned_embed_dim=e, embed_dim=e, eps=1e-5,
                seq_len=rows, tokens=rows, head_dim=d, aligned_head_dim=d, attn_scale=d**-.5,
                intermediate_dim=inter, aligned_intermediate_dim=inter,
                pos=2, start_pos=1, cache_capacity=6, kv_stride_tokens=6,
                wq_dt=9, wk_dt=9, wv_dt=9, wo_dt=9, w1_dt=9, w2_dt=7)
    if "q4k" in name:
        layer = name.startswith("layer")
        q = data("q", h, d)
        k, v = (data(key, rows, kv, d).transpose(1, 0, 2) for key in ("k_cache", "v_cache"))
        z = matrix("wo", e, e, "q4_k") @ attention(q, k, v).ravel()
        z += data("residual_in" if layer else "residual_1", e)
        x = norm(z, "rms_weight_mlp" if layer else "rms_weight")
        gate = matrix("w_gate", inter, e, "q4_k") @ x
        up = matrix("w_up", inter, e, "q4_k") @ x
        z += matrix("w_down", e, inter, "q4_k") @ (up * gate / (1 + np.exp(-gate)))
        result = dict(hidden_out=z)
        if layer:
            x = norm(z, "rms_weight_attn")
            for key, size in zip("qkv", [e, e//2, e//2]):
                result[key+"_next"] = matrix("w"+key+"_next", size, e, "q4_k") @ x
        return result
    if name.startswith("fused_mlp"):
        x = _quantized(data("x", rows, e))
        z = x @ matrix("W1", 2*inter, e, "q8_0").T + data("B1", 2*inter)
        gate, up = np.split(z, 2, axis=1)
        act = _quantized(up * gate / (1 + np.exp(-gate)), 256)
        return dict(output=act @ matrix("W2", e, inter, "q4_k").T + data("B2", e))
    if name.startswith("fused_rms"):
        x = norm(data("x", rows, e), "gamma")
        result = {}
        for key, count in zip("qkv", [h, kv, kv]):
            projected = data("W"+key, count, d, e) @ x.T
            z = projected.transpose(0, 2, 1) + data("B"+key, count, 1, d)
            result[key.upper()] = np.pad(z, ((0, 0), (0, 0 if key == "q" else 3), (0, 0)),
                                         constant_values=np.nan)
        return result
    decode = "decode" in name
    pos, rows = (2, 1) if decode else (1, 3)
    x = _quantized(norm(data("input", rows, e), "ln_gamma" if decode else "ln1_gamma"))
    if mixed:
        dims.update(wq_dt=11, wk_dt=11, wo_dt=11)
    qkv = []
    for key, count in zip("qkv", [h, kv, kv]):
        dtype = "q5_0" if (decode or mixed) and key != "v" else "q8_0"
        w = matrix("w"+key+("_"+dtype if decode else ""), count*d, e, dtype)
        qkv.append((x @ w.T + data("b"+key, count*d)).reshape(rows, count, d))
    q, k, v = qkv
    cos, sin = (data(key, pos+rows, d//2)[pos:, None] for key in ("rope_cos", "rope_sin"))
    for t in (q, k):
        a, b = np.split(t.copy(), 2, axis=-1)
        t[:] = np.concatenate([a*cos-b*sin, b*cos+a*sin], axis=-1)
    keys, values = (data(key, kv, 6, d).copy() for key in ("kv_cache_k", "kv_cache_v"))
    keys[:, pos:pos+rows], values[:, pos:pos+rows] = k.transpose(1, 0, 2), v.transpose(1, 0, 2)
    y = np.stack([attention(query, keys[:, :end], values[:, :end])
                  for end, query in enumerate(q, pos+1)]).reshape(rows, e)
    w = matrix("wo_q5_0" if decode else "wo", e, e, "q5_0" if decode or mixed else "q8_0")
    output = (y if mixed else _quantized(y)) @ w.T + data("bo", e) + data("residual", rows, e)
    return dict(output=output, kv_cache_k=keys, kv_cache_v=values)


@pytest.mark.parametrize("provider", [
    "attention_mlp_fused_q4k",
    "layer_fused_attn_mlp_qkv_q4k",
    "mega_fused_attention_decode_q5_0_native",
    "mega_fused_attention_prefill_q8_0",
    "fused_mlp_swiglu_prefill_w1w2_quant",
    "fused_rmsnorm_qkv_prefill_head_major",
])
def test_fusion_leaf(tmp_path, provider):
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
            bindings[key] = ("float" if key in ("eps", "attn_scale") else "int", dims[key])
            continue
        typ = param["cast"]
        if key == "scratch":
            array = np.empty(262144, dtype="f4")
        elif key in given:
            array = given[key]
        else:
            array = np.full(expected[key].shape, np.nan, dtype="f4")
        storage[key] = array
        bindings[key] = (typ, array.ctypes.data if "void" in typ else array)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_fusion_leaf", "params": params}, [call],
        mode=spec["selection"]["phases"][0], provider_warnings="report",
        target_isa="portable")
    assert run(*args) == 0
    for key, reference in expected.items():
        np.testing.assert_allclose(storage[key], reference, atol=1e-6, rtol=1e-5, equal_nan=True)
