"""NumPy references for sparse routing, mixing, gradients and latent attention."""
import ctypes
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_dense_leaf_replay import _bf16, _rounded


def _probability(x):
    p = np.exp(x.astype("f8") - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def _reference(name, rng, dims, given):
    t, h, d, keys, top = 5, 4, 8, 7, 3
    dims.update(tokens=t, heads=h, dim=d, query_tokens=t, key_tokens=keys, top_k=top,
                key_count=keys, scale=.25, mode=1, n_streams=3, kv_lora_rank=6,
                qk_nope_dim=5, v_dim=3, token_begin=1, token_end=t - 1,
                num_tokens=t, num_heads=h, num_kv_heads=2, qk_head_dim=d, v_head_dim=3,
                scores_bytes=4*t, cache_len=t, max_seq_len=9, cache_stride=11)

    def data(*shape):
        return (rng.integers(-8, 9, shape) / 16).astype("f4")

    def transpose(x):
        return x.swapaxes(-1, -2)

    backward = "backward" in name
    if "mhc" in name:
        mix, streams = data(t, 3, 3), data(t, 3, d)
        given.update(mix=mix, streams=streams)
        if backward:
            grad = given["d_out"] = data(t, 3, d)
            return dict(d_streams=transpose(mix) @ grad, d_mix=grad @ transpose(streams))
        return dict(out=mix @ streams)

    if "decompress" in name:
        x, weight = data(t, 6), data(h * 8, 6)
        given.update(compressed_kv=x, kv_b_proj=weight)
        result = _rounded((x @ weight.T).reshape(t, h, 8))
        if "token_range" in name:
            result[[0, -1]] = np.nan
        return dict(k_nope=result[..., :5], value=result[..., 5:])

    if "mla_attention" in name:
        decode = "_decode_" in name
        bf = "bf16" in name
        q = given["q"] = data(1 if decode else t, h, d)
        if decode:
            kc, vc = data(2, 2, 9, 11)
            given.update(k_cache=kc, v_cache=vc)
            k, v = kc[:, :t, :d].swapaxes(0, 1), vc[:, :t, :3].swapaxes(0, 1)
        else:
            k, v = data(t, 2, d), data(t, 2, 3)
            given.update(k=k, v=v)
        k, v = [np.repeat(z, 2, axis=1).swapaxes(0, 1) for z in (k, v)]
        logits = q.swapaxes(0, 1) @ transpose(k)
        if bf:
            logits = _rounded(_rounded(logits) * dims["scale"])
        else:
            logits *= dims["scale"] if "workspace" in name else d ** -.5
        if not decode:
            logits[:, np.triu_indices(t, 1)[0], np.triu_indices(t, 1)[1]] = -np.inf
        p = _probability(logits)
        result = _rounded(_rounded(p.astype("f4")) @ v) if bf else p @ v
        return dict(output=result.swapaxes(0, 1))

    scores = data(t, h, keys)
    idx = np.argsort(-scores, axis=-1, kind="stable")[..., :top].astype("i4")
    if "dsa" in name:
        p = _probability(np.take_along_axis(scores, idx, axis=-1))
        if not backward:
            given.update(scores=scores)
            return dict(indices=idx, weights=p)
        grad = data(t, h, top)
        given.update(indices=idx, weights=p.astype("f4"), d_weights=grad)
        result = np.zeros_like(scores)
        np.put_along_axis(result, idx, p * (grad - (grad * p).sum(-1, keepdims=True)), -1)
        return dict(d_scores=result)

    q, k, v = data(t, h, d), data(keys, h, d), data(keys, h, d)
    given.update(q=q, k=k, v=v, indices=idx)
    rows = (idx, np.arange(h)[None, :, None])
    logits = (q[:, :, None, :] * k[rows]).sum(-1) * dims["scale"]
    p = _probability(logits)
    if not backward:
        return dict(attn=p, out=(p[..., None] * v[rows]).sum(2))
    grad = data(t, h, d)
    given.update(d_out=grad, attn=p.astype("f4"))
    dw = (grad[:, :, None, :] * v[rows]).sum(-1)
    ds = dims["scale"] * p * (dw - (dw * p).sum(-1, keepdims=True))
    dk, dv = np.zeros_like(k), np.zeros_like(v)
    np.add.at(dk, rows, ds[..., None] * q[:, :, None, :])
    np.add.at(dv, rows, p[..., None] * grad[:, :, None, :])
    return dict(d_q=(ds[..., None] * k[rows]).sum(2), d_k=dk, d_v=dv)


@pytest.mark.parametrize("provider", [
    "deepseek_csa_attention_backward_f32",
    "deepseek_csa_attention_f32",
    "deepseek_dsa_topk_softmax_backward_f32",
    "deepseek_dsa_topk_softmax_f32",
    "deepseek_hybrid_attention_f32",
    "deepseek_mhc_mix_backward_f32",
    "deepseek_mhc_mix_f32",
    "deepseek_mla_attention_bf16_phases_workspace",
    "deepseek_mla_attention_decode_f32_native",
    "deepseek_mla_attention_f32_native",
    "deepseek_mla_attention_f32_workspace",
    "deepseek_mla_kv_decompress_bf16_native",
    "deepseek_mla_kv_decompress_bf16_token_range",
])
def test_sparse_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    given = {"_outputs": {port["name"] for port in spec["outputs"]}}
    dims = {}
    expected = _reference(name, np.random.default_rng(741), dims, given)
    bindings, storage = {}, {}
    for param in spec["call_abi"]["params"]:
        key = param["name"]
        if "cast" not in param:
            typ = "size_t" if "size_t "+key in spec["impl"]["c_declaration"] else (
                "float" if key in ("scale",) else "int")
            bindings[key] = (typ, dims[key])
            continue
        typ = param["cast"]
        if key == "scores" and "workspace" in name:
            size = next(port["shape"] for port in spec["scratch"] if port["name"] == key)
            array = np.empty([int(v) if v.isdigit() else dims[v] for v in size], dtype="f4")
        elif key in given:
            array = given[key].copy()
            if "uint16_t" in typ:
                array = _bf16(array)
        elif "uint16_t" in typ:
            array = np.full(expected[key].shape, 0xffff, dtype="u2")
        elif "int" in typ:
            array = np.full(expected[key].shape, -1, dtype="i4")
        else:
            array = np.full(expected[key].shape, np.nan, dtype="f4")
        storage[key] = array
        if "void" in typ:
            array = array.ctypes.data
        elif typ in ("int *", "const int *"):
            array = array.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        bindings[key] = (typ, array)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_sparse_leaf", "params": params}, [call],
        mode=spec["selection"]["phases"][0], provider_warnings="report")
    assert run(*args) == 0
    for key, reference in expected.items():
        actual = storage[key]
        if actual.dtype == np.uint16:
            np.testing.assert_array_equal(actual, _bf16(reference))
        else:
            np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-5)
