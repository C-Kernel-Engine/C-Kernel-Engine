"""Numerical checks for operators with different layouts, caches and side outputs."""
import json
from pathlib import Path

import numpy as np
import pytest


def _reference(name, rng, dims, given):
    def data(key, *shape):
        given[key] = rng.normal(0, .25, shape).astype("f4")
        return given[key]

    def attend(q, k, v):
        score = np.einsum("hd,htd->ht", q, k.repeat(2, axis=0)) / np.sqrt(16.)
        p = np.exp(score - score.max(axis=1, keepdims=True))
        return np.einsum("ht,htd->hd", p / p.sum(axis=1, keepdims=True), v.repeat(2, axis=0))

    def norm(x, gamma):
        return x * gamma / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5)

    dims.update(num_heads=4, num_kv_heads=2, cache_capacity=5, tokens=3,
                num_tokens=3, aligned_head_dim=16, head_dim=16, eps=1e-5,
                embed_dim=64, aligned_embed_dim=64, seq_len=3, pos=2)
    if name.startswith("kv_cache_repack"):
        x = data("buf", 4, 5, 16)
        y = x.copy()
        y[:, :3] = x.reshape(-1, 16)[:12].reshape(4, 3, 16)
        return dict(buf=y)
    if name.startswith("kv_cache_write"):
        dims.update(token_index=2, head_dim=13)
        result = {}
        for letter in "kv":
            slot = letter + "_cache"
            result[slot] = data(slot, 2, 5, 16).copy()
            result[slot][:, 2, :13] = data(letter + "_token", 2, 16)[:, :13]
            result[slot][:, 2, 13:] = 0
        return result
    if name.startswith("recurrent_conv"):
        dims.update(num_seqs=2, history_len=4, q_dim=5, k_dim=3, v_dim=2)
        grad = data("d_conv_x", 2, 10, 7).copy()
        grad[:, :, 3:] += data("d_state_out", 2, 10, 4)
        dq, dk, dv = np.split(grad[:, :, 4:].transpose(0, 2, 1), [5, 8], axis=2)
        return dict(d_state_in=grad[:, :, :4], d_q=dq, d_k=dk, d_v=dv)
    if name == "attention_gqa_ring_append_f32":
        dims.update(rows=5, heads=4, kv_heads=2, dim=16, capacity=4)
        keys = data("keys", 2, 4, 16).copy()
        values = data("values", 2, 4, 16).copy()
        out = []
        for i, (q, k, v) in enumerate(zip(data("q", 5, 4, 16), data("k", 5, 2, 16),
                                         data("v", 5, 2, 16)), start=2):
            keys[:, i % 4], values[:, i % 4] = k, v
            out.append(attend(q, keys[:, :i+1], values[:, :i+1]))
        return dict(keys=keys, values=values, out=np.stack(out))
    if name.startswith("recurrent_norm"):
        dims.update(rows=3)
        gate = data("gate", 3, 4, 16)
        normed = norm(data("x", 3, 4, 16), data("weight", 16))
        return dict(out=normed * (1 if "sigmoid" in name else gate) / (1 + np.exp(-gate)))
    if name.startswith("rope_forward_qk_split"):
        dims.update(use_freq_factors=1, pos_offset=3, rotary_dim=16, freq_base=10000.)
        given["freq_factors"] = np.ones(8, dtype="f4")
        theta = np.arange(3, 6)[:, None] / 10000.**(np.arange(8) / 8)
        result = {}
        for key, heads in zip("qk", (4, 2)):
            left, right = np.split(data(key, heads, 3, 16), 2, axis=-1)
            result[key] = np.concatenate([left*np.cos(theta)-right*np.sin(theta),
                                          right*np.cos(theta)+left*np.sin(theta)], axis=-1)
        return result
    if name.startswith("qk_norm_forward"):
        return {key: norm(data(key, h, 3, 16), data(key + "_gamma", 16))
                for key, h in zip("qk", (4, 2))}

    def project(x):
        return np.einsum("hed,hd->e", data("wo", 4, 64, 16), x) + data("bo", 64)

    if name.startswith("ck_attention_project"):
        return dict(out_token=project(data("attn_token", 4, 16)))
    if name.startswith("mega_fuse_flash"):
        return dict(o_out=attend(data("q", 4, 16), data("kv_cache_k", 2, 5, 16)[:, :3],
                                 data("kv_cache_v", 2, 5, 16)[:, :3]))
    if name.startswith("mega_fuse_rope"):
        q, k = data("q", 4, 16), data("k", 2, 16)
    else:
        if name.startswith("ck_qkv"):
            x = data("input_row", 64)
        else:
            gamma = "gamma" if name.startswith("mega_fuse_rms") else "ln1_gamma"
            x = norm(data("input", 64), data(gamma, 64))
        q, k, v = (data("w"+key, h, 16, 64) @ x + data("b"+key, h, 16)
                   for key, h in zip("qkv", (4, 2, 2)))
        if name.startswith("ck_qkv"):
            return dict(q_token=q, k_token=k, v_token=v)
        if name.startswith("mega_fuse_rms"):
            return dict(q_out=q, k_out=k, v_out=v)
    cos, sin = data("rope_cos", 3, 8)[2], data("rope_sin", 3, 8)[2]

    def rotate(x):
        a, b = np.split(x, 2, axis=1)
        return np.concatenate([a*cos - b*sin, b*cos + a*sin], axis=1)

    q, k = rotate(q), rotate(k)
    if name.startswith("mega_fuse_rope"):
        return dict(q=q, k=k)
    assert name == "mega_fused_attention_decode"
    keys = data("kv_cache_k", 2, 5, 16).copy()
    values = data("kv_cache_v", 2, 5, 16).copy()
    keys[:, 2], values[:, 2] = k, v
    output = project(attend(q, keys[:, :3], values[:, :3])) + data("residual", 64)
    return dict(output=output, kv_cache_k=keys, kv_cache_v=values)


@pytest.mark.parametrize("provider", [
    "qk_norm_forward",
    "qk_norm_forward_llama_production_parallel_prefill",
    "recurrent_norm_gate_llama_avx2_parallel_prefill",
    "recurrent_norm_sigmoid_gate_llama_avx2_parallel_prefill",
    "rope_forward_qk_split_direct",
    "rope_forward_qk_split_llama",
    "ck_attention_project_head_major_decode_token",
    "ck_qkv_project_head_major_token",
    "attention_gqa_ring_append_f32",
    "mega_fuse_flash_attention_avx",
    "mega_fuse_rmsnorm_qkv_avx",
    "mega_fuse_rope_inplace_avx",
    "mega_fused_attention_decode_native",
    "kv_cache_repack_head_major_inplace",
    "kv_cache_write_head_major",
    "qk_norm_forward_native",
    "recurrent_conv_state_update_backward_native",
])
def test_cache_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    given = {}
    dims = {}
    expected = _reference(name, np.random.default_rng(741), dims, given)
    bindings, storage = {}, {}
    for param in spec["call_abi"]["params"]:
        key = param["name"]
        if "cast" not in param:
            typ = "size_t" if "size_t "+key in spec["impl"]["c_declaration"] else (
                "float" if key in ("eps", "freq_base") else "int")
            bindings[key] = (typ, dims[key])
            continue
        typ = param["cast"]
        array = given[key].copy() if key in given else np.full(expected[key].shape, np.nan, dtype="f4")
        storage[key] = array
        bindings[key] = (typ, array)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_cache_leaf", "params": params}, [call],
        mode=spec.get("selection", {}).get("phases", ["prefill"])[0], provider_warnings="report")
    assert run(*args) == 0
    for key, reference in expected.items():
        np.testing.assert_allclose(storage[key], reference, atol=2e-6, rtol=1e-5)
