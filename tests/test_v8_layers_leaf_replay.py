"""Reference a complete decode layer with a populated KV prefix."""
import ctypes as ct

import numpy as np
import pytest


class Layer(ct.Structure):
    _fields_ = [(key, ct.c_int) for key in (
        "tokens embed_dim aligned_embed_dim num_heads num_kv_heads head_dim aligned_head_dim "
        "aligned_context_window intermediate_dim aligned_intermediate_dim").split()]
    _fields_ += [("eps", ct.c_float), ("rope_pos_offset", ct.c_int)]
    _fields_ += [(key, ct.POINTER(ct.c_float)) for key in (
        "input ln1_gamma ln2_gamma rope_cos rope_sin wq bq wk bk wv bv wo bo w1 b1 w2 b2 "
        "ln1_out ln1_rstd q k v scores attn_out proj_tmp proj_scratch residual1 ln2_out "
        "ln2_rstd fc1_out swiglu_out mlp_out output").split()]


@pytest.mark.parametrize("provider", [
    "ck_layer_forward_rmsnorm_swiglu_decode_fused_attn",
    "ck_layer_forward_rmsnorm_swiglu_decode_fused_attn_mlp",
])
def test_layers_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    rng = np.random.default_rng(963)
    layer = Layer(1, 64, 64, 4, 2, 16, 16, 5, 96, 96, 1e-5, 0)
    buffers = {}

    def data(key, *shape):
        a = rng.normal(0, .125, shape).astype("f4")
        buffers[key] = a
        setattr(layer, key, a.ctypes.data_as(ct.POINTER(ct.c_float)))
        return a.astype("f8")

    def norm(x, key):
        return x * data(key, 64) / np.sqrt(np.mean(x**2) + 1e-5)

    x = data("input", 64)
    y = norm(x, "ln1_gamma")
    q, k, v = (data("w"+key, h, 16, 64) @ y + data("b"+key, h, 16)
               for key, h in zip("qkv", [4, 2, 2]))
    keys, values = (data(key, 2, 5, 16) for key in "kv")
    keys[:, 2], values[:, 2] = k, v
    score = np.einsum("hd,htd->ht", q, keys[:, :3].repeat(2, axis=0)) / 4
    p = np.exp(score - score.max(axis=1, keepdims=True))
    o = np.einsum("ht,htd->hd", p / p.sum(axis=1, keepdims=True), values[:, :3].repeat(2, axis=0))
    residual = x + np.einsum("hd,hed->e", o, data("wo", 4, 64, 16)) + data("bo", 64)
    z = norm(residual, "ln2_gamma")
    gate, up = np.split(data("w1", 192, 64) @ z + data("b1", 192), 2)
    mlp = data("w2", 64, 96) @ (gate * up / (1 + np.exp(-gate))) + data("b2", 64)
    expected = dict(k=keys, v=values, residual1=residual, ln2_out=z, mlp_out=mlp, output=residual+mlp)
    for key in ("residual1", "ln2_out", "mlp_out", "output"):
        data(key, 64)
    data("swiglu_out", 96)
    data("fc1_out", 192)

    params = []
    call, args = _provider_call("layer", provider, dict(
        p=("const CKLayerForwardParams *", ct.byref(layer)),
        token_index=("int", 2), cache_capacity=("int", 5)), params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_layer_leaf", "params": params}, [call],
        mode="decode", provider_warnings="report")
    assert run(*args) == 0
    for key, reference in expected.items():
        np.testing.assert_allclose(buffers[key], reference, atol=1e-6, rtol=1e-5, err_msg=key)
