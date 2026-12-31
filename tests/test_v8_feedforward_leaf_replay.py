"""Independent feedforward and fused attention references."""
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
    d, width, t = 32, 48, 5
    dims.update(embed_dim=d, aligned_dim=d, aligned_in=d, aligned_out=width,
                intermediate_dim=width, num_heads=4, num_kv_heads=2, head_dim=8,
                attn_scale=.25, eps=1e-5, seq_len=t, T=t, tokens=t, dim=d,
                D=d, Hff=width, hidden=d, intermediate=width, num_threads=1)

    def data(key, *shape):
        given[key] = (rng.integers(-4, 5, size=shape) / 32).astype("f4")
        return given[key].astype("f8")

    def gelu(z):
        return .5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + .044715 * z ** 3)))

    def swiglu(gate, up):
        return gate * up / (1 + np.exp(-gate))

    if "geglu" in name:
        x = data("x", t, 2*d)
        return dict(out=gelu(x[:, :d]) * x[:, d:])
    if name.startswith("fc1"):
        grad, x = data("d_output", t, width), data("fc1_input", t, d)
        return dict(d_input=grad @ data("W_fc1", width, d), d_W_fc1=grad.T @ x,
                    d_b_fc1=data("d_b_fc1", width) + grad.sum(0))
    if name.startswith("mlp_token"):
        z = data("input", t, d) @ data("W_fc1", 4*d, d).T + data("b_fc1", 4*d)
        act = gelu(z)
        stored = _rounded(act.astype("f4")) if "bf16" in name else act
        out = stored @ data("W_fc2", d, 4*d).T + data("b_fc2", d)
        return dict(fc1_output=act, output=out)
    if name.startswith("fused_mlp"):
        decode = "decode" in name
        x = data("x", d) if decode else data("x", t, d)
        gate = x @ data("W_gate", width, d).T
        up = x @ data("W_up", width, d).T
        bias = 0
        if decode or "bias" in name:
            key = "b_" if decode else "B_"
            gate += data(key + "gate", width)
            up += data(key + "up", width)
            bias = data(key + "down", d)
        return dict(output=swiglu(gate, up) @ data("W_down", d, width).T + bias)

    if "attention" in name:
        q = data("q", 4, 8)
        k, v = [np.repeat(data(key, t, 2, 8), 2, axis=1) for key in ("k_cache", "v_cache")]
        scores = np.einsum("hd,thd->ht", q, k) * dims["attn_scale"]
        attn = np.einsum("ht,thd->hd", _probability(scores), v)
        x = data("residual_1", d) + data("wo", d, d) @ attn.reshape(-1)
    else:
        x = data("hidden_in", d)
    norm = x * data("rms_weight", d) / np.sqrt(np.mean(x**2) + dims["eps"])
    z = swiglu(data("w_gate", width, d) @ norm, data("w_up", width, d) @ norm)
    return dict(hidden_out=x + data("w_down", d, width) @ z)


@pytest.mark.parametrize("provider", [
    "attention_mlp_fused_fp32",
    "attention_mlp_separate_fp32",
    "mlp_fused_fp32_v2",
    "mlp_fused_fp32_v3",
    "mlp_separate_fp32",
    "fused_mlp_swiglu_prefill",
    "fused_mlp_swiglu_prefill_bias",
    "geglu_forward_exact_native",
    "fused_mlp_swiglu_decode",
    "fused_mlp_swiglu_decode_tiled",
    "fused_mlp_swiglu_decode_v2",
    "fc1_backward_kernel",
    "mlp_token_parallel",
    "mlp_token_parallel_exact",
    "mlp_token_parallel_bf16",
    "mlp_token_parallel_bf16_fp32act",
])
def test_feedforward_leaf(tmp_path, provider):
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
                "float" if key in ("eps", "attn_scale") else "int")
            bindings[key] = (typ, dims[key])
            continue
        typ = param["cast"]
        if key.startswith("scratch") or key.endswith("_buf"):
            size = next(port["shape"] for port in spec["scratch"] if port["name"] == key)
            extents = {**dims, "4 * aligned_dim": 4 * dims["aligned_dim"]}
            shape = [int(v) if v.isdigit() else extents[v] for v in size]
            array = np.empty(shape, dtype="u2" if "uint16_t" in typ else "f4")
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
        tmp_path, {"function": "ck_feedforward_leaf", "params": params}, [call],
        mode=spec["selection"]["phases"][0], provider_warnings="report")
    assert run(*args) == 0
    for key, reference in expected.items():
        actual = storage[key]
        if actual.dtype == np.uint16:
            np.testing.assert_array_equal(actual, _bf16(reference))
        else:
            np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-5)
