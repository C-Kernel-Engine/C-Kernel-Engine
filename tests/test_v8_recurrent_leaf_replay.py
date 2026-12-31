"""Check recurrent state transitions and bounded row writers against NumPy."""
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_dense_leaf_replay import _bf16


def _reference(name, rng, dims, given):
    d, hidden, rank = 17, 21, 7
    dims.update(dim=d, hidden_dim=hidden, head_dim=d, rank_w=rank, rank_g=rank,
                rank_v=rank, rank_a=rank, rank_begin=1, rank_end=rank - 1,
                row_begin=2, row_end=(hidden if "channelmix_hidden" in name else d) - 1)

    def operand(key, *shape):
        given[key] = (rng.integers(-8, 9, shape) / 16).astype("f4")
        return given[key].astype("f8")

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    if "token_shift" in name:
        x = operand("x", d)
        return dict(xm=x + operand("mu", d) * (operand("shift_in", d) - x), shift_out=x)
    if "state_readout" in name:
        return dict(y=operand("state", d, d) @ operand("r", d))
    if "state_step" in name:
        state = operand("state_in", d, d)
        kk = operand("kk", d)
        decay = np.exp(operand("w_log", d))
        erase = np.outer(state @ kk, kk * operand("a", d))
        write = np.outer(operand("v", d), operand("k", d))
        return dict(state_out=state * decay - erase + write)
    if "channelmix_hidden" in name:
        z = operand("Wk", hidden, d) @ operand("xk", d)
        return dict(hidden=np.maximum(0, z) ** 2)
    if "channelmix_out" in name:
        return dict(out=operand("Wv", d, hidden) @ operand("hidden", hidden))

    key = "v" if "vgate" in name else name.split("_")[3]
    if "rank_rows" in name:
        z = operand("x" + key, d) @ operand(key + "1", d, rank)
        return dict(tmp=np.tanh(z) if key == "w" else sigmoid(z) if key == "g" else z)
    z = operand("tmp", rank) @ operand(key + "2", rank, d)
    if key == "g":
        return dict(g_out=z)
    gate = sigmoid(z + operand(key + "0", d))
    if key == "a":
        return dict(a_out=gate)
    if key == "w":
        return dict(w_log=-np.exp(-0.5) * gate)
    v, first = operand("v_in", d), operand("v_first", d)
    return dict(v_out=v + gate * (first - v), v_first_out=first, v_gate=gate)


@pytest.mark.parametrize("provider", [
    "ck_rwkv7_channelmix_hidden_rows",
    "ck_rwkv7_channelmix_hidden_rows_bf16",
    "ck_rwkv7_channelmix_out_rows",
    "ck_rwkv7_channelmix_out_rows_bf16",
    "ck_rwkv7_lora_a_dim_rows",
    "ck_rwkv7_lora_a_rank_rows",
    "ck_rwkv7_lora_g_dim_rows",
    "ck_rwkv7_lora_g_rank_rows",
    "ck_rwkv7_lora_w_dim_rows",
    "ck_rwkv7_lora_w_rank_rows",
    "ck_rwkv7_state_readout",
    "ck_rwkv7_state_step",
    "ck_rwkv7_token_shift_lerp",
    "ck_rwkv7_vgate_dim_rows",
    "ck_rwkv7_vgate_rank_rows",
])
def test_recurrent_leaf(tmp_path, provider):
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
            bindings[key] = ("int", dims[key])
            continue
        typ = param["cast"]
        if key in given:
            array = _bf16(given[key]) if "uint16_t" in typ else given[key]
        else:
            array = np.full(expected[key].shape, np.nan, dtype="f4")
        storage[key] = array
        bindings[key] = (typ, array)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_recurrent_leaf", "params": params}, [call],
        mode="decode", provider_warnings="report")
    assert run(*args) == 0
    for key, reference in expected.items():
        if "_rows" in name:
            axis = "rank" if "rank_rows" in name else "row"
            reference[:dims[axis + "_begin"]] = np.nan
            reference[dims[axis + "_end"]:] = np.nan
        np.testing.assert_allclose(storage[key], reference, atol=1e-6, rtol=1e-5, equal_nan=True)
