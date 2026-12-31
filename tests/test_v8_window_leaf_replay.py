"""Dense causal attention over old and newly appended KV rows."""
import ctypes
import json
from pathlib import Path

import numpy as np
import pytest



def _probability(x):
    p = np.exp(x.astype("f8") - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def _reference(name, rng, dims, given):
    reuse = "reuse_config" in name
    decode = "decode" in name
    queries = 16 if reuse else 1 if decode else 4
    heads, kv, width = 4, 1 if reuse else 2, 32
    tokens = queries + 7
    capacity = 32
    dims.update(num_heads=heads, num_kv_heads=kv, q_tokens=queries, past_tokens=7,
                live_tokens=tokens, cache_capacity=capacity, kv_stride_tokens=capacity,
                head_dim=width, aligned_head_dim=width, sliding_window=5, num_segments=2,
                query_tile_size=16, concurrent_query_tiles=1, workspace_bytes=4*1048576,
                scores_bytes=4*capacity, scaled_scores_bytes=4*capacity,
                value_columns_bytes=4*capacity*width, token_workspace_bytes=8*heads*width,
                reduction=2)
    q = (rng.integers(-8, 9, (heads, queries, width)) / 16).astype("f4")
    k, v = (rng.integers(-8, 9, (2, kv, capacity, width)) / 16).astype("f4")
    given["q"] = q
    if decode:
        given.update(k=k, v=v)
    else:
        given.update(k_cache=k, v_cache=v, segment_lengths=np.array([1, 3], dtype="i4"))
    k, v = np.repeat([k[:, :tokens], v[:, :tokens]], heads // kv, axis=1)
    logits = q.astype("f8") @ k.transpose(0, 2, 1)
    if reuse or decode:
        logits /= np.sqrt(width)
    age = np.arange(7, tokens)[:, None] - np.arange(tokens)
    logits[:, age < 0] = -np.inf
    if "sliding" in name:
        logits[:, age >= 5] = -np.inf
    return dict(output=_probability(logits) @ v)


@pytest.mark.parametrize("provider", [
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_gqa_reuse_config",
    "attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_gemma4_workspace",
    "attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_sliding_gemma4_workspace",
    "attention_forward_decode_head_major_gqa_llama_regular_sliding_prefill_phase_workspace",
])
def test_window_leaf(tmp_path, provider, monkeypatch):
    monkeypatch.setenv("CK_NUM_THREADS", "2")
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
                "float" if key in ("scale",) else "int")
            bindings[key] = (typ, dims[key])
            continue
        typ = param["cast"]
        if param["source"].startswith("scratch:"):
            size = next(port["shape"] for port in spec["scratch"] if port["name"] == key)
            array = np.empty([int(v) if v.isdigit() else dims[v] for v in size], dtype="f4")
        elif key in given:
            array = given[key].copy()
            if "uint16_t" in typ:
                array = array.astype("f2").view("u2")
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
    if spec["impl"]["c_declaration"].startswith("ck_attention_status_t "):
        call["returns_status"] = True
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_window_leaf", "params": params}, [call],
        mode=spec["selection"]["phases"][0], provider_warnings="report")
    assert run(*args) == 0
    for key, reference in expected.items():
        actual = storage[key]
        np.testing.assert_allclose(actual, reference, atol=3e-4, rtol=1e-5)
