"""Independent dense attention and softmax gradient references."""
import ctypes
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_dense_leaf_replay import _bf16


def _probability(x):
    p = np.exp(x.astype("f8") - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def _reference(name, rng, dims, given):
    if name == "attention_flash_decode":
        dims.update(T_q=3, T_k=9, H=4, D_h=32, scale=0.125)
        q = rng.normal(0, .2, (3, 4, 32)).astype("f4")
        k, v = rng.normal(0, .2, (2, 9, 4, 32)).astype("f4")
        given.update(q=q, k=k, v=v)
        weights = np.einsum("thd,shd->hts", q, k) * dims["scale"]
        weights[:, np.arange(9) > np.arange(6, 9)[:, None]] = -np.inf
        return {"out": np.einsum("hts,shd->thd", _probability(weights), v)}

    if name == "ck_attention_decode_f16kv_fp32_partitioned":
        dims.update(heads=4, kv_heads=2, live=37, stride=48, dim=32, total=529)
        q = rng.normal(0, .2, (4, 32)).astype("f4")
        k, v = rng.normal(0, .2, (2, 2, 48, 32)).astype("f2").astype("f4")
        given.update(query=q, keys=k, values=v)
        keys, values = np.repeat([k[:, :37], v[:, :37]], 2, axis=1)
        scores = q[:, None].astype("f8") @ keys.transpose(0, 2, 1)
        return {"out": (_probability(scores / np.sqrt(32)) @ values)[:, 0]}

    heads, width, tokens = 4, 32, 9
    kv = 2 if "_gqa" in name else heads
    decode = "_decode_" in name
    chunk = "chunk_head" in name and "mixed" not in name
    append = "_append_" in name or "segmented" in name
    tiled = "qtile64" in name
    if tiled:
        tokens = 69
    queries = 64 if tiled else 4 if append else 1 if decode else 4 if chunk else tokens
    capacity = tokens + 3 if decode or chunk or append or "strided" in name else tokens
    dims.update(num_heads=heads, num_kv_heads=kv, num_tokens=tokens, head_dim=width,
                aligned_head_dim=width, aligned_context_window=tokens, kv_stride_tokens=capacity,
                visual_start=2, visual_tokens=4, q_tokens=queries, kv_tokens=tokens,
                cache_capacity=capacity, split_chunks=2)

    dims.update(past_tokens=tokens - queries, sliding_window=5, num_segments=2,
                token_workspace_bytes=8 * heads * width, schedule=2,
                reduction=4 if "bf16" in name else 2)
    if "segmented" in name:
        given["segment_lengths"] = np.array([1, 3], dtype="i4")

    def data(*shape):
        return (rng.integers(-8, 9, shape) / 16).astype("f4")

    q = data(heads, queries, width)
    k, v = data(2, kv, capacity, width)
    if decode or chunk or append:
        given.update(k_cache=k, v_cache=v)
        given["q" if append else "q_token" if decode else "q_chunk"] = q
    else:
        given.update(q=q, k=k, v=v)
    k, v = np.repeat([k[:, :tokens], v[:, :tokens]], heads // kv, axis=1)
    scale = 1 if "gemma4" in name or "noscale" in name else 1 / np.sqrt(width)
    logits = (q.astype("f8") @ k.transpose(0, 2, 1)) * scale
    if "_full_" not in name and not chunk:
        limits = np.arange(tokens - queries + 1, tokens + 1)
        if "mixed_visual" in name:
            limits[2:6] = 6
        logits[:, np.arange(tokens) >= limits[:, None]] = -np.inf
        if name.endswith("_qtile64_window"):
            dims["window"] = 17
            logits[:, np.arange(tokens) < limits[:, None] - dims["window"]] = -np.inf
    if "noscale" in name:
        logits[:, :, :-dims["sliding_window"]] = -np.inf
    probs = _probability(logits)
    if "backward" in name:
        grad = data(*q.shape)
        given.update(d_output=grad, attn_weights=probs.astype("f4"))
        dw = grad @ v.transpose(0, 2, 1)
        ds = probs * (dw - (dw * probs).sum(-1, keepdims=True))
        return dict(d_scores=ds, d_q=scale * (ds @ k),
                    d_k=scale * (ds.transpose(0, 2, 1) @ q),
                    d_v=probs.transpose(0, 2, 1) @ grad)
    result = probs @ v
    if "token_output" in name:
        result = result.transpose(1, 0, 2)
    expected = {"out_token" if decode else "out_chunk" if chunk else "output": result}
    if "scores" in given["_outputs"]:
        expected["scores"] = probs
    return expected


@pytest.mark.parametrize("provider", [
    "ck_attention_decode_f16kv_fp32_partitioned",
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_qtile64_window",
    "attention_flash_decode",
    "attention_backward_causal_head_major",
    "attention_forward_causal_head_major",
    "attention_forward_causal_head_major_exact",
    "attention_forward_causal_head_major_gqa",
    "attention_forward_causal_head_major_gqa_bf16",
    "attention_forward_causal_head_major_gqa_exact",
    "attention_forward_causal_head_major_gqa_flash",
    "attention_forward_causal_head_major_gqa_flash_strided_f16kv_native",
    "attention_forward_causal_head_major_gqa_flash_strided_f16kv_serial",
    "attention_forward_causal_head_major_gqa_prefill_append_bf16cache_pytorch_contract_native",
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_contract_native",
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_qtile64_schedule",
    "attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_contract_workspace",
    "attention_forward_chunk_head_major_gqa_flash_gemma4",
    "attention_forward_decode_head_major_gqa_f16cache_regular_noscale",
    "attention_forward_decode_head_major_gqa_flash_f16cache_split",
    "attention_forward_decode_head_major_gqa_flash_prefill_phase",
    "attention_forward_full_head_major_gqa_flash",
    "attention_forward_full_head_major_gqa_ggml_strided_native",
    "attention_forward_full_head_major_gqa_tiled336_f16kv_fp32_strided",
    "attention_forward_full_head_major_gqa_tiled64_f16kv_fp32_strided",
    "attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4",
    "attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4_token_output",
])
def test_attention_leaf(tmp_path, provider):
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
        if key.startswith("scratch") or key == "token_workspace":
            size = next(port["shape"] for port in spec["scratch"] if port["name"] == key)
            array = np.empty([int(v) if v.isdigit() else dims[v] for v in size], dtype="f4")
        elif key in given:
            array = given[key].copy()
            if "uint16_t" in typ:
                array = array.astype("f2").view("u2") if "_f16cache" in name else _bf16(array)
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
    if spec["impl"]["c_declaration"].startswith(("ck_attention_status_t ", "int ")):
        call["returns_status"] = True
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_attention_leaf", "params": params}, [call],
        mode=spec["selection"]["phases"][0], provider_warnings="report")
    assert run(*args) == 0
    for key, reference in expected.items():
        actual = storage[key]
        if actual.dtype == np.uint16:
            np.testing.assert_array_equal(actual, _bf16(reference))
        else:
            # FP16 online kernels round intermediate attention accumulators.
            atol = 5e-4 if "f16kv" in name or "f16cache" in name else 1e-6
            if "bf16cache" in name:
                atol = 2e-3
            np.testing.assert_allclose(actual, reference, atol=atol, rtol=1e-5)
