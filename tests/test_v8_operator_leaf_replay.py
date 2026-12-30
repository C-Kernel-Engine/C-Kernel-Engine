"""Numerical checks for operators with different layouts, caches and side outputs."""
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
    def data(*shape):
        return rng.integers(-61, 62, shape).astype("f4") / 32

    t, w = 4, 13
    eps = 1e-5
    dims.update(tokens=t, num_tokens=t, rows=t, n=w, dim=w, channels=w,
                d_model=w, aligned_embed_dim=w, num_tokens_in_slice=t,
                num_heads=2, num_kv_heads=2, head_dim=w, eps=eps, epsilon=eps)
    if name.startswith("topk"):
        dims.update(n_experts=w, n_experts_or_keys=w, k=3)
        scores = np.stack([rng.permutation(w) for _ in range(t)]).astype("f4") / 4
        order = np.argsort(-scores, axis=1)[:, :3].astype("i4")
        best = np.take_along_axis(scores, order, axis=1)
        probs = _probability(best)
        if "backward" in name:
            grad = data(t, 3)
            given.update(indices=order, weights=probs.astype("f4"), d_weights=grad)
            dx = np.zeros_like(scores)
            dx[np.arange(t)[:, None], order] = probs * (grad - (probs * grad).sum(1, keepdims=True))
            return dict(d_scores=dx)
        if "batched" in name:
            given.update(scores=scores)
            return dict(indices=order, weights=probs)
        given.update(scores=scores[0])
        return (dict(indices=order[0], values=best[0]) if name == "topk_f32"
                else dict(indices=order[0], weights=probs[0]))
    if name.startswith(("im2patch", "patch2im")):
        dims.update(C=3, H=4, W=6, P=2)
        image = data(3, 4, 6)
        patches = image.reshape(3, 2, 2, 3, 2).transpose(1, 3, 0, 2, 4).copy()
        if name.startswith("patch2im"):
            given.update(d_patches=patches)
            return dict(d_image=image)
        given.update(image=image)
        return dict(patches=patches)
    if name == "feature_concat_2way":
        dims.update(main_dim=5, branch_slice_dim=3, num_branch_slices=2)
        a, b = data(t, 5), data(t, 6)
        given.update(main_input=a, branch_input=b)
        return dict(output=np.column_stack((a, b)))
    if name == "embedding_forward_bf16":
        dims.update(token_count=t, vocab_size=5, context_window=6, embed_dim=11, add_pos=1)
        tok, pos = data(5, w), data(6, w)
        given.update(token_ids=np.array([2, -1, 5, 3], dtype="i4"),
                     token_embeddings=tok, pos_embeddings=pos)
        out = np.zeros_like(pos)
        out[:t, :11] = (tok[[2, 0, 0, 3]] + pos[:t])[:, :11]
        return dict(output=out)
    if "cross_entropy" in name:
        dims.update(vocab_size=w)
        y = np.array([0, 2, 3, 12], dtype="i4")
        logits = data(t, w)
        given.update(logits=logits, targets=y)
        p = _probability(logits)
        loss = -np.log(p[np.arange(t), y]).mean()
        p[np.arange(t), y] -= 1
        return dict(loss_out=np.array([loss]), d_logits=p / t)
    if name.startswith("causal_softmax"):
        dims.update(aligned_context_window=7)
        scores = data(2, 7, 7)
        given.update(scores=scores)
        expected = scores.copy()
        for i in range(t):
            expected[:, i, :i+1] = _probability(scores[:, i, :i+1])
            expected[:, i, i+1:t] = 0
        return dict(scores=expected)
    if name.startswith("recurrent_dt"):
        dims.update(state_dim=w)
        x, b, a = data(t, 2), data(2), data(2, w)
        given.update(alpha=x, dt_bias=b, a=a)
        return dict(gate=np.logaddexp(0, x + b)[..., None] * a)
    if name.startswith(("recurrent_", "sigmoid", "swiglu", "gelu")):
        x = data(t, w) if name.startswith(("recurrent_", "swiglu")) else data(w)
        sig = 1 / (1 + np.exp(-x.astype("f8")))
        if name.startswith("gelu"):
            given.update(data=x)
            y = 0.5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+0.044715*x**3)))
            return dict(data=y.astype("f2").astype("f4") if "ggml" in name else y)
        if name.startswith("recurrent_"):
            given.update(x=x)
            return dict(out=x * sig if "silu" in name else sig)
        if name.startswith("swiglu"):
            up = data(t, w)
            given.update(gate=x, up=up, input=np.column_stack((x, up)))
            return dict(output=x * sig * up)
        given.update(input=x)
        return dict(output=sig)
    if "qkv" in name or "linear_q4k" in name:
        from tests.test_v8_intellect3_gguf import q4_k_blocks
        low = "q4k" in name
        h = 256 if low else 32
        count = t if "prefill" in name else 1
        dims.update(embed_dim=h, hidden=h, q_dim=8, kv_dim=4, seq_len=count, M=8, K=h)
        x, gamma = data(count, h), data(h)
        given.update(x=x, gamma=gamma, rms_weight=gamma)
        norm = x * gamma / np.sqrt(np.mean(x.astype("f8")**2, axis=1, keepdims=True) + eps)
        expected = dict(normed=norm, x_norm=norm)
        if "linear" in name:
            scale = -norm.flat[np.abs(norm).argmax()] / 127
            norm = np.rint(norm / scale) * scale
        for label, size in (("q", 8), ("k", 4), ("v", 4)):
            if low:
                packed, weight = q4_k_blocks(rng, size)
                given["w" + label] = packed
            else:
                weight = data(size, h)
                given["w" + label] = given["W" + label] = weight
            expected[label+"_out"] = expected[label.upper()] = norm @ weight.reshape(size, h).T
        if "linear" in name:
            given["W_q4k"] = given["wq"]
            return dict(y=expected["q_out"])
        return {key: value for key, value in expected.items() if key in given["_outputs"]}
    assert "norm" in name
    count = 1 if "fixed_chunk" in name else t*2 if "gemma4" in name else t
    x, gamma, beta = data(count, w), data(w), data(w)
    given.update(input=x, input_slice_base=x, gamma=gamma, beta=beta)
    centered = x.astype("f8")
    mean = centered.mean(axis=1)
    if "layernorm" in name:
        centered -= mean[:, None]
    inv = 1 / np.sqrt((centered**2).mean(axis=1) + eps)
    y = centered * inv[:, None]
    if "no_weight" not in name and "gemma4" not in name:
        y *= gamma
    if "layernorm" in name:
        y += beta
    return {key: mean if key.startswith("mean") else inv if key.startswith("rstd") else y
            for key in given["_outputs"]}


@pytest.mark.parametrize("provider", [
    "embedding_forward_bf16",
    "fused_rmsnorm_linear_q4k",
    "unfused_rmsnorm_linear_q4k_ref",
    "fused_rmsnorm_qkv_prefill",
    "unfused_rmsnorm_qkv_prefill",
    "rmsnorm_qkv_fp32_fused",
    "rmsnorm_qkv_fp32_fused_v2",
    "rmsnorm_qkv_fp32_fused_v3",
    "rmsnorm_qkv_q4k_fused",
    "rmsnorm_qkv_separate_fp32",
    "gelu_ggml_native_inplace",
    "gelu_fast_inplace_bf16",
    "ck_layernorm_row_fixed_chunk4_f32",
    "layernorm_forward_rolled_slice",
    "layernorm_naive_serial",
    "layernorm_forward_rolled_slice_bf16",
    "layernorm_forward_unrolled_slice_bf16",
    "softmax_cross_entropy_loss_ptref",
    "softmax_cross_entropy_loss_bf16",
    "recurrent_dt_gate_expanded_forward",
    "recurrent_sigmoid_forward_ggml",
    "recurrent_sigmoid_forward_pytorch_bf16_input_fp32_output",
    "recurrent_silu_forward_pytorch_bf16_input_fp32_output",
    "gemma4_v_norm_forward",
    "rmsnorm_forward_native",
    "rmsnorm_forward_no_weight",
    "rmsnorm_forward_no_weight_llama_production",
    "rmsnorm_forward_bf16",
    "sigmoid_forward_bf16",
    "causal_softmax_head_major",
    "causal_softmax_head_major_exact",
    "causal_softmax_head_major_bf16",
    "swiglu_forward_ggml_split",
    "swiglu_forward_bf16",
    "topk_batched_f32",
    "topk_f32",
    "topk_softmax_backward_f32",
    "topk_softmax_f32",
    "feature_concat_2way",
    "patch2im",
    "im2patch_bf16",
    "patch2im_bf16",
])
def test_operator_leaf(tmp_path, provider):
    _run_operator_leaf(tmp_path, provider, "portable")


def test_rolled_layernorm_unaligned_rows(tmp_path):
    # The 13-float stride breaks alignment even for aligned base pointers.
    from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
    try:
        checked_target_flags("avx2")
    except ValueError as exc:
        pytest.skip(str(exc))
    _run_operator_leaf(tmp_path, "layernorm_forward_rolled_slice", "avx2")


def _run_operator_leaf(tmp_path, provider, target_isa):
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
                "float" if key in ("eps", "epsilon") else "int")
            bindings[key] = (typ, dims[key])
            continue
        typ = param["cast"]
        if key.startswith("scratch"):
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
        tmp_path, {"function": "ck_operator_leaf", "params": params}, [call],
        mode=spec["selection"]["phases"][0], provider_warnings="report", target_isa=target_isa)
    assert run(*args) == 0
    for key, reference in expected.items():
        actual = storage[key]
        if actual.dtype == np.uint16:
            np.testing.assert_array_equal(actual, _bf16(reference))
        else:
            np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-5)
