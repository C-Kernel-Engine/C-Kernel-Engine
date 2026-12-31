"""Generated execution cases for providers migrated from legacy binding tables."""

import ctypes
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _case(name):
    rng = np.random.default_rng(2205)

    def data(*dims):
        return rng.integers(-12, 13, dims).astype("f4") / 16

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def norm(x):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)

    t, h, d = 3, 2, 16
    x, y, dy = data(t, d), data(t, d), data(t, d)
    a = dict(
        tokens=t,
        num_tokens=t,
        rows=t,
        num_heads=h,
        num_kv_heads=h,
        aligned_embed_dim=d,
        aligned_head_dim=d,
        embed_dim=d,
        dim=d,
        state_dim=d,
        d_model=d,
        head_dim=d,
        eps=1e-5,
        n=x.size,
        numel=x.size,
    )
    if name.startswith("ssm_conv"):
        from tests.test_v8_state_leaf_replay import _reference

        return a, _reference(name, rng, a, a)
    if name.startswith("rope_forward"):
        from tests.test_v8_cache_leaf_replay import _reference

        ref = _reference("rope_forward_qk_split", rng, a, a)
        if "q_split" in name:
            ref.pop("k")
        return a, ref
    if name.startswith("attention_forward"):
        decode = "decode" in name
        shared = "shared" in name
        q = data(4, 5, d)
        k, v = (q, q) if shared else (data(2, 5, d), data(2, 5, d))
        a.update(
            q=q,
            k=k,
            v=v,
            q_token=q[:, -1].copy(),
            k_cache=k,
            v_cache=v,
            num_heads=4,
            num_tokens=5,
            kv_stride_tokens=5,
            kv_tokens=5,
            cache_capacity=5,
            sliding_window=3,
        )
        repeat = 1 if shared else 2
        score = q @ k.repeat(repeat, 0).transpose(0, 2, 1)
        if "gemma4" not in name:
            score /= np.sqrt(d)
        p = np.exp(score)
        if "full" not in name:
            p = np.tril(p)
        if "sliding" in name:
            p = np.triu(p, -2)
        result = p / p.sum(-1, keepdims=True) @ v.repeat(repeat, 0)
        return a, dict(out_token=result[:, -1]) if decode else dict(output=result)
    if name == "assistant_layer_scale_forward":
        a.update(hidden=x, scale=np.array([0.375], "f4"))
        return a, dict(hidden=x * 0.375)
    if name == "embedding_backward":
        ids = np.array([1, 3, 1], "i4")
        table = np.zeros((5, d), "f4")
        a.update(
            token_ids=ids,
            token_count=t,
            d_output=dy,
            d_token_embeddings=table.copy(),
            d_pos_embeddings=None,
            vocab_size=5,
            context_window=t,
            add_pos=0,
        )
        np.add.at(table, ids, dy)
        return a, dict(d_token_embeddings=table)
    if name == "feature_concat":
        a.update(
            main_input=x,
            branch_input=y.reshape(t, 2, -1).transpose(1, 0, 2).copy(),
            main_dim=d,
            branch_slice_dim=d // 2,
            num_branch_slices=2,
        )
        return a, dict(output=np.column_stack([x, y]))
    if name == "feature_slice_copy":
        a.update(src=x, dst=y.copy(), src_dim=d, dst_dim=d, dst_feature_offset=0)
        return a, dict(dst=x)
    if name.startswith(("geglu", "swiglu", "gelu")):
        from tests.test_v8_dense_leaf_replay import _bf16

        if name.startswith("gelu"):
            a.update(data=x)
            if "fast" in name:
                z = 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))
            else:
                z = 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))
            return a, dict(data=z)
        packed = np.column_stack([x, y])
        if "geglu" in name:
            z = np.tanh(0.7978845608 * (x + 0.044715 * x**3))
            act = 0.5 * x * (1 + z)
            derivative = 0.5 * (1 + z) + 0.5 * x * (1 - z * z) * 0.7978845608 * (1 + 3 * 0.044715 * x * x)
        else:
            z = sigmoid(x)
            act, derivative = x * z, z * (1 + x * (1 - z))
        bf = "bf16" in name
        a.update(
            input=packed,
            x=_bf16(packed) if bf else packed,
            d_out=dy,
            d_output=dy,
            scratch=np.empty(8 * x.size, "f4"),
        )
        if "backward" in name:
            key = "d_x" if "geglu" in name else "d_input"
            return a, {key: np.column_stack([dy * y * derivative, dy * act])}
        return a, {"out" if "geglu" in name else "output": _bf16(act * y) if bf else act * y}
    if name == "gemm_nt_f16_clipped":
        w, bias = data(7, d), data(7)
        a.update(A=x, B=w.astype("f2"), bias=bias, M=t, N=7, K=d)
        for key, value in zip(("input_min", "input_max", "output_min", "output_max"), (-0.5, 0.5, -1, 1)):
            a[key] = np.array([value], "f4")
        return a, dict(C=(x.clip(-0.5, 0.5) @ w.T + bias).clip(-1, 1))
    if name.startswith("gradient"):
        a.update(dst=x, src=y, grad=x, scale=0.25, max_norm=0.5)
        if "accumulate" in name:
            return a, dict(dst=x + y)
        if "clip" in name:
            mag = np.linalg.norm(x)
            return a, dict(grad=x * (0.5 / mag), result=np.array([mag], "f4"))
        return a, dict(grad=x * 0.25)
    if name == "im2patch":
        image = data(2, 8, 8)
        a.update(image=image, C=2, H=8, W=8, P=2)
        return a, dict(patches=image.reshape(2, 4, 2, 4, 2).transpose(1, 3, 0, 2, 4))
    if name.startswith("kv_cache_store"):
        kc, vc = data(2, 5, d), data(2, 5, d)
        q, v = data(2, d), data(2, d)
        a.update(kv_cache_k=kc.copy(), kv_cache_v=vc.copy(), layer=0, pos=2, max_seq_len=5, k=q, q=q, v=v)
        kc[:, 2], vc[:, 2] = q, q if "shared" in name else v
        return a, dict(kv_cache_k=kc, kv_cache_v=vc)
    if name.startswith("ck_layout"):
        z = data(2, 3, d) if "head_to" in name else data(3, 2, d)
        a.update(src=z, heads=h)
        return a, dict(dst=z.transpose(1, 0, 2))
    if name.startswith("mamba2_dt"):
        b = data(d)
        a.update(dt=x, dt_bias=b, num_heads=d, dt_min=0.2, dt_max=1.0)
        return a, dict(dt_out=np.logaddexp(0, x + b).clip(0.2, 1.0))
    if name.startswith("mamba2_in"):
        dt = data(t, h)
        a.update(projected=np.column_stack([x, y, dt]), d_mlp=0, intermediate_dim=d, conv_dim=d)
        return a, dict(gate=x, hidden_bc=y, dt=dt)
    if name.startswith("mamba2_selective"):
        state, u, dt = data(t, h, d, 4), data(t, h, d), data(t, h)
        coeff, bias, b, c = data(h), data(h), data(t, 1, 4), data(t, 1, 4)
        a.update(state_in=state, x=u, dt=dt, a=coeff, d=bias, b=b, c=c, num_groups=1, state_dim=4)
        out = state * np.exp(dt * coeff)[..., None, None] + (u * dt[..., None])[..., None] * b[:, :, None, :]
        return a, dict(state_out=out, y=(out * c[:, :, None, :]).sum(-1) + u * bias[:, None])
    if name.startswith("mamba2_rms"):
        w = data(d)
        a.update(x=x, gate=y, weight=w, inner_dim=d, group_size=8)
        return a, dict(out=norm((x * y * sigmoid(y)).reshape(t, 2, 8)).reshape(t, d) * w)
    if name.startswith("q_norm"):
        q, w = data(h, t, d), data(d)
        a.update(q=q, q_gamma=w)
        return a, dict(q=norm(q) * w)
    if name.startswith("recurrent_conv"):
        initial = data(1, 3 * d, 2)
        q, k, v = data(3, t, d)
        a.update(state_in=initial, q=q, k=k, v=v, history_len=2, num_seqs=1, q_dim=d, k_dim=d, v_dim=d)
        z = np.concatenate([initial, np.column_stack([q, k, v]).T[None]], axis=-1)
        return a, dict(conv_x=z, state_out=z[:, :, -2:])
    if name.startswith("recurrent_dt"):
        bias, w = data(d), -np.abs(data(d))
        a.update(alpha=x, dt_bias=bias, a=w, d_gate=dy, num_heads=d, state_dim=1)
        if "backward" in name:
            grad = dy * w * sigmoid(x + bias)
            return a, dict(d_alpha=grad, d_dt_bias=grad.sum(0), d_a=(dy * np.logaddexp(0, x + bias)).sum(0))
        return a, dict(gate=w * np.logaddexp(0, x + bias))
    if name.startswith("recurrent_silu"):
        a.update(x=x, d_out=dy)
        if "backward" in name:
            return a, dict(d_x=dy * sigmoid(x) * (1 + x * (1 - sigmoid(x))))
        return a, dict(out=x * sigmoid(x))
    if name.startswith("attn_gate"):
        a.update(x=x, gate=y, d_out=dy, num_heads=1)
        return a, dict(d_x=dy * sigmoid(y), d_gate=dy * x * sigmoid(y) * (1 - sigmoid(y)))
    if name.startswith(("recurrent_split", "split_qkv")):
        q, k, v = data(t, 2 * d), data(t, d), data(t, d)
        z = np.column_stack([q, k, v])
        a.update(q_dim=2 * d, k_dim=d, v_dim=d, packed_qkv=z, d_q=q, d_k=k, d_v=v, num_kv_heads=1)
        if "backward" in name:
            return a, dict(d_packed_qkv=z)
        if "head_major" in name:
            q = q.reshape(t, h, d).transpose(1, 0, 2)
        return a, dict(q=q, k=k, v=v)
    if name.startswith("split_q_gate"):
        z = np.stack([x.reshape(t, h, -1), y.reshape(t, h, -1)], axis=2).reshape(t, -1)
        a.update(q_dim=d, gate_dim=d, group_dim=d // h, d_q=x, d_gate=y, packed_qg=z)
        if "backward" in name:
            return a, dict(d_packed_qg=z)
        return a, dict(q=x, gate=y)
    if name.startswith("rmsnorm"):
        gamma = data(d)
        inv = 1 / np.sqrt(np.mean(x * x, axis=1) + a["eps"])
        a.update(input=x, gamma=gamma, d_output=dy)
        if "backward" in name:
            a.update(rstd_cache=inv)
            dx = dy * gamma
            return a, dict(
                d_input=(dx - x * (dx * x).mean(1, keepdims=True) * inv[:, None] ** 2) * inv[:, None],
                d_gamma=(dy * norm(x)).sum(0),
            )
        return a, dict(output=norm(x) * gamma, rstd_cache=inv)
    if name == "rowwise_bias_add":
        b = data(d)
        a.update(x=x, bias=b)
        return a, dict(x=x + b)
    if name.startswith("softmax_cross"):
        ids = np.array([1, 3, 5], "i4")
        a.update(logits=x, targets=ids, vocab_size=d)
        p = np.exp(x) / np.exp(x).sum(1, keepdims=True)
        loss = -np.log(p[np.arange(t), ids]).mean()
        p[np.arange(t), ids] -= 1
        return a, dict(loss_out=np.array([loss], "f4"), d_logits=p / t)
    if name.startswith(("spatial_merge", "vision_position")):
        image = data(4, 6, d)
        a.update(input=image, grid_h=4, grid_w=6, merge_size=2)
        order = np.arange(24).reshape(2, 2, 3, 2).transpose(0, 2, 1, 3).ravel()
        if "vision" in name:
            return a, dict(positions=np.stack([order // 6, order % 6] * 2).astype("i4"))
        return a, dict(output=image if "contiguous" in name else image.reshape(-1, d)[order])
    if name.startswith("speculative"):
        a.update(target_logits=np.array([0.2, 0.1, 0.8], "f4"), vocab_size=3, draft_token=1)

        def scalar(i):
            return np.array([i], "i4")

        if "verify" in name:
            return a, dict(accepted=scalar(0), verified_token=scalar(2))
        a.update(
            accepted=1,
            verified_token=2,
            token_buffer=np.zeros(4, "i4"),
            token_count=scalar(1),
            max_tokens=4,
            target_position=scalar(1),
            draft_position=scalar(1),
            accepted_count=scalar(2),
            rejected_count=scalar(0),
        )
        return a, dict(
            token_buffer=np.array([0, 2, 0, 0], "i4"),
            token_count=scalar(2),
            target_position=scalar(2),
            draft_position=scalar(2),
            accepted_count=scalar(3),
            rejected_count=scalar(0),
        )
    if name.startswith("deepseek_mla"):
        z, w = data(t, 8), data(h, 12, 8)
        a.update(heads=h, kv_lora_rank=8, qk_nope_dim=8, qk_rope_dim=4, v_dim=4)
        if "decompress" in name:
            a.update(compressed_kv=z, kv_b_proj=w)
            projected = np.einsum("tk,hdk->thd", z, w)
            return a, dict(k_nope=projected[:, :, :8], value=projected[:, :, 8:])
        qn, kn, qp, kp = data(t, h, 8), data(t, h, 8), data(t, h, 4), data(t, 4)
        angle = data(t, 2)
        a.update(
            q_nope=qn,
            k_nope=kn,
            q_pe=qp,
            k_pe=kp,
            cos=np.cos(angle),
            sin=np.sin(angle),
            kv_a_packed=np.column_stack([z, kp]),
            q_packed=np.concatenate([qn, qp], axis=-1),
        )

        def rotate(v):
            result = (v[..., ::2] + 1j * v[..., 1::2]) * np.exp(1j * angle[:, None])
            return np.concatenate([result.real, result.imag], axis=-1)

        return a, dict(
            query=np.concatenate([qn, rotate(qp)], axis=-1),
            key=np.concatenate([kn, rotate(kp[:, None]).repeat(h, 1)], axis=-1),
        )
    if name == "gemv_q5_1_q8_1":
        from tests.test_v8_quantized_leaf_replay import _weights

        w, ref = _weights(rng, "q5_1", 14)
        v = data(64)
        v[::32] = 127 / 128
        a.update(W=w, x=v, M=7, K=64)
        return a, dict(y=ref.reshape(7, 64) @ v)
    if name.startswith("nemotron_group"):
        scores = rng.random((3, 24), dtype="f4")
        bias = data(24) * 0.125
        rank = (scores + bias).reshape(3, 6, 4)
        groups = np.argsort(np.sort(rank, axis=2)[:, :, -2:].sum(2), axis=1)[:, -2:]
        mask = (np.arange(6)[None, :, None] == groups[:, None]).any(2)
        ids = np.argsort(-np.where(mask[:, :, None], rank, -np.inf).reshape(3, 24), axis=1)[:, :3]
        selected = np.take_along_axis(scores, ids, axis=1)
        a.update(
            scores=scores,
            correction_bias=bias,
            n_experts=24,
            top_k=3,
            n_group=6,
            topk_group=2,
            norm_topk_prob=1,
            routed_scaling_factor=1.5,
        )
        return a, dict(indices=ids.astype("i4"), weights=1.5 * selected / selected.sum(1, keepdims=True))
    if name.startswith(("qk_norm_backward", "recurrent_qk", "recurrent_norm")):
        import torch

        def tensor(shape):
            return torch.tensor(data(*shape), requires_grad=True)

        if name.startswith("recurrent_norm"):
            z, g, w = tensor((t, h, d)), tensor((t, h, d)), tensor((d,))
            out = torch.nn.functional.rms_norm(z, (d,), w, eps=a["eps"]) * torch.nn.functional.silu(g)
            a.update(x=z.detach().numpy(), gate=g.detach().numpy(), weight=w.detach().numpy())
            if "backward" not in name:
                return a, dict(out=out.detach().numpy())
            a["d_out"] = data(t, h, d)
            out.backward(torch.tensor(a["d_out"]))
            return a, dict(d_x=z.grad.numpy(), d_gate=g.grad.numpy(), d_weight=w.grad.numpy())
        result = {}
        for key in "qk":
            z = tensor((h, t, d))
            w = tensor((d,))
            grad = data(h, t, d)
            a["d_" + key + "_out"] = grad
            if name.startswith("qk"):
                out = torch.nn.functional.rms_norm(z, (d,), w, eps=a["eps"])
                a[key + "_in"] = z.detach().numpy()
                a[key + "_gamma"] = w.detach().numpy()
                out.backward(torch.tensor(grad))
                result["d_" + key + "_gamma"] = w.grad.numpy()
                result["d_" + key + "_in"] = z.grad.numpy()
            else:
                a.update(q_dim=h * d, k_dim=h * d)
                a[key] = z.detach().numpy()
                torch.nn.functional.normalize(z, dim=-1, eps=a["eps"]).backward(torch.tensor(grad))
                result["d_" + key] = z.grad.numpy()
        return a, result
    raise AssertionError(name)


@pytest.mark.parametrize(
    "provider",
    [
        "tokenizer_bpe_trie",
        "gradient_clip_norm_f32",
        "deepseek_mla_kv_decompress_f32",
        "deepseek_mla_partial_rope_concat_f32",
        "deepseek_mla_partial_rope_concat_packed_f32",
        "gemv_fused_q5_0_bias_parallel_omp",
        "gemv_q5_0_q8_0_parallel_omp",
        "gemv_q5_1",
        "gemv_q8_0_q8_0_parallel_omp",
        "group_limited_topk_router_sigmoid_f32",
        "nemotron_group_limited_topk_router_f32",
        "qk_norm_backward_f32",
        "recurrent_norm_gate_backward_f32",
        "recurrent_norm_gate_forward",
        "recurrent_qk_l2_norm_backward_f32",
        "adamw_update_f32",
        "add_stream_inplace",
        "add_stream_reorder_2d",
        "assistant_layer_scale_forward",
        "attention_backward_causal_head_major_gqa",
        "attention_forward_causal_head_major_shared_kv_gemma4",
        "attention_forward_causal_head_major_shared_kv_sliding_gemma4",
        "attention_forward_decode_head_major_gqa_flash_gemma4",
        "attention_forward_decode_head_major_gqa_flash_sliding_gemma4",
        "attention_forward_decode_head_major_shared_kv_gemma4",
        "attention_forward_decode_head_major_shared_kv_sliding_gemma4",
        "attention_forward_full_head_major_gqa_exact_strided",
        "attn_gate_sigmoid_mul_backward_f32",
        "bias_add",
        "deepseek_mla_kv_cache_batch_store_f32",
        "deepseek_mla_kv_cache_store_f32",
        "embedding_backward_f32",
        "feature_concat",
        "feature_slice_copy",
        "geglu_backward_exact",
        "geglu_forward_bf16",
        "geglu_forward_fp32",
        "gelu_exact_inplace",
        "gelu_fast_inplace",
        "gemm_nt_f16_clipped",
        "gemma4_final_logit_softcap_forward",
        "gemma4_vision_projector_prep_forward",
        "gradient_accumulate_f32",
        "gradient_scale_f32",
        "im2patch",
        "kv_cache_store",
        "kv_cache_store_shared_q",
        "layout_convert_head_to_token_f32",
        "layout_convert_token_to_head_f32",
        "mamba2_dt_softplus_f32",
        "mamba2_in_proj_split_f32",
        "mamba2_rmsnorm_gate_f32",
        "mamba2_selective_state_update_decode_f32",
        "q_norm_forward",
        "recurrent_conv_state_update_forward",
        "recurrent_dt_gate_backward_f32",
        "recurrent_dt_gate_forward",
        "recurrent_silu_backward_f32",
        "recurrent_silu_forward",
        "recurrent_split_conv_qkv_backward_f32",
        "recurrent_split_conv_qkv_forward",
        "recurrent_split_qkv_backward_f32",
        "recurrent_split_qkv_forward",
        "rmsnorm_backward",
        "rmsnorm_forward_kv_lora",
        "rope_forward_q_gemma4",
        "rope_forward_qk_gemma4",
        "rowwise_bias_add",
        "softmax_cross_entropy_loss",
        "spatial_average_pool_contiguous",
        "spatial_merge_2x2",
        "spatial_merge_contiguous_tiled",
        "speculative_commit_one_i32",
        "speculative_verify_greedy_f32",
        "split_q_gate_backward_f32",
        "split_q_gate_forward",
        "split_qkv_packed_head_major_forward",
        "ssm_conv1d_backward",
        "ssm_conv1d_forward",
        "swiglu_backward_exact",
        "swiglu_forward",
        "swiglu_forward_exact",
        "vision_position_ids_2d_merge",
    ],
)
def test_migrated_leaf(tmp_path, provider, monkeypatch, request):
    from scripts.check_kernel_source_abi import signature
    from tests.test_v8_decision_provider_replay import _provider_call
    from tests import test_v8_circuit_providers as cases
    from tests import test_v8_provider_gradients as grads
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay
    from codegen_checked_calls_v8 import _kernel_map

    monkeypatch.setenv("CK_NUM_THREADS", "2")
    spec = _kernel_map(Path(__file__).resolve().parents[1], provider, replay=True)
    impl = spec["impl"]
    name = impl["function"]
    oracles = {
        "gemv_fused_q5_0_bias_parallel_omp": (cases.test_q5_0_product, name),
        "gemv_q5_0_q8_0_parallel_omp": (cases.test_q5_0_product, name),
        "gemv_q8_0_q8_0_parallel_omp": (cases.test_q8_product, "packed"),
        "group_limited_topk_router_sigmoid_f32": (cases.test_group_router,),
        "adamw_update_f32": (cases.test_adamw,),
        "add_stream_inplace": (cases.test_add, name),
        "add_inplace_f32": (cases.test_add, name),
        "add_stream_reorder_2d": (cases.test_vision_tiles,),
        "attention_backward_causal_head_major_gqa": (grads.test_grouped_causal_gradient,),
        "deepseek_mla_kv_cache_batch_store_f32": (cases.test_mla, "batch"),
        "deepseek_mla_kv_cache_store_f32": (cases.test_mla, "store"),
        "gemma4_final_logit_softcap_forward": (cases.test_logits, name),
        "gemma4_vision_projector_prep_forward": (cases.test_projector,),
        "spatial_average_pool_contiguous": (cases.test_vision_pool,),
    }
    if name == "ck_tokenizer_encode":
        from tests.tokenizer_trie_fixture import trie_handle

        handle = trie_handle(tmp_path, request, impl["sources"])
        text = "aabéb".encode()
        args = dict(tok=handle, text=text, text_len=len(text), ids=np.full(8, -1, "i4"), max_ids=8)
        expected = dict(ids=np.array([0, 2, 3, 1, -1, -1, -1, -1], "i4"), result=np.array([4], "i4"))
    elif name in oracles:
        args, expected = {}, {}
    else:
        args, expected = _case(name)
    for key, ref in expected.items():
        if ref.dtype.kind in "ui":
            args.setdefault(key, np.full(ref.shape, 99, dtype=ref.dtype))
        else:
            args.setdefault(key, np.full(ref.shape, np.nan, "f4"))
    inputs, params = {}, []
    for arg in signature(name, impl["c_declaration"])[1]:
        key, typ = arg["name"], arg["type"]
        value = args[key] if name not in oracles else None
        if isinstance(value, np.ndarray):
            dtype = ctypes.c_int if "int" in typ else ctypes.c_float
            if "uint16_t" in typ:
                dtype = ctypes.c_uint16
            value = value.ctypes.data if "void" in typ else value.ctypes.data_as(ctypes.POINTER(dtype))
        inputs[key] = typ, value
    call, values = _provider_call("migrated", spec["_source_file"][:-5], inputs, params)
    call["call_abi"]["kernel_id"] = provider
    if "replay_return" in impl:
        call["returns_status"] = False
        params.append({"name": "result", "c_type": impl["replay_return"] + " *"})
        dtype = ctypes.c_int if impl["replay_return"] == "int" else ctypes.c_float
        values.append(args["result"].ctypes.data_as(ctypes.POINTER(dtype)))
    modes = spec["modes"]
    phase = "backward" if modes.get("backward") else "training" if not modes.get("inference") else "prefill"
    phase = spec.get("selection", {}).get("phases", [phase])[0]
    *_, run = compile_checked_provider_replay(
        tmp_path,
        {"function": "ck_migrated_replay", "params": params},
        [call],
        mode=phase,
        provider_warnings="report",
        target_isa="portable" if "sliding" in name else "avx2_fma_f16c",
    )
    if name in oracles:
        oracle, *extra = oracles[name]
        oracle(SimpleNamespace(**{name: run}), *extra)
        return
    assert run(*values) == 0
    for key, ref in expected.items():
        np.testing.assert_allclose(args[key], ref, atol=2e-6, rtol=1e-5, err_msg=key)
