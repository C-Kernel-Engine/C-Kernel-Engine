"""Small numerical comparisons for the map-owned checked C call path."""

import ctypes as ct

import numpy as np
import pytest
import torch

from tests.test_v8_comparison_replay import checked_entry
from tests.v8_provider_helpers import engine

pytestmark = pytest.mark.usefixtures("engine")


def bf16(x):
    return torch.from_numpy(x).bfloat16().float().numpy()


def bits(x):
    return torch.from_numpy(x).bfloat16().view(torch.int16).numpy()


def data(*shape):
    return ((np.arange(np.prod(shape), dtype="f4") % 13 - 6) / 8).reshape(shape)


def out(*shape):
    return np.full(shape, np.nan, "f4")


def close(x, y, tol=2e-6):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol, equal_nan=False)


def generated(path, name, *, mode=None):
    _, call = checked_entry(path, name, mode=mode)

    def run(*args):
        values = [x.ctypes.data if isinstance(x, np.ndarray) else x for x in args]
        call.argtypes = call.full_types
        assert call(*values) == 0

    return run


@pytest.mark.parametrize(
    "provider",
    [
        "attention_causal_head_major_bounded_f32",
        "attention_forward_causal_head_major_gqa_flash_strided",
        "attention_forward_causal_head_major_gqa_flash_strided_gemma4",
        "attention_forward_causal_head_major_gqa_flash_strided_sliding",
        "attention_forward_causal_head_major_gqa_flash_strided_sliding_gemma4",
        "attention_forward_causal_head_major_gqa_flash_strided_sliding_gemma4_token_output",
        "attention_forward_causal_head_major_gqa_flash_strided_token_output",
        "attention_forward_causal_head_major_gqa_llama_regular_strided_sliding",
        "attention_forward_cross_head_major_gqa_sdpa_bf16_storage_workspace",
        "attention_forward_decode_head_major_gqa_flash_sliding",
        "attention_forward_decode_head_major_gqa_llama_regular_sliding",
        "attention_forward_full_head_major_gqa_flash_strided_bf16_storage",
        "attention_forward_full_head_major_gqa_ggml_strided",
    ],
)
def test_attention(tmp_path, provider):
    run = generated(tmp_path, provider)
    # Identical keys give equal attention mass. Values vary by token and lane.
    t, d = 2, 32
    q = data(t, d)
    k = np.tile(data(d), (t, 1))
    v = np.stack([data(d), data(d) + 0.5])
    y = out(t, d)
    work = [np.empty(65536, "f4") for _ in range(3)]
    scratch = [a for buf in work for a in (buf, ct.c_size_t(buf.nbytes))]
    ref = v.mean(0)
    if "decode" in provider:
        extras = scratch if "regular" in provider else []
        run(q, k, v, y, 1, 1, t, t, d, d, t, *extras)
        close(y[0], ref)
        return
    if "prefill_full" in provider:
        run(q, bits(k), bits(v), y, 1, 1, t, 0, t, d, d, 4)
    elif "cross" in provider:
        run(q, k, v, y, 1, 1, t, t, d, d, t, *scratch[:4])
    elif "bounded" in provider:
        run(q, q.size, k, k.size, v, v.size, work[0], work[0].size, y, y.size, 1, 1, t, d)
    else:
        extra = [t] if "sliding" in provider else []
        if "regular" in provider or "ggml" in provider:
            extra += scratch
        run(q, k, v, y, 1, 1, t, d, d, t, *extra)
    expected = np.stack([v[0] if "causal" in provider or "prefill_full" in provider else ref, ref])
    close(y, expected, 1e-5)


@pytest.mark.parametrize(
    "provider",
    [
        "attn_gate_sigmoid_mul_forward",
        "attn_gate_softplus_mul_forward",
        "audio_relu_inplace_f32",
        "ck_residual_add_token_major_bf16_storage",
        "geglu_forward_ggml_native",
        "geglu_forward_quick",
        "geglu_forward_quick_fp16_table",
        "gelu_erf_bf16_storage",
        "gelu_pytorch_tanh_bf16_storage",
        "gelu_rows_vector_erf_checked_f32",
        "gelu_rows_vector_erf_pool_checked_f32",
        "im2patch_fp16_round_f32",
        "kv_cache_store_batch_bf16",
        "kv_cache_store_bf16",
        "ssm_conv1d_forward_llama_fma",
        "ssm_conv1d_forward_llama_production",
        "swiglu_forward_pytorch_bf16_storage",
    ],
)
def test_pointwise(tmp_path, provider, monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("CK_BLAS_LIBRARY", str(Path(torch.__file__).parent / "lib/libtorch_cpu.so"))
    phases = ("prefill", "decode") if provider == "attn_gate_softplus_mul_forward" else (None,)
    for phase in phases:
        work = tmp_path / (phase or "default")
        work.mkdir()
        _pointwise_phase(work, provider, phase)


def _pointwise_phase(tmp_path, provider, phase):
    run = generated(tmp_path, provider, mode=phase)
    x = data(3, 32)
    y = out(*x.shape)
    if provider.startswith("attn_gate"):
        gate = data(3, 2) if "softplus" in provider else data(3, 32)
        run(x, gate, y, 3, 2, 16)
        scale = np.logaddexp(0, gate) if "softplus" in provider else 1 / (1 + np.exp(-gate))
        close(y, x * (scale.repeat(16, axis=1) if scale.shape[1] == 2 else scale))
    elif provider.startswith("audio_relu"):
        ref = np.maximum(x, 0)
        run(x, x.size)
        close(x, ref)
    elif provider.startswith("ck_residual"):
        run(x, x, y, 3, 32)
        close(y, 2 * x)
    elif provider.startswith(("geglu", "swiglu")):
        packed = np.concatenate((x, -x), axis=1)
        run(packed, y, 3, 32)
        if "quick" in provider:
            gate = x / (1 + np.exp(-1.702 * x))
            if "table" in provider:
                gate = gate.astype("f2").astype("f4")
        elif "swiglu" in provider:
            gate = bf16(x / (1 + np.exp(-x)))
        else:
            gate = torch.nn.functional.gelu(torch.from_numpy(x), approximate="tanh").numpy()
        ref = gate * (-x)
        close(y, bf16(ref) if "swiglu" in provider else ref, 5e-4 if "ggml" in provider else 2e-6)
    elif provider.startswith("gelu"):
        approx = "tanh" if "tanh" in provider else "none"
        ref = torch.nn.functional.gelu(torch.from_numpy(x), approximate=approx).numpy()
        if "rows" in provider:
            run(x, x.size, 32, y, y.size, 32, out(8192), 8192, 3, 32)
            close(y, ref)
        else:
            run(x, x.size)
            close(x, bf16(ref))
    elif provider.startswith("im2patch"):
        image = data(2, 8, 8)
        patches = out(4, 4, 2, 2, 2)
        run(image, patches, 2, 8, 8, 2)
        close(patches, image.reshape(2, 4, 2, 4, 2).transpose(1, 3, 0, 2, 4))
    elif provider.startswith("ssm_conv"):
        w = data(4, 3)
        src = data(2, 4, 8)
        y = out(2, 6, 4)
        run(src, w, y, 3, 4, 6, 2)
        close(
            y,
            (np.lib.stride_tricks.sliding_window_view(src, 3, axis=2) * w[:, None, :])
            .sum(-1)
            .transpose(0, 2, 1),
        )
    elif provider.startswith("kv_cache"):
        batch = "batch" in provider
        count = 2 if batch else 1
        cache = np.zeros((2, 5, 32), dtype="u2")
        other = cache.copy()
        run(cache, other, x, -x, *([1, count] if batch else [0, 1]), 1, 32, 5)
        np.testing.assert_array_equal(cache[0, 1 : 1 + count], bits(x[:count]).view("u2"))
        np.testing.assert_array_equal(other[0, 1 : 1 + count], bits(-x[:count]).view("u2"))
    else:
        raise AssertionError(provider)


@pytest.mark.parametrize(
    "provider",
    [
        "layernorm_bf16_pytorch_welford",
        "layernorm_bf16_storage",
        "qk_norm_forward_llama_production",
        "qk_norm_forward_pytorch_bf16_storage",
        "qk_norm_forward_qwen4_pytorch_bf16_storage",
        "recurrent_qk_l2_norm_forward",
        "recurrent_qk_l2_norm_pytorch_fp32_output",
        "rmsnorm_forward_llama_production",
        "rmsnorm_forward_pytorch_bf16_storage",
        "rmsnorm_forward_strided_pytorch_bf16_storage",
    ],
)
def test_normalization(tmp_path, provider):
    dual_phase = {"rmsnorm_forward_llama_production", "qk_norm_forward_llama_production"}
    phases = ("prefill", "decode") if provider in dual_phase else (None,)
    for phase in phases:
        work = tmp_path / (phase or "default")
        work.mkdir()
        _normalization_phase(work, provider, phase)


def _normalization_phase(tmp_path, provider, phase):
    run = generated(tmp_path, provider, mode=phase)
    x = np.tile(np.array([-0.5, 0.5], dtype="f4"), (3, 16))
    gamma = np.full(32, 0.5, "f4")
    y = out(*x.shape)
    eps = 1e-6
    if provider.startswith("qk_norm"):
        ref = x.copy()
        k = -x
        run(x, k, gamma, gamma, 1, 1, 3, 32, eps)
        close(x, ref, 5e-6)
        close(k, -ref, 5e-6)
    elif provider.startswith("recurrent_qk"):
        k = -x
        ref = x / np.sqrt((x * x).sum(1, keepdims=True) + eps)
        run(x, k, 3, 32, 32, 32, eps)
        close(x, ref, 1e-3 if "bf16" in provider else 1e-6)
        close(k, -ref, 1e-3 if "bf16" in provider else 1e-6)
    elif provider.startswith("layernorm"):
        run(x, gamma, gamma, y, out(3), out(3), 3, 32, eps)
        close(y, x + 0.5, 5e-6)
    else:
        extra = [32] if "strided" in provider else []
        run(x, gamma, y, out(3), 3, 32, 32, *extra, eps)
        close(y, x, 5e-6)


@pytest.mark.parametrize(
    "provider",
    [
        "alignment_attention_dtw_f32",
        "attention_cross_backward_checked_f32",
        "attention_cross_sgemm_pool_checked_f32",
        "attention_last_query_prob_trace_f32",
        "audio_apply_frame_mask_channel_major_f32",
        "audio_conv1d_depthwise_channel_major_f32_checked",
        "audio_dither_pytorch_f32",
        "audio_masked_group_norm_channel_major_f32",
        "audio_noise_counter_gaussian_f32",
        "audio_preemphasis_pytorch_f32",
        "audio_subframe_expand_add_f32",
        "audio_torch_cpu_randn_f32",
        "concat_i32_checked",
        "copy_i32_span_checked",
        "deepseek_mla_attention_bf16_phases",
        "deepseek_mla_attention_decode_bf16_phases",
        "diffusion_guidance_f32_checked",
        "equal_i32_scalar_checked",
        "gemm_backward_input_accum64_f32",
        "indexed_rows_train_f32",
        "layernorm_rows_pool_checked_param_epsilon_f32",
        "layernorm_train_backward_f32",
        "layernorm_train_forward_f32",
        "position_embeddings_add",
        "position_embeddings_add_at_offset",
        "position_embeddings_add_gemma4v_xy",
        "position_embeddings_add_tiled_2d",
        "repetition_penalty_last_row_checked_f32",
        "scalar_exp_clamped_backward_checked_f32",
        "scalar_sigmoid_backward_checked_f32",
        "scale_vector_backward_checked_f32",
        "select_next_id_checked_f32",
        "sinusoidal_interleaved_features_f32_checked",
    ],
)
def test_components(tmp_path, provider, monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("CK_BLAS_LIBRARY", str(Path(torch.__file__).parent / "lib/libtorch_cpu.so"))
    run = generated(tmp_path, provider)
    x = data(4, 8)
    b = data(8)
    y = out(*x.shape)
    scratch = out(65536)
    ids = np.array([3, 1, 2, 0], "i4")
    integers = np.full(12, -1, "i4")
    if provider.startswith("alignment"):
        from tests.test_v8_alignment_attention_dtw import reference

        weights = np.random.default_rng(170).uniform(0.01, 1, (2, 4, 8)).astype("f4")
        run(
            weights,
            64,
            2,
            4,
            8,
            8,
            32,
            3,
            out(32),
            32,
            out(32),
            32,
            out(45),
            45,
            np.zeros(45, "u1"),
            45,
            integers,
            4,
        )
        np.testing.assert_array_equal(integers[:4], reference(weights, 3))
    elif provider.startswith("attention_cross_backward"):
        q, k, v = map(torch.tensor, [x, data(3, 8), -data(3, 8)])
        for z in (q, k, v):
            z.requires_grad_()
        ref = ((q @ k.T) / np.sqrt(8)).softmax(-1) @ v
        ref.backward(torch.tensor(x))
        dq, dk, dv = out(4, 8), out(3, 8), out(3, 8)
        run(
            x,
            32,
            data(3, 8),
            24,
            -data(3, 8),
            24,
            x.copy(),
            32,
            dq,
            32,
            dk,
            24,
            dv,
            24,
            scratch,
            scratch.size,
            4,
            3,
            1,
            8,
        )
        for got, z in zip((dq, dk, dv), (q, k, v)):
            close(got, z.grad.numpy())
    elif provider.startswith("attention_cross"):
        monkeypatch.setenv("CK_BLAS_LIBRARY", "libblas.so.3")
        k = data(3, 8)
        run(x, 32, k, 24, -k, 24, y, 32, scratch, scratch.size, 4, 3, 1, 8)
        close(y, torch.tensor(x @ k.T / np.sqrt(8)).softmax(-1).numpy() @ (-k))
    elif provider.startswith("attention_last"):
        k = data(3, 8)
        run(x, 32, k, 24, y, 32, scratch, scratch.size, 1, 0, 1, 4, 3, 3, 8, 0.5)
        close(y.ravel()[:3], torch.tensor(x[-1] @ k.T * 0.5).softmax(-1).numpy())
    elif provider.startswith("audio_apply"):
        mask = np.array([0, 1] * 4, "u1")
        run(x, mask, y, 4, 8)
        close(y, x * mask)
    elif provider.startswith("audio_masked"):
        mask = np.array([0, 1] * 4, "u1")
        run(x, mask, data(4), -data(4), y, 4, 8, 1e-5)
        z = x[:, 1::2]
        ref = (x - z.mean()) / np.sqrt(z.var() + 1e-5)
        close(y, ((ref - 1) * data(4)[:, None]) * mask)
    elif provider.startswith("audio_conv1d"):
        w = data(4, 3)
        run(x, 32, 8, w, 12, data(4), 4, y, 32, 8, scratch, scratch.size, 4, 8, 3, 1, 6)
        close(
            y[:, :6],
            (np.lib.stride_tricks.sliding_window_view(x, 3, axis=1) * w[:, None, :]).sum(-1)
            + data(4)[:, None],
        )
    elif provider.startswith("audio_dither"):
        run(x, -x, y, 32, 0.25)
        close(y, x * 0.75)
    elif provider.startswith("audio_noise"):
        z = out(8192)
        run(z, z.size, z.size, 12345, 7)
        run(y, 32, 32, 12345, 7)
        close(y.ravel(), z[:32], 0)
        assert abs(z.mean()) < 0.04 and abs(z.std() - 1) < 0.04
        run(y, 32, 32, 12345, 8)
        assert not np.array_equal(z[:32], y.ravel())
    elif provider.startswith("audio_preemphasis"):
        run(x, y, 32, 0.75)
        ref = x.ravel().copy()
        ref[1:] -= 0.75 * x.ravel()[:-1]
        close(y.ravel(), ref)
    elif provider.startswith("audio_subframe"):
        result = out(8, 8)
        run(x, data(2, 8), result, 4, 8, 2, 8)
        close(result, (x[:, None, :] + data(2, 8)).reshape(8, 8).T)
    elif provider.startswith("audio_torch"):
        run(y, 32, 147)
        close(y, torch.randn(4, 8, generator=torch.Generator().manual_seed(147)).numpy())
    elif provider.startswith("concat_i32"):
        run(ids, 4, 4, ids[::-1].copy(), 4, 4, integers, 12)
        np.testing.assert_array_equal(integers[:8], np.r_[ids, ids[::-1]])
    elif provider.startswith("copy_i32"):
        run(ids, 4, 1, integers, 12, 2, 3)
        np.testing.assert_array_equal(integers[:6], [-1, -1, 1, 2, 0, -1])
    elif provider.startswith("equal_i32"):
        run(ids, 4, ids.copy(), 4, integers, 12)
        assert integers[0] == 3
    elif provider.startswith("diffusion_guidance"):
        run(x, -x, np.array([2], "f4"), y, 32, 1)
        close(y, 3 * x)
    elif provider.startswith("deepseek_mla_attention"):
        v = data(2, 8)
        k = np.tile(b, (2, 1))
        if "decode" in provider:
            run(x, k, v, y, 1, 1, 2, 8, 8, 2, 8, 0.5, scratch, ct.c_size_t(scratch.nbytes))
            close(y[0], v.mean(0))
        else:
            run(x, k, v, y, 1, 1, 2, 8, 8, 0.5, scratch, ct.c_size_t(scratch.nbytes))
            close(y[:2], np.stack([v[0], v.mean(0)]))
    elif provider.startswith("gemm_backward"):
        w = data(8, 8)
        run(x, w, y, 4, 8, 8)
        close(y, x @ w)
    elif provider.startswith("indexed_rows"):
        run(x, 32, ids, 4, y, 32, 4, 4, 8)
        close(y, x[ids])
    elif provider.startswith("layernorm"):
        avg = x.mean(1)
        inv = 1 / np.sqrt(x.var(1) + 1e-5)
        if "backward" in provider:
            dx, dg, db = out(4, 8), np.zeros(8, "f4"), np.zeros(8, "f4")
            tx, w, bias = [torch.tensor(z, requires_grad=True) for z in [x, b, -b]]
            torch.nn.functional.layer_norm(tx, (8,), w, bias).backward(torch.tensor(x))
            run(x.copy(), x, b, avg, inv, dx, dg, db, 4, 8, 8)
            for got, z in zip((dx, dg, db), (tx, w, bias)):
                close(got, z.grad.numpy(), 1e-5)
        else:
            if "rows" in provider:
                run(x, 32, 8, b, 8, -b, 8, y, 32, 8, scratch, scratch.size, 4, 8, 1e-5)
            else:
                run(x, b, -b, y, out(4), out(4), 4, 8, 1e-5)
            close(y, (x - avg[:, None]) * inv[:, None] * b - b)
    elif provider.startswith("repetition"):
        run(x, 32, 4, 8, 8, ids, 4, 4, 2, 1, y, 32)
        ref = x[-1].copy()
        ref[ids] *= np.where(ref[ids] < 0, 2, 0.5)
        close(y[0], ref)
    elif provider.startswith("select_next"):
        run(x, 32, 4, 8, 8, 2, 1, 5, 0, 0, 0, integers, 12)
        assert integers[0] == x[-1].argmax()
    elif provider.startswith("sinusoidal"):
        run(data(4), 4, b, 8, 2.0, y, 32, 4, 4)
        phase = data(4)[:, None] * b[:4] * 2
        close(y[:, ::2], np.sin(phase))
        close(y[:, 1::2], np.cos(phase))
    elif provider.startswith("scalar_"):
        z = np.array([0.25], "f4")
        exp = "exp" in provider
        run(z, 1, -z, 1, y, 1, *([2.0] if exp else []))
        sig = 1 / (1 + np.exp(-z))
        close(y.flat[0], (-z * (np.exp(z) if exp else sig * (1 - sig)))[0])
    elif provider.startswith("scale_vector"):
        gain = np.array([0.25], "f4")
        dg = out(1)
        run(x, 32, gain, 1, -x, 32, y, 32, dg, 1, scratch, scratch.size, 32)
        close(y, -x * 0.25)
        close(dg, -(x * x).sum())
    elif provider.startswith("position_embeddings"):
        pos = data(6, 8)
        ref = x.copy()
        if "tiled" in provider:
            run(x, pos, 2, 2, 8, 1, 2)
        elif "gemma4v" in provider:
            run(x, pos, 2, 2, 8, 2)
            close(x, ref + np.tile(pos[:2], (2, 1)) + np.repeat(pos[2:4], 2, axis=0))
            return
        elif "offset" in provider:
            run(x, pos, 4, 8, 6, 1)
        else:
            run(x, pos, 4, 8, 6)
        close(x, ref + (pos[1:5] if "offset" in provider else pos[:4]))
    else:
        raise AssertionError(provider)


@pytest.mark.parametrize(
    "provider",
    [
        "audio_whisper_log_mel_reference_f32",
        "embedding_forward_bf16_fp32",
        "embedding_forward_q4_k",
        "embedding_forward_q5_0",
        "embedding_forward_q6_k",
        "embedding_forward_q8_0",
        "gemma4_per_layer_prepare_bf16_forward",
        "gemma4_per_layer_prepare_forward",
        "gemma4_per_layer_prepare_q6_k_forward",
        "gemma4_per_layer_prepare_q8_0_forward",
        "linear_rows_bf16_packed_checked",
        "prefix_cross_entropy_checked_f32",
        "projection_bf16_train_bias_forward",
        "rope_backward_qk_f32",
        "rope_backward_qk_pairwise_f32",
        "rope_forward_qk",
        "rope_forward_qk_pairwise",
        "rope_forward_qk_pairwise_llama_cpu",
        "rope_forward_qk_split",
        "rope_precompute_cache",
        "rope_precompute_cache_llama_cpu",
        "rope_precompute_cache_split",
    ],
)
def test_transform(tmp_path, provider):
    from tests.test_v8_quantized_leaf_replay import _weights

    run = generated(tmp_path, provider)
    rng = np.random.default_rng(7321)
    if provider.startswith("embedding_forward"):
        dtype = provider.removeprefix("embedding_forward_")
        if dtype == "bf16_fp32":
            ref = data(4, 256)
            payload = bits(ref)
        else:
            payload, ref = _weights(rng, dtype, 4 if dtype in ("q4_k", "q6_k") else 32)
        ids = np.array([3, 0, 3, 2], "i4")
        y = out(4, 256)
        run(ids, 4, 4, np.ascontiguousarray(payload), None, y, 256, 256, 4, 0)
        close(y, ref.reshape(4, 256)[ids])
    elif provider.startswith("gemma4_per_layer_prepare"):
        dtype = next((z for z in ["q6_k", "q8_0", "bf16"] if z in provider), "q5_k")
        if dtype == "bf16":
            ref = data(2, 256)
            weights = bits(ref)
        else:
            weights, ref = _weights(rng, dtype, 2 if dtype in ("q6_k", "q5_k") else 16)
        y = out(2, 256)
        run(
            y,
            np.zeros((2, 8), "f4"),
            np.array([1, 0], "i4"),
            np.ascontiguousarray(weights),
            np.zeros((256, 8), "u2"),
            np.ones(256, "f4"),
            2,
            1,
            8,
            256,
            2,
            1e-6,
        )
        close(y, ref.reshape(2, 256)[::-1] * 16 / np.sqrt(2))
    elif provider.startswith("rope_precompute"):
        c, s = out(4, 8), out(4, 8)
        if "split" in provider:
            run(c, s, 4, 16, 10000.0)
        else:
            run(c, s, 4, 16, 10000.0, 16, None, 1.0)
        phase = np.outer(np.arange(4), 10000 ** (-np.arange(8) / 8))
        close(c, np.cos(phase))
        close(s, np.sin(phase))
    elif provider.startswith("rope_"):
        x = data(3, 16)
        q, k = x.copy(), -x
        c = np.full((4, 8), 0.6, "f4")
        s = np.full((4, 8), 0.8, "f4")
        reverse = "backward" in provider
        paired = "pairwise" in provider
        more = [] if provider in ("rope_backward_qk_f32", "rope_forward_qk_split") else [16]
        if reverse:
            run(x.copy(), -x, q, k, c, s, 1, 1, 3, 16, 16, 1, *more)
        else:
            run(q, k, c, s, 1, 1, 3, 16, 16, 1, *more)
        a, b = (x[:, ::2], x[:, 1::2]) if paired else np.split(x, 2, axis=1)
        shift = -0.8 if reverse else 0.8
        parts = (0.6 * a - shift * b, 0.6 * b + shift * a)
        ref = np.stack(parts, axis=2).reshape(x.shape) if paired else np.hstack(parts)
        close(q, ref)
        close(k, -ref)
    elif provider.startswith("projection_bf16"):
        x, w, b = data(3, 8), data(5, 8), data(5)
        y = out(3, 5)
        sx, sw = np.zeros_like(x, dtype="u2"), np.zeros_like(w, dtype="u2")
        run(x, x.size, w, w.size, b, b.size, y, y.size, sx, sx.size, sw, sw.size, out(1024), 1024, 3, 8, 5)
        close(y, bf16(x @ w.T + b))
        np.testing.assert_array_equal(sx, bits(x).view("u2"))
        np.testing.assert_array_equal(sw, bits(w).view("u2"))
    elif provider.startswith("linear_rows"):
        x, w = data(2, 16), data(64, 16)
        block = 16
        packed = bits(w).reshape(-1, block, 8, 2).transpose(0, 2, 1, 3).copy()
        y = np.zeros((2, 64), "u2")
        run(bits(x), x.size, packed, w.size, y, y.size, y.copy(), y.size, 2, 16, 64, 4)
        np.testing.assert_array_equal(y, bits(x @ w.T).view("u2"))
    elif provider.startswith("prefix_cross"):
        x = data(2, 4)
        ids = np.array([2, 1], "i4")
        grad, loss = out(2, 4), out(1)
        run(x, 8, np.array([3, 4], "i4"), 2, ids, 2, grad, 8, loss, 1, out(9), 9, 2, 4)
        a = torch.tensor(x, requires_grad=True)
        ref = torch.nn.functional.cross_entropy(
            a.masked_fill(torch.arange(4)[None, :] >= torch.tensor([[3], [4]]), -torch.inf),
            torch.tensor(ids).long(),
        )
        ref.backward()
        close(grad, a.grad.numpy())
        close(loss, ref.item())
    elif provider.startswith("audio_whisper"):
        # A DC signal with a periodic Hann window has DC magnitude 400/2.
        filters = np.zeros((3, 201), "f4")
        filters[:, 0] = [1, 0.5, 0.25]
        y = out(3, 4)
        run(np.ones(640, "f4"), 640, filters, 3, out(4, 201), y, 4)
        ref = (np.log10(40000 * filters[:, 0]) + 4) / 4
        close(y, np.repeat(ref[:, None], 4, axis=1))
    else:
        raise AssertionError(provider)


@pytest.mark.parametrize(
    "provider",
    [
        "gated_deltanet_chunked_bf16_prefill_forward",
        "gated_deltanet_chunked_fp32_qk_beta_prefill_forward",
        "gated_deltanet_chunked_fp32_qk_triangular_prefill_forward",
        "hyper_connection_final_mix_bf16",
        "mrope_qk_imrope_positions",
    ],
)
def test_sequence(tmp_path, provider):
    if provider.startswith("gated_"):
        from types import SimpleNamespace
        from tests import test_v8_deltanet_chunked_bf16 as delta

        symbol, run = checked_entry(tmp_path, provider)
        if "bf16" in provider:
            run.argtypes = (
                [np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")] * 10
                + [ct.c_int] * 4
                + [ct.c_float]
            )
            delta.test_chunked_prefill_matches_pytorch_state_and_output(run, 17, 2, 6)
        else:
            delta.test_fp32_normalized_qk_and_beta(
                SimpleNamespace(**{symbol: run}), 26, "triangular" in provider
            )
        assert run.calls
        return
    run = generated(tmp_path, provider)
    if provider.startswith("hyper"):
        x = np.sign(data(3, 2, 16) + 0.01)
        y = out(3, 16)
        run(
            x,
            np.ones(32, "f4"),
            bits(data(8, 32)),
            np.zeros((32, 8), "u2"),
            None,
            y,
            None,
            out(3, 32),
            out(3, 8),
            out(3, 32),
            3,
            2,
            16,
            8,
            1e-6,
            0,
        )
        close(y, x.mean(1) * 0.5)
    else:
        x = data(3, 16)
        q, k = x.copy(), -x
        pos = np.tile(np.arange(3, dtype="i4"), (4, 1))
        run(q, k, pos, 1, 1, 3, 16, 16, 16, 4, 2, 2, 0, 32768, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0)
        phase = np.outer(np.arange(3), 10000 ** (-np.arange(8) / 8))
        ref = x * np.tile(np.cos(phase), 2) + np.hstack((-x[:, 8:], x[:, :8])) * np.tile(np.sin(phase), 2)
        close(q, ref)
        close(k, -ref)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_rnnt_step(tmp_path, phase):
    (tmp_path / "predict").mkdir()
    (tmp_path / "select").mkdir()
    step = generated(tmp_path / "predict", "audio_lstm_step_out_of_place_f32", mode=phase)
    x, h, c = data(3), data(2), data(2)[::-1].copy()
    wi, wh, bi, bh = data(8, 3), data(8, 2), data(8), data(8)
    hidden, cell, work = out(2), out(2), out(12)
    gates = (wi @ x + bi + wh @ h + bh).reshape(4, 2)
    i, f, o = 1 / (1 + np.exp(-gates[[0, 1, 3]]))
    expected = f * c + i * np.tanh(gates[2])
    step(x, h, c, wi, wh, bi, bh, hidden, cell, work, work.nbytes, 3, 2)
    close(cell, expected)
    close(hidden, o * np.tanh(expected))

    select = generated(tmp_path / "select", "audio_argmax_last_row_checked_f32", mode=phase)
    scores = np.array([[9, 1, 2, 0], [-1, 3, 3, 7]], dtype="f4")
    token = np.full(1, -1, dtype="i4")
    select(scores, scores.size, 2, 3, 4, token, 1)
    assert token[0] == 1
