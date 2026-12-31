"""Exercise checked production input, storage and normalization providers."""

import ctypes
import json
import math
from pathlib import Path

import numpy as np
import pytest


def _case(name):
    rng = np.random.default_rng(613)
    rows, width = 5, 32
    eps = 1e-5

    def rand(*shape):
        return rng.normal(size=shape).astype("f4")

    x, y = rand(rows, width), rand(rows, width)
    args = dict(tokens=rows, aligned_embed_dim=width, d_model=width, eps=eps)
    if name.startswith("audio_conv"):
        dilation = 2 if "dilated" in name else 1
        frames = width - 2 * dilation
        w, b = rand(7, rows, 3), rand(7)
        patches = np.stack([x[:, i : i + frames] for i in range(0, 3 * dilation, dilation)])
        out = np.einsum("ocd,dct->ot", w, patches) + b[:, None]
        scratch = np.empty(4096, "f4")
        args.update(
            worker_pool=None,
            worker_count=2,
            input=x,
            input_elements=x.size,
            input_stride=width,
            weight=w,
            weight_elements=w.size,
            bias=b,
            bias_elements=b.size,
            output_elements=out.size,
            output_stride=frames,
            scratch=scratch,
            scratch_elements=scratch.size,
            input_channels=rows,
            output_channels=b.size,
            input_frames=width,
            kernel_size=3,
            stride=1,
            padding=0,
            dilation=dilation,
            output_frames=frames,
        )
        return args, dict(output=out)
    if name.startswith("linear_rows"):
        from tests.test_v8_quantized_leaf_replay import _weights
        from tests.test_v8_dense_leaf_replay import _bf16, _rounded

        channels = 7
        x = rng.integers(-60, 60, (rows, 256)).astype("f4") / 128
        x[:, 0] = -127 / 128
        if "bf16" in name:
            w = _rounded(rand(channels, 256))
            data = _bf16(w)
        else:
            data, w = _weights(rng, name.split("_")[2] + "_k", channels)
        scratch = np.empty(16384, "f4")
        args.update(
            input=x,
            input_elements=x.size,
            weight=data,
            weight_bytes=data.nbytes,
            rows=rows,
            width=256,
            channels=channels,
            output_elements=rows * channels,
            work=scratch,
            work_elements=scratch.size,
        )
        return args, dict(output=x.astype("f8") @ w.reshape(channels, 256).T)
    if name.startswith("quantize_"):
        block = 32 if name.endswith("_0") else 256
        count = rows if "batch" in name else 1
        codes = rng.integers(-60, 60, (count * 2, block), dtype="i1")
        codes[:, 0] = -127
        scale = np.full((len(codes), 1), 1 / 128, "f2" if block == 32 else "f4")
        args.update(x=codes.astype("f4") / 128, k=2 * block, num_rows=count)
        fields = [scale.view("u1"), codes.view("u1")]
        if block == 256:
            fields.append(codes.reshape(len(codes), 16, 16).sum(axis=-1, dtype="<i2").view("u1"))
        return args, dict(vy=np.column_stack(fields))
    if name.startswith(("copy_", "memcpy")):
        return dict(src=x, size=x.nbytes), dict(dst=x)
    if name.startswith("embedding"):
        ids = np.array([3, 1, 2, 1, 0], "i4")
        args.update(
            token_ids=ids,
            token_count=rows,
            vocab_size=rows,
            token_embeddings=x,
            pos_embeddings=y,
            embed_dim=width,
            context_window=rows,
            add_pos=0,
        )
        return args, dict(output=x[ids])
    if name.startswith("geglu"):
        args.update(x=np.column_stack((x, y)), dim=width)
        return args, dict(out=0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))) * y)
    if name.startswith("gemm_backward"):
        w = rand(width, width)
        args.update(
            d_output=y, fc2_input=x, W_fc2=w, T=rows, aligned_in=width, aligned_out=width, num_threads=1
        )
        return args, dict(d_input=y @ w, d_W_fc2=y.T @ x, d_b_fc2=y.sum(0))
    if "residual" in name:
        args.update(a=x, b=y, d_out=x)
        if "backward" in name:
            return args, dict(d_a=x, d_b=x)
        return args, dict(out=x + y)
    gamma, beta = rand(width), rand(width)
    args.update(input=x, gamma=gamma, beta=beta, num_tokens_in_slice=rows)
    layer = name.startswith("layernorm")
    mean = x.mean(1)
    centered = x - mean[:, None] if layer else x
    inv = 1 / np.sqrt(np.mean(centered**2, axis=1) + eps)
    out = centered * inv[:, None] * gamma
    suffix = "_slice" if name == "layernorm_forward" else ""
    expected = {"output": out + beta if layer else out, "rstd_cache" + suffix: inv}
    if layer:
        expected["mean_cache" + suffix] = mean
    return args, expected


@pytest.mark.parametrize(
    "provider",
    [
        "audio_conv1d_checked_channel_major_f32",
        "audio_conv1d_checked_channel_major_f32_avx2_fma",
        "audio_conv1d_checked_channel_major_f32_avx2_parallel",
        "audio_conv1d_checked_channel_major_f32_hwfma",
        "audio_conv1d_dilated_checked_channel_major_f32",
        "audio_conv1d_dilated_checked_channel_major_f32_avx2_fma",
        "audio_conv1d_dilated_checked_channel_major_f32_avx2_parallel",
        "audio_conv1d_dilated_checked_channel_major_f32_hwfma",
        "ck_residual_add_token_major",
        "copy_last_logits",
        "embedding_forward_fp32",
        "geglu_forward_exact",
        "gemm_backward_f32",
        "layernorm_forward",
        "layernorm_fp32_exact",
        "linear_rows_bf16_rne_checked_f32",
        "linear_rows_q5_k_q8_k_checked_f32",
        "linear_rows_q6_k_q8_k_checked_f32",
        "memcpy",
        "quantize_batch_q8_0",
        "quantize_batch_q8_k",
        "quantize_row_q8_0",
        "quantize_row_q8_k",
        "quantize_row_q8_k_llama_repack",
        "residual_add_backward_f32",
        "rmsnorm_forward",
        "rmsnorm_forward_llama_production_parallel_prefill",
    ],
)
def test_input_leaf(tmp_path, provider, monkeypatch):
    from scripts.check_kernel_source_abi import signature
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    monkeypatch.setenv("CK_NUM_THREADS", "2")
    args, expected = _case(provider)
    outputs = {k: np.zeros(v.shape, "u1" if v.dtype == np.uint8 else "f4") for k, v in expected.items()}
    args.update(outputs)
    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    impl = json.loads(path.read_text())["impl"]
    bindings = {}
    for param in signature(impl["function"], impl["c_declaration"])[1]:
        key, typ = param["name"], param["type"]
        val = args[key]
        bindings[key] = (typ, val.ctypes.data if isinstance(val, np.ndarray) and "void" in typ else val)
    params = []
    call, values = _provider_call("input", provider, bindings, params)
    *_, loaded, run = compile_checked_provider_replay(
        tmp_path,
        {"function": "ck_input_replay", "params": params},
        [call],
        mode="backward" if "backward" in provider else "prefill",
        target_isa=(
            "avx2_fma" if "avx2" in provider or "hwfma" in provider or "q8_k" in provider else "portable"
        ),
        provider_warnings="report",
    )
    if provider.endswith("_avx2_parallel"):
        loaded.ck_threadpool_create.restype = ctypes.c_void_p
        loaded.ck_threadpool_destroy.argtypes = [ctypes.c_void_p]
        pool = loaded.ck_threadpool_create(2)
        assert pool
        try:
            values[values.index(None)] = pool
            assert run(*values) == 0
        finally:
            loaded.ck_threadpool_destroy(pool)
    else:
        assert run(*values) == 0
    for key, ref in expected.items():
        np.testing.assert_allclose(outputs[key], ref, rtol=2e-5, atol=1e-5, err_msg=key)
