"""Standalone comparisons for providers in the v8 circuit resolver snapshot."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.v8_provider_helpers import bf16_bits, engine, invoke, values


def exact(actual, expected):
    torch.testing.assert_close(actual, expected.bfloat16().float(), atol=0, rtol=0)


CONV = "ssm_conv1d_forward_pytorch_bf16_storage"


def test_ssm_storage(engine):
    x = values(2, 5, 9)
    w = values(5, 4, seed=2)
    y = torch.full((2, 6, 5), torch.nan)
    invoke(engine, CONV, x, w, y, 4, 5, 6, 2)
    exact(y, (x.unfold(2, 4, 1) * w[:, None, :]).sum(-1).transpose(1, 2))


def test_invalid_ssm_preserves_output(engine):
    x = torch.ones(16)
    y = torch.full_like(x, 1.001)
    before = y.clone()
    for data, weight, width in [(x, x, 0), (None, x, 1), (x, None, 1)]:
        invoke(engine, CONV, data, weight, y, width, 2, 4, 2)
        assert torch.equal(y, before)
    invoke(engine, CONV, x, x, y, 1, 2, -1, 2)
    invoke(engine, CONV, x, x, y, 1, 1 << 30, 1 << 30, 8)
    assert torch.equal(y, before)


@pytest.mark.parametrize("gate", ["silu", "sigmoid"])
def test_recurrent_gate(engine, gate):
    x = values(3, 2, 32)
    z = values(*x.shape, seed=2)
    w = values(32, seed=3)
    y = torch.full_like(x, torch.nan)
    name = "norm_gate" if gate == "silu" else "norm_sigmoid_gate"
    invoke(engine, f"recurrent_{name}_pytorch_bf16_storage", x, z, w, y, 3, 2, 32, 1e-6)
    unit = torch.nn.functional.rms_norm(x, (32,), eps=1e-6).bfloat16()
    scale = torch.nn.functional.silu(z) if gate == "silu" else z.sigmoid()
    exact(y, (unit * w.bfloat16()).float() * scale)


def test_recurrent_silu(engine):
    x = values(3, 37)
    y = torch.full_like(x, torch.nan)
    invoke(engine, "recurrent_silu_forward_pytorch_bf16_storage", x, y, 3, 37)
    exact(y, torch.nn.functional.silu(x))


def test_qwen_rms(engine):
    x = values(3, 32)
    w = values(32, seed=2)
    y = torch.full_like(x, torch.nan)
    invoke(engine, "rmsnorm_forward_qwen3next_pytorch_bf16_storage", x, w, y, None, 3, 32, 32, 1e-6)
    exact(y, torch.nn.functional.rms_norm(x, (32,), w, 1e-6))


def test_grouped_l2(engine):
    q = values(4, 4, 16)
    k = values(4, 2, 16, seed=2)
    refs = [t.bfloat16() for t in (q, k)]
    invoke(engine, "recurrent_qk_l2_norm_pytorch_bf16_storage", q, k, 4, 64, 32, 8, 16, 1e-6)
    for out, x in zip((q, k), refs):
        denom = x.square().sum(-1, keepdim=True) + 1e-6
        exact(out, x * denom.float().rsqrt().bfloat16())


@pytest.mark.parametrize("variant", ["text", "text_imrope"])
def test_mrope(engine, variant):
    q = values(4, 3, 32)
    k = values(2, 3, 32, seed=2)
    before = q.clone(), k.clone()
    invoke(engine, "mrope_qk_" + variant, q, k, 4, 2, 3, 32, 32, 7, 32,
           6, 5, 5, 0, 2048, 10000., 1., 0., 1., 32., 1.)
    theta = torch.outer(torch.arange(7, 10), 10000. ** (-torch.arange(16) / 16))
    for actual, x in zip((q, k), before):
        a, b = x.chunk(2, -1)
        ref = torch.cat((a * theta.cos() - b * theta.sin(), b * theta.cos() + a * theta.sin()), -1)
        torch.testing.assert_close(actual, ref, atol=3e-6, rtol=1e-6)


def f16kv_reference(q, keys, vals):
    # Prefix maxima give the rescaling coefficients independently of the
    # kernel's running softmax. Round each value update to FP16.
    scores = (q[:, None] * keys).sum(-1, keepdim=True) / 4
    peaks = scores.cummax(1).values
    weights = (scores - peaks).exp()
    acc = vals[:, 0]
    for i in range(1, keys.shape[1]):
        acc = (acc * (peaks[:, i - 1] - peaks[:, i]).exp()).half().float()
        acc = (acc + weights[:, i] * vals[:, i]).half().float()
    return acc / (scores - peaks[:, -1:]).exp().sum(1)


DECODE = "attention_forward_decode_head_major_gqa_flash_"


@pytest.mark.parametrize("cache", ["f16kv", "f16cache_contract", "f16cache", "gemma4"])
def test_decode(engine, cache):
    q = values(4, 16)
    k = values(2, 5, 16, seed=2)
    v = values(2, 5, 16, seed=3)
    out = torch.full_like(q, torch.nan)
    shape = (4, 2, 3, 5, 16, 16)
    if cache in ("f16kv", "gemma4"):
        invoke(engine, DECODE + cache, q, k, v, out, *shape)
    elif cache == "f16cache":
        invoke(engine, DECODE + cache, q, k.half().numpy(), v.half().numpy(), out, *shape)
    else:
        rc = invoke(engine, DECODE + cache, q, k.half().numpy(), v.half().numpy(),
                    out, *shape, 0, status=True)
        assert rc == 0
    if cache == "f16kv":
        ref = f16kv_reference(q, k[:, :3].repeat_interleave(2, 0), v[:, :3].repeat_interleave(2, 0))
        torch.testing.assert_close(out, ref, atol=2e-6, rtol=1e-6)
        return
    ref = torch.nn.functional.scaled_dot_product_attention(
        q[:, None], k[:, :3].repeat_interleave(2, 0), v[:, :3].repeat_interleave(2, 0),
        scale=1.0 if cache == "gemma4" else None)
    torch.testing.assert_close(out, ref[:, 0], atol=2e-5, rtol=1e-5)


def test_invalid_decode_stride(engine):
    x = values(2, 16)
    y = torch.zeros_like(x)
    for suffix in ("flash", "flash_f16kv", "flash_gemma4", "flash_f16cache"):
        data = x.half().numpy() if suffix.endswith("cache") else x
        invoke(engine, "attention_forward_decode_head_major_gqa_" + suffix,
               x, data, data, y, 2, 1, 1, 1, 16, 8)
        assert not y.any()
    invoke(engine, "attention_forward_chunk_head_major_gqa_flash_gemma4",
           x, x, x, y, 2, 1, 1, 1, 1, 16, 8)
    assert not y.any()


@pytest.mark.parametrize("op", ["gemv", "gemm", "gemv_q8", "gemm_q8", "bias", "packed"])
def test_q8_product(engine, op):
    rng = np.random.default_rng(24)
    codes = rng.integers(-100, 101, (7, 2, 32), dtype=np.int8)
    packed = np.empty((7, 2), dtype=[("scale", "<f2"), ("codes", "i1", (32,))])
    packed["scale"] = [0.25, 0.5]
    packed["codes"] = codes
    w = (codes * packed["scale"].astype("f4")[..., None]).reshape(7, 64)
    x = rng.integers(-100, 101, (3, 64)).astype("f4")
    x[:, ::32] = 127
    bias = np.arange(7, dtype="f4")
    y = np.full((3, 7), np.nan, dtype="f4")
    if op in ("gemm", "gemm_q8"):
        name = "gemm_nt_q8_0_q8_0_contract" if op == "gemm" else "gemm_nt_q8_0"
        invoke(engine, name, x, packed, bias, y, 3, 7, 64)
        np.testing.assert_array_equal(y, x @ w.T + bias)
    elif op == "packed":
        invoke(engine, "gemv_q8_0_q8_0_parallel_omp", y[0], packed, packed[2], 7, 64)
        np.testing.assert_array_equal(y[0], w @ w[2])
    elif op == "bias":
        invoke(engine, "gemv_fused_q8_0_bias_dispatch", y[0], packed, x[0], bias, 7, 64)
        np.testing.assert_array_equal(y[0], w @ x[0] + bias)
    else:
        name = "gemv_q8_0_q8_0_contract" if op == "gemv" else "gemv_q8_0"
        invoke(engine, name, y[0], packed, x[0], 7, 64)
        np.testing.assert_array_equal(y[0], w @ x[0])


def q5_fixture():
    # Each 256-value block has eight unit scales and zero minimum.
    packed = np.zeros((7, 176), dtype=np.uint8)
    packed[:, :2] = np.array([0.25], dtype="<f2").view("u1")
    packed[:, 4:8] = packed[:, 12:16] = 1
    codes = np.arange(7, dtype="u1") + 13
    packed[:, 16:48] = np.where(codes[:, None] >= 16, 255, 0)
    packed[:, 48:] = (codes[:, None] % 16) * 17
    x = np.ones((3, 256), dtype="f4")
    x[:, 0] = -127
    x[:, 1] = [0, 2, 4]
    return packed, codes, x


def test_q5_vector(engine):
    packed, codes, x = q5_fixture()
    out = np.full(7, np.nan, dtype="f4")
    invoke(engine, "gemv_q5_k", out, packed, x[2], 7, 256)
    np.testing.assert_array_equal(out, x[2].sum() * codes * 0.25)


def test_q5_dispatch(engine):
    packed, codes, x = q5_fixture()
    bias = np.arange(7, dtype="f4")
    y = np.full((3, 7), np.nan, dtype="f4")
    scratch = np.zeros(4096, dtype="u1")
    invoke(engine, "gemm_nt_q5_k_parallel_dispatch_with_scratch",
           x, packed, bias, y, 3, 7, 256, scratch, ct.c_size_t(scratch.nbytes))
    np.testing.assert_array_equal(y, x.sum(1, keepdims=True) * codes * 0.25 + bias)


@pytest.mark.parametrize("op", ["kv_cache_store", "kv_cache_store_f16",
                                "kv_cache_store_batch_f16", "kv_cache_store_batch_f32"])
def test_cache_storage(engine, op):
    batch = "batch" in op
    n = 3 if batch else 1
    dtype = np.float16 if op.endswith("f16") else np.float32
    data = np.random.default_rng(7).normal(size=(2, 3, n, 19)).astype("f4")
    cache = np.full((2, 3, 7, 19), -10, dtype=dtype)
    ref = cache.copy()
    ref[:, :, 7-n:] = data
    for pos in (7-n, 8-n):
        offsets = (pos, n) if batch else (0, pos)
        invoke(engine, op, *cache, *data, *offsets, 3, 19, 7)
        np.testing.assert_array_equal(cache, ref)


@pytest.mark.parametrize("op", ["final_logit_scale_f32", "final_logit_scale_muse_pytorch_bf16_storage",
                                "final_logit_softcap_muse_pytorch_bf16_storage",
                                "gemma4_final_logit_softcap_forward"])
def test_logits(engine, op):
    x = torch.linspace(-12, 12, 153).reshape(3, 51)
    source = x.bfloat16() if "muse" in op else x
    scale = 2.75
    ref = (source / scale).tanh() * scale if "softcap" in op else source * scale
    invoke(engine, op, x, 3, 51, scale)
    if "muse" in op:
        exact(x, ref)
    else:
        torch.testing.assert_close(x, ref, rtol=1e-6, atol=1e-6)


def test_logits_position(engine):
    x = values(37)
    dst = torch.zeros(5, 37)
    invoke(engine, "logits_copy_to_position", x, dst, 3, 37)
    expected = torch.zeros_like(dst)
    expected[3] = x
    assert torch.equal(dst, expected)


@pytest.mark.parametrize("op", ["add_stream_inplace", "add_inplace_f32"])
def test_add(engine, op):
    a, b = values(277), values(277, seed=5)
    expected = a + b
    invoke(engine, op, a, b, ct.c_size_t(a.numel()))
    assert torch.equal(a, expected)


def test_vision_tiles(engine):
    x = values(5, 7, 9)
    aux = values(*x.shape, seed=3)
    ref = x + aux
    tiles = [part.reshape(-1, 9) for row in ref.split(2) for part in row.split(2, dim=1)]
    invoke(engine, "add_stream_reorder_2d", x, aux, 5, 7, 9, 2)
    assert torch.equal(x.view(-1, 9), torch.cat(tiles))


def test_vision_pool(engine):
    x = values(5, 7, 9)
    out = torch.full((2, 3, 9), torch.nan)
    invoke(engine, "spatial_average_pool_contiguous", x, out, 5, 7, 9, 2)
    ref = torch.nn.functional.avg_pool2d(x.permute(2, 0, 1), 2)
    torch.testing.assert_close(out, ref.permute(1, 2, 0))


@pytest.mark.parametrize("mode", ["centered", "weighted", "unweighted"])
def test_muse_norm(engine, mode):
    for width in (32, 257, 2048):
        x, w = values(5, width), values(width, seed=8)
        # Distinguish FP32 affine parameters from prematurely rounded BF16.
        w = w + 0.0013
        y = torch.full_like(x, torch.nan)
        args = () if mode == "unweighted" else (w,)
        invoke(engine, f"rmsnorm_forward_muse_{mode}_pytorch_bf16_storage",
               x, *args, y, None, 5, width, width, 1e-6)
        weight = {"centered": 1 + w, "weighted": w, "unweighted": None}[mode]
        exact(y, torch.nn.functional.rms_norm(x, (width,), weight, 1e-6))


@pytest.mark.parametrize("mode", ["strided_f32", "fp64_sum", "kv_lora"])
def test_rms(engine, mode):
    stride = mode == "strided_f32"
    x = values(5, 41 if stride else 32)
    w = values(32, seed=4)
    y = torch.full((5, 37 if stride else 32), torch.nan)
    inv = torch.full((5,), torch.nan)
    shape = (41, 37) if stride else (32,)
    invoke(engine, "rmsnorm_forward_" + mode, x, w, y, inv, 5, 32, *shape, 1e-6)
    expected = (x[:, :32].double().square().mean(-1) + 1e-6).rsqrt()
    torch.testing.assert_close(inv, expected.float(), rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(y[:, :32], (x[:, :32] * expected[:, None] * w).float(),
                               rtol=2e-6, atol=1e-7)


def test_gemma_v_norm(engine):
    x = values(2, 5, 32)
    y = torch.full_like(x, torch.nan)
    invoke(engine, "gemma4_v_norm_forward_parallel_dispatch", x, y, None, 5, 2, 32, 1e-6)
    torch.testing.assert_close(y, torch.nn.functional.rms_norm(x, (32,), eps=1e-6))


def test_qk_double_sum(engine):
    q, k = values(4, 3, 32), values(2, 3, 32, seed=3)
    qw, kw = values(32, seed=7), values(32, seed=9)
    before = q.clone(), k.clone()
    invoke(engine, "qk_norm_forward_fp64_sum", q, k, qw, kw, 4, 2, 3, 32, 1e-6)
    for x, w, y in zip(before, (qw, kw), (q, k)):
        ref = torch.nn.functional.rms_norm(x.double(), (32,), w.double(), 1e-6)
        torch.testing.assert_close(y, ref.float(), rtol=2e-6, atol=1e-7)


def test_adamw(engine):
    w = values(71)
    m, v = torch.zeros_like(w), torch.zeros_like(w)
    param = torch.nn.Parameter(w.clone())
    opt = torch.optim.AdamW([param], lr=0.003, weight_decay=0.01, foreach=False)
    for step in range(1, 4):
        grad = values(71, seed=step + 7)
        param.grad = grad.clone()
        opt.step()
        invoke(engine, "adamw_update_f32", grad, w, m, v, ct.c_size_t(71),
               0.003, 0.9, 0.999, 1e-8, 0.01, step)
        torch.testing.assert_close(w, param.detach())
        torch.testing.assert_close(m, opt.state[param]["exp_avg"])
        torch.testing.assert_close(v, opt.state[param]["exp_avg_sq"])


def test_checked_gelu(engine):
    x = torch.linspace(-8, 8, 132).view(4, 33)
    out = torch.full((4, 35), -9.)
    scratch = torch.empty(4, 31)
    size = ct.c_size_t
    for capacity, status in [(123, -3), (124, 0)]:
        rc = invoke(engine, "gelu_rows_erf_piecewise_checked_f32",
                    x, size(132), size(33), out, size(140), size(35), scratch,
                    size(capacity), size(4), size(31), status=True)
        assert rc == status
        if status:
            assert (out == -9).all()
    assert (out[:, 31:] == -9).all()
    ref = torch.nn.functional.gelu(x[:, :31].double()).float()
    torch.testing.assert_close(out[:, :31], ref, atol=1e-6, rtol=1e-6)


def test_projector(engine):
    x = values(3, 47)
    y = torch.full_like(x, torch.nan)
    invoke(engine, "gemma4_vision_projector_prep_forward", x, y, 3, 47, 0.001, 1e-6)
    torch.testing.assert_close(y, torch.nn.functional.rms_norm(x * 0.001, (47,), eps=1e-6))


def test_decision_gate(engine):
    x = torch.linspace(-40, 40, 85).reshape(5, 17)
    bias, a = values(17), values(17, seed=4)
    out = torch.full_like(x, torch.nan)
    name = "recurrent_dt_gate_decision_f32"
    assert invoke(engine, name, x, bias, a, out, 5, 17, 2, status=True) == -1
    assert out.isnan().all()
    assert invoke(engine, name, x, bias, a, out, 5, 17, 1, status=True) == 0
    torch.testing.assert_close(out, torch.nn.functional.softplus(x + bias) * a)


def test_muse_qk(engine):
    q, k = values(4, 3, 32), values(2, 3, 32, seed=3)
    before = q.clone(), k.clone()
    invoke(engine, "qk_norm_forward_muse_unweighted_scaled_pytorch_bf16_storage",
           q, k, 4, 2, 3, 32, 1e-6, 0.375)
    for x, y, scale in zip(before, (q, k), (0.375, 1.)):
        ref = torch.nn.functional.rms_norm(x, (32,), eps=1e-6).bfloat16()
        exact(y, ref.float() * scale)


@pytest.mark.parametrize("mode", ["fp32", "bf16"])
def test_bf16_gemv(engine, mode):
    x = values(64)
    w = values(13, 64, seed=7)
    out = torch.full((13,), torch.nan)
    storage = w.bfloat16().view(torch.int16).numpy()
    name = "gemv_bf16" if mode == "fp32" else "gemv_bf16_bf16_storage"
    invoke(engine, name + "_parallel_dispatch", out, storage, x, 13, 64)
    if mode == "bf16":
        exact(out, w @ x)
    else:
        torch.testing.assert_close(out, w @ x)


def test_memcpy(engine):
    x = np.arange(1027, dtype=np.uint8)
    out = np.zeros_like(x)
    fn = engine.ck_memcpy_parallel_dispatch
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    fn.restype = ct.c_void_p
    assert fn(out.ctypes.data, x.ctypes.data, x.nbytes - 1) == out.ctypes.data
    np.testing.assert_array_equal(out[:-1], x[:-1])
    assert out[-1] == 0


@pytest.mark.parametrize("variant", ["regular", "flash_sliding", "flash_sliding_gemma4",
                                     "prefill", "prefill_gemma4"])
def test_reject_short_stride(engine, variant):
    x = values(4, 16)
    y = torch.zeros_like(x)
    if variant.startswith("prefill"):
        name = "attention_forward_causal_head_major_gqa_flash_strided_sliding"
        invoke(engine, name + variant[7:], x, x, x, y, 2, 1, 2, 16, 8, 2, 2)
    else:
        extra = () if variant == "regular" else (2,)
        invoke(engine, "attention_forward_decode_head_major_gqa_" + variant,
               x, x, x, y, 2, 1, 1, 1, 16, 8, *extra)
    assert not y.any()


@pytest.mark.parametrize("decode", [False, True])
def test_shared_sliding(engine, decode):
    x = values(2, 5, 16) / 4
    if decode:
        q = x[:, -1:].contiguous()
        y = torch.full_like(q, torch.nan)
        invoke(engine, "attention_forward_decode_head_major_shared_kv_sliding_gemma4",
               q, x, x, y, 2, 5, 5, 16, 16, 3)
    else:
        q = x
        y = torch.full_like(x, torch.nan)
        invoke(engine, "attention_forward_causal_head_major_shared_kv_sliding_gemma4",
               q, y, 2, 5, 16, 16, 5, 3)
    distance = torch.arange(5)[:, None] - torch.arange(5)
    mask = ((distance >= 0) & (distance < 3))[-q.shape[1]:]
    ref = torch.nn.functional.scaled_dot_product_attention(q, x, x, attn_mask=mask, scale=1.)
    torch.testing.assert_close(y, ref)


@pytest.mark.parametrize("variant", ["regular", "flash", "token", "block", "append"])
def test_gqa_layout(engine, variant):
    q = values(4, 3, 16)
    k = values(2, 6, 16, seed=2)
    v = values(2, 6, 16, seed=3)
    out = torch.full_like(q, torch.nan)
    if variant in ("regular", "flash"):
        q = q[:, -1:].contiguous()
        out = torch.full_like(q, torch.nan)
        invoke(engine, "attention_forward_decode_head_major_gqa_" + variant,
               q, k, v, out, 4, 2, 5, 6, 16, 16)
    elif variant == "token":
        out = torch.full((3, 4, 16), torch.nan)
        invoke(engine, "attention_forward_causal_head_major_gqa_flash_strided_token_output",
               q, k, v, out, 4, 2, 3, 16, 16, 6)
        out = out.transpose(0, 1)
    else:
        kb, vb = [x.bfloat16().view(torch.int16).numpy() for x in (k, v)]
        if variant == "block":
            assert invoke(engine, "ck_attention_decision_block", q, kb, vb, out,
                          4, 2, 3, 2, 6, 16, 16, status=True) == 0
        else:
            name = "attention_forward_causal_head_major_gqa_prefill_append_bf16cache_pytorch_contract_workspace"
            workspace = torch.empty(2, 4, 16)
            for past in (2**31 - 1, 2):
                rc = invoke(engine, name, q, kb, vb, out, 4, 2, 3, past, 6, 16, 16, 4,
                            workspace, ct.c_size_t(workspace.nbytes), status=True)
                if past == 2:
                    assert rc == 0
                else:
                    assert rc != 0 and out.isnan().all()
    end = 3 if variant == "token" else 5
    mask = torch.ones(q.shape[1], end, dtype=torch.bool)
    if variant in ("token", "append"):
        mask = mask.tril(end - q.shape[1])
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k[:, :end].repeat_interleave(2, 0), v[:, :end].repeat_interleave(2, 0), attn_mask=mask)
    if variant in ("block", "append"):
        exact(out, ref)
    else:
        torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("mode", ["batch", "store", "prefill", "decode"])
def test_mla(engine, mode):
    q = values(5, 4, 16)
    k = values(5, 2, 16, seed=3)
    v = values(5, 2, 9, seed=4)
    kc, vc = torch.full((2, 7, 20), -7.), torch.full((2, 7, 20), -8.)
    kr, vr = kc.clone(), vc.clone()
    for ref, src in ((kr, k), (vr, v)):
        ref[:, :5] = torch.nn.functional.pad(src.transpose(0, 1), (0, 20 - src.shape[-1]))
    if mode in ("batch", "store"):
        if mode == "batch":
            invoke(engine, "deepseek_mla_kv_cache_batch_store_f32",
                   kc, vc, k, v, 5, 2, 16, 9, 7, 20)
        else:
            for pos in range(5):
                invoke(engine, "deepseek_mla_kv_cache_store_f32",
                       kc, vc, k[pos], v[pos], pos, 2, 16, 9, 7, 20)
        assert torch.equal(kr, kc) and torch.equal(vr, vc)
        return
    scores = torch.empty(1024)
    out = torch.full((5, 4, 9), torch.nan)
    if mode == "prefill":
        invoke(engine, "deepseek_mla_attention_f32_parallel_dispatch", q, k, v, out,
               4, 2, 5, 16, 9, 0.375, scores, ct.c_size_t(scores.nbytes))
    else:
        for pos in range(5):
            invoke(engine, "deepseek_mla_attention_decode_f32_workspace",
                   q[pos], kr, vr, out[pos], 4, 2, pos+1, 16, 9, 7, 20,
                   0.375, scores, ct.c_size_t(scores.nbytes))
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1).repeat_interleave(2, 0),
        v.transpose(0, 1).repeat_interleave(2, 0), is_causal=True, scale=0.375)
    torch.testing.assert_close(out, ref.transpose(0, 1))


def test_decision_slots(engine):
    x = values(32)
    head = values(31, 32, seed=2)
    slots = np.array([13, 2, 0, 17], dtype=np.int32)
    logits, prob = torch.full((4,), torch.nan), torch.full((4,), torch.nan)
    assert invoke(engine, "ck_decision_slot_lm_bf16_f32", x,
                  head.bfloat16().view(torch.int16).numpy(), 32, 31, slots,
                  4, 4, logits, prob, status=True) == 0
    ref = head[slots] @ x
    torch.testing.assert_close(logits, ref)
    torch.testing.assert_close(prob, ref.softmax(0))


@pytest.mark.parametrize("op", ["gemm_nt_q4_k", "gemv_q4_k", "gemm_nt_q6_k", "gemv_q6_k"])
def test_k_products(engine, op):
    # Constant codes per row, including the sign transition in Q6_K.
    codes = np.arange(1, 8, dtype="u1")
    scale = np.array([0.25], dtype="<f2").view("u1")
    if "q4" in op:
        packed = np.zeros((7, 144), dtype="u1")
        packed[:, :2] = scale
        packed[:, 4:8] = packed[:, 12:16] = 1
        packed[:, 16:] = codes[:, None] * 17
        weights = codes.astype("f4") * 0.25
    else:
        codes += 28
        packed = np.zeros((7, 210), dtype="u1")
        packed[:, :128] = (codes[:, None] % 16) * 17
        packed[:, 128:192] = (codes[:, None] // 16) * 85
        packed[:, 192:208] = 1
        packed[:, 208:] = scale
        weights = (codes.astype("f4") - 32) * 0.25
    x = np.ones((3, 256), dtype="f4")
    x[:, 0] = -127
    x[:, 1] = [1, 2, 4]
    bias = np.arange(7, dtype="f4")
    y = np.full((3, 7), np.nan, dtype="f4")
    ref = x.sum(1, keepdims=True) * weights
    if op.startswith("gemm"):
        invoke(engine, op, x, packed, bias, y, 3, 7, 256)
        np.testing.assert_array_equal(y, ref + bias)
    else:
        invoke(engine, op, y[0], packed, x[0], 7, 256)
        np.testing.assert_array_equal(y[0], ref[0])


@pytest.mark.parametrize("op", ["gemm_nt_q5_0", "gemv_fused_q5_0_bias_dispatch",
                                "gemv_fused_q5_0_bias_parallel_omp", "gemv_q5_0_q8_0_parallel_omp"])
def test_q5_0_product(engine, op):
    rng = np.random.default_rng(12)
    weights = rng.integers(-16, 16, (7, 32), dtype="i1")
    codes = (weights + 16).astype("u1")
    packed = np.zeros((7, 22), dtype="u1")
    packed[:, :2] = np.array([0.5], dtype="<f2").view("u1")
    packed[:, 2:6] = np.packbits(codes >> 4, axis=1, bitorder="little")
    packed[:, 6:] = (codes[:, :16] & 15) | (codes[:, 16:] << 4)
    x = rng.integers(-30, 30, (3, 32)).astype("f4")
    x[:, 0] = 127
    y = np.full((3, 7), np.nan, dtype="f4")
    bias = np.arange(7, dtype="f4")
    ref = x @ weights.T * 0.5
    if op.startswith("gemm"):
        invoke(engine, op, x, packed, bias, y, 3, 7, 32)
        np.testing.assert_array_equal(y, ref + bias)
    elif "bias" in op:
        invoke(engine, op, y[0], packed, x[0], bias, 7, 32)
        np.testing.assert_array_equal(y[0], ref[0] + bias)
    else:
        activation = np.empty(34, dtype="u1")
        activation[:2] = np.array([1], dtype="<f2").view("u1")
        activation[2:] = x[0].astype("i1").view("u1")
        invoke(engine, op, y[0], packed, activation, 7, 32)
        np.testing.assert_array_equal(y[0], ref[0])


def test_embedding(engine):
    packed = np.zeros((8, 34), dtype="u1")
    packed[:, :2] = np.array([0.125], dtype="<f2").view("u1")
    codes = np.arange(256, dtype="u1").reshape(8, 32)
    packed[:, 2:] = codes
    ids = np.array([4, 1, 7, 1], dtype="i4")
    y = np.full((4, 32), np.nan, dtype="f4")
    invoke(engine, "embedding_forward_q8_0", ids, 4, 8, packed, None, y, 32, 32, 4, 0)
    np.testing.assert_array_equal(y, codes.view("i1")[ids] * 0.125)


def test_group_router(engine):
    x = values(5, 24)
    bias = values(24, seed=5) * 0.1
    indices = np.full((5, 3), -1, dtype="i4")
    weights = torch.full((5, 3), torch.nan)
    invoke(engine, "group_limited_topk_router_sigmoid_f32", x, bias, indices, weights,
           5, 24, 3, 6, 2, 1, 1.5)
    scores = x.sigmoid()
    rank = (scores + bias).view(5, 6, 4)
    groups = rank.topk(2).values.sum(-1).topk(2).indices
    mask = torch.zeros(5, 6, dtype=torch.bool).scatter_(1, groups, True)
    ids = rank.masked_fill(~mask[..., None], -torch.inf).flatten(1).topk(3).indices
    np.testing.assert_array_equal(indices, ids.numpy())
    picked = scores.gather(1, ids)
    torch.testing.assert_close(weights, 1.5 * picked / picked.sum(1, keepdim=True))


@pytest.mark.parametrize("mode", ["vision", "muse", "llama"])
def test_split_rope(engine, mode):
    q, k = values(4, 6, 32), values(2, 6, 32, seed=3)
    before = q.clone(), k.clone()
    if mode == "vision":
        invoke(engine, "rope_forward_qk_gemma4v_vision_xy", q, k, 4, 2, 6, 32, 32, 3, 32, 10000.)
    elif mode == "muse":
        invoke(engine, "rope_forward_qk_split_direct_muse_pytorch_bf16_storage",
               q, k, None, 0, 4, 2, 6, 32, 32, 3, 32, 10000.)
    else:
        invoke(engine, "rope_forward_q_split_llama_f32", q, None, 0, 4, 6, 32, 32, 3, 32, 10000.)

    def rotate(x, pos):
        a, b = x.chunk(2, -1)
        half = a.shape[-1]
        freq = 10000. ** (-torch.arange(half) / half)
        t = torch.outer(pos, freq)
        c, s = t.cos(), t.sin()
        if mode == "muse":
            a, b, c, s = (v.bfloat16() for v in (a, b, c, s))
        return torch.cat((a*c - b*s, a*s + b*c), -1).float()

    t = torch.arange(6)
    for x, y in zip(before, (q,) if mode == "llama" else (q, k)):
        if mode == "vision":
            ref = torch.cat((rotate(x[..., :16], t % 3), rotate(x[..., 16:], t // 3)), -1)
        else:
            ref = rotate(x, t + 3)
        if mode == "muse":
            exact(y, ref)
        else:
            torch.testing.assert_close(y, ref, atol=3e-6, rtol=1e-6)


def test_generated_last_logits(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "version/v8/scripts"))
    from codegen_prefill_v8 import emit_prefill_op

    code = emit_prefill_op({"op": "copy_last_logits", "function": "memmove"},
                           0, {"vocab_size": 37})
    src = tmp_path / "copy.c"
    src.write_text("""
#include <string.h>
#define A_LOGITS 16
void run(unsigned char *base, int num_tokens) {
    struct Model { unsigned char *bump; } m = {base}, *model = &m;
""" + code + "\n}\n")
    lib = tmp_path / "copy.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", str(src), "-o", str(lib)], check=True)
    compiled = ct.CDLL(str(lib))
    for n in (1, 2, 5):
        buf = np.arange(4 + n * 37 + 7, dtype="f4")
        expected = buf.copy()
        expected[4:41] = buf[4 + (n-1)*37:4 + n*37]
        invoke(compiled, "run", buf, n)
        np.testing.assert_array_equal(buf, expected)


def test_layer_embedding(engine):
    x = values(3, 32)
    layer = values(3, 2, 256, seed=7)
    gate = values(256, 32, seed=3) / 16
    proj = values(32, 256, seed=4) / 16
    w = values(32, seed=9)
    scale = torch.tensor([0.75])
    z = torch.nn.functional.gelu((x @ gate.T).half().float(), approximate="tanh")
    branch = (z.half().float() * layer[:, 1]) @ proj.T
    ref = (x + torch.nn.functional.rms_norm(branch, (32,), w, 1e-6)) * scale
    invoke(engine, "gemma4_per_layer_embed_forward", x, layer, gate, proj, w, scale,
           3, 1, 2, 32, 256, 1e-6, None, 0, 0)
    torch.testing.assert_close(x, ref, atol=3e-6, rtol=3e-6)


def test_tokenizer_trie():
    # The trie provider uses longest matches. This fixture has no merge table.
    root = Path(__file__).resolve().parents[1]
    lib = ct.CDLL(str(root / "build/libckernel_tokenizer.so"))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.ck_tokenizer_create.argtypes = [integer]
    lib.ck_tokenizer_create.restype = ptr
    lib.ck_tokenizer_free.argtypes = [ptr]
    lib.ck_tokenizer_free.restype = None
    lib.ck_tokenizer_load_binary.argtypes = [ptr, integer, ptr, ct.c_char_p, integer, ptr]
    lib.ck_tokenizer_encode.argtypes = [ptr, ct.c_char_p, integer, ptr, integer]
    handle = lib.ck_tokenizer_create(0)
    assert handle
    try:
        offsets = np.array([0, 2, 4, 7], dtype="i4")
        vocab = b"a\0b\0ab\0\xc3\xa9\0"
        assert lib.ck_tokenizer_load_binary(handle, 4, offsets.ctypes.data, vocab, 0, None) == 0
        ids = np.full(8, -1, dtype="i4")
        text = "aabéb".encode()
        count = lib.ck_tokenizer_encode(handle, text, len(text), ids.ctypes.data, 8)
        assert count == 4
        np.testing.assert_array_equal(ids, [0, 2, 3, 1, -1, -1, -1, -1])
    finally:
        lib.ck_tokenizer_free(handle)


@pytest.mark.parametrize("mode", ["shared", "farskip", "storage"])
def test_shared_expert(engine, mode):
    x = values(5, 16) / 2
    routed = values(5, 16, seed=2)
    residual = values(5, 16, seed=3)
    gate = values(12, 16, seed=4) / 4
    up = values(12, 16, seed=5) / 4
    down = values(16, 12, seed=6) / 4
    weights = tuple(map(bf16_bits, (gate, up, down)))
    main, free = (torch.full_like(x, torch.nan) for _ in range(2))

    def store(t):
        return t.bfloat16().float() if mode == "storage" else t

    act = store(torch.nn.functional.silu(store(x @ gate.T)))
    branch = store(store(act * store(x @ up.T)) @ down.T)
    mlp = store(routed + branch)
    if mode == "shared":
        invoke(engine, "moe_swiglu_shared_forward_bf16_parallel_dispatch",
               x, routed, *weights, main, 5, 16, 12)
        torch.testing.assert_close(main, mlp)
    else:
        kind = "pytorch_bf16_storage" if mode == "storage" else "bf16"
        invoke(engine, f"farskip_swiglu_shared_combine_{kind}_parallel_dispatch",
               x, routed, residual, *weights, main, free, 5, 16, 12)
        compare = exact if mode == "storage" else torch.testing.assert_close
        compare(main, store(residual + mlp))
        compare(free, store(residual + branch))


def test_routed_expert(engine):
    x = values(3, 16) / 2
    gate = values(4, 12, 16, seed=5) / 4
    up = values(4, 12, 16, seed=6) / 4
    down = values(4, 16, 12, seed=7) / 4
    ids = np.array([[3, 1], [0, 2], [1, 0]], dtype="i4")
    route = torch.tensor([[0.2, 0.8], [0.7, 0.3], [0.5, 0.5]])
    actual = torch.full_like(x, torch.nan)
    invoke(engine, "moe_swiglu_expert_forward_bf16_parallel_dispatch",
           x, ids, route, *map(bf16_bits, (gate, up, down)), actual, 3, 16, 12, 4, 2)
    ref = torch.zeros_like(x)
    for r in range(3):
        for e, weight in zip(ids[r], route[r]):
            act = torch.nn.functional.silu(gate[e] @ x[r]) * (up[e] @ x[r])
            ref[r] += weight * (down[e] @ act)
    torch.testing.assert_close(actual, ref)


@pytest.mark.parametrize("rows,width", [(1, 17), (257, 73)])
def test_layernorm_dispatch(engine, rows, width):
    x = values(rows, width)
    x[0].fill_(2.0)  # zero variance still requires epsilon and beta
    gamma, beta = values(width, seed=2), values(width, seed=3)
    y = torch.full_like(x, torch.nan)
    mean = torch.full((rows,), torch.nan)
    rstd = torch.full_like(mean, torch.nan)
    invoke(engine, "layernorm_fp32_exact_parallel_dispatch",
           x, gamma, beta, y, mean, rstd, rows, width, 1e-5)
    ref = torch.native_layer_norm(x.double(), (width,), gamma.double(), beta.double(), 1e-5)
    for actual, expected in zip((y, mean, rstd), ref):
        torch.testing.assert_close(actual, expected.reshape_as(actual).float(), rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("inplace", [False, True])
def test_ggml_swiglu(engine, inplace):
    rows, width = 65, 257
    x = values(rows, 2 * width)
    gate, up = x.double().chunk(2, dim=1)
    expected = (torch.nn.functional.silu(gate) * up).float()
    out = x.view(-1)[:rows * width].view(rows, width) if inplace else torch.full_like(expected, torch.nan)
    invoke(engine, "swiglu_forward_ggml", x, out, rows, width)
    torch.testing.assert_close(out, expected, rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("biased", [False, True])
def test_fp16_projection(engine, biased):
    m, n, k = 5, 7, 65
    # Exact half inputs isolate dot products, row tails and bias broadcasting.
    x = values(m, k)
    weight = values(n, k, seed=2).half()
    bias = values(n, seed=3) if biased else None
    out = torch.full((m, n), torch.nan)
    invoke(engine, "gemm_nt_f16", x, weight.numpy(), bias, out, m, n, k)
    ref = x.double() @ weight.double().T
    if biased:
        ref += bias.double()
    torch.testing.assert_close(out, ref.float(), rtol=2e-6, atol=3e-6)


def test_f16kv_prefill_workspace(engine):
    q = values(4, 3, 16)
    k = values(2, 5, 16, seed=2) + 0.0031
    v = values(2, 5, 16, seed=3) - 0.0067
    scratch = torch.full((2, *k.shape), torch.nan)
    out = torch.full_like(q, torch.nan)
    invoke(engine, "attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace",
           q, k, v, out, 4, 2, 3, 16, 16, 5, scratch, ct.c_size_t(scratch.nbytes))
    rounded = torch.stack([k, v]).half().float()
    torch.testing.assert_close(scratch, rounded, atol=0, rtol=0)
    keys, vals = rounded.repeat_interleave(2, dim=1)
    for t in range(3):
        ref = f16kv_reference(q[:, t], keys[:, :t + 1], vals[:, :t + 1])
        torch.testing.assert_close(out[:, t], ref, atol=2e-6, rtol=1e-6)


@pytest.mark.parametrize("route", ["single", "auto"])
def test_fp16_cache_append(engine, route):
    q = values(4, 3, 16)
    k, v = (values(2, 8, 16, seed=i) for i in (2, 3))
    out = torch.full_like(q, torch.nan)
    token = torch.empty(2, 4, 16)
    args = [2, token, ct.c_size_t(token.nbytes)]
    suffix = "contract"
    if route == "auto":
        # Short append below the reuse threshold takes the single-range path.
        suffix = "auto"
        args = [7, token, ct.c_size_t(token.nbytes), None, ct.c_size_t(0),
                4, 2, 16, 64, 128, 2, 64, 1]
    symbol = "attention_forward_causal_head_major_gqa_prefill_append_f16cache_" + suffix + "_workspace"
    for past in (2**31 - 1, 6, 2):
        rc = invoke(engine, symbol, q, k.half().numpy(), v.half().numpy(), out,
                    4, 2, 3, past, 8, 16, 16, *args, status=True)
        if past != 2:
            assert rc == -1 and out.isnan().all()
        else:
            assert rc == 0
    for t in range(3):
        keys, vals = (x[:, :3 + t].repeat_interleave(2, 0) for x in (k, v))
        ref = f16kv_reference(q[:, t], keys, vals)
        torch.testing.assert_close(out[:, t], ref, atol=2e-6, rtol=1e-6)


def test_bf16_cache_decode(engine):
    q = values(4, 16)
    k, v = (values(2, 8, 16, seed=i) for i in (2, 3))
    out = torch.full_like(q, torch.nan)
    assert invoke(engine, "attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract",
                  q, bf16_bits(k), bf16_bits(v), out, 4, 2, 5, 8, 16, 16, 4, status=True) == 0
    keys, vals = (x[:, :5].repeat_interleave(2, 0) for x in (k, v))
    exact(out, torch.nn.functional.scaled_dot_product_attention(q[:, None], keys, vals)[:, 0])


def test_bf16_prefill_rejects_overflow(engine):
    q = values(4, 3, 16)
    kv = bf16_bits(values(2, 8, 16))
    out = torch.full_like(q, torch.nan)
    assert invoke(engine, "attention_forward_causal_head_major_gqa_prefill_full_bf16cache_pytorch_contract",
                  q, kv, kv, out, 4, 2, 3, 2**31 - 1, 8, 16, 16, 4, status=True) == -1
    assert out.isnan().all()


@pytest.mark.parametrize("storage", ["bf16", "f16kv"])
def test_full_grouped_attention(engine, storage):
    q = values(4, 5, 16)
    k, v = (values(2, 8, 16, seed=i) for i in (2, 3))
    out = torch.full_like(q, torch.nan)
    name = "sdpa_bf16_storage" if storage == "bf16" else "tiled_f16kv_fp32_strided"
    invoke(engine, "attention_forward_full_head_major_gqa_" + name,
           q, k, v, out, 4, 2, 5, 16, 16, 8)
    keys, vals = (x[:, :5].repeat_interleave(2, 0) for x in (k, v))
    scores = (q @ keys.transpose(1, 2)) / 4
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    if storage == "bf16":
        # The unnormalized probabilities are stored in BF16 before the value dot.
        exact(out, (weights.bfloat16().float() @ vals) / weights.sum(-1, keepdim=True))
    else:
        torch.testing.assert_close(out, scores.softmax(-1) @ vals, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("window", [0, 2])
def test_gemma_cache(engine, phase, window):
    """Exercise the mapped no-scale selectors with a prior prefix and unused cache rows."""
    count = 3 if phase == "prefill" else 1
    q = values(4, count, 16) / 4
    k, v = (values(2, 8, 16, seed=i) for i in (2, 3))
    out = torch.full_like(q, torch.nan)
    extra = [window] if window else []
    variant = "sliding_gemma4" if window else "gemma4"
    if phase == "prefill":
        name = "attention_forward_causal_head_major_gqa_prefill_append_f16cache_" + variant + "_workspace"
        token = torch.empty(2, 4, 16)
        args = [count, 5 - count, 8, 16, 16, *extra, 6, token, ct.c_size_t(token.nbytes)]
    else:
        name = "attention_forward_decode_head_major_gqa_f16cache_" + variant + "_contract"
        args = [5, 8, 16, 16, *extra, 5]
    assert invoke(engine, name, q, k.half().numpy(), v.half().numpy(), out,
                  4, 2, *args, status=True) == 0
    for row in range(count):
        end = 5 - count + row + 1
        start = max(0, end - window) if window else 0
        keys, vals = (x[:, start:end].repeat_interleave(2, 0) for x in (k, v))
        logits = (q[:, row:row + 1] * keys).sum(-1, keepdim=True)
        ref = (logits.softmax(1).half().float() * vals).sum(1)
        torch.testing.assert_close(out[:, row], ref, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("rows", [1, 65])
def test_accurate_projection(engine, rows):
    # Cross the 4,096-output dispatch threshold and the 128-input tile.
    x = values(rows, 131) + 0.001
    weight = values(65, 131, seed=2)
    bias = values(65, seed=3)
    out = torch.full((rows, 65), torch.nan)
    invoke(engine, "gemm_nt_bf16_accurate_storage_parallel_dispatch",
           x, bf16_bits(weight), bias, out, rows, 65, 131)
    expected = x.bfloat16().double() @ weight.double().T + bias.double()
    exact(out, expected.float())


@pytest.mark.parametrize("variant", ["llama_f32", "pytorch_bf16"])
def test_full_softmax_router(engine, variant):
    logits = torch.tensor([[1., -1., 3., 2., -7., 0., 4., -3., 1.5],
                           [4., 3., 0., -1., 5., 1., 2., 1.5, 4.5]])
    indices = np.full((2, 4), -1, dtype=np.int32)
    out = torch.full((2, 4), torch.nan)
    query = engine.moe_softmax_topk_router_workspace_bytes
    query.argtypes, query.restype = [ct.c_int], ct.c_size_t
    workspace = np.empty(query(9), dtype=np.uint8)
    symbol = "moe_softmax_topk_router_" + variant + "_workspace"
    for size in (workspace.nbytes - 1, workspace.nbytes):
        rc = invoke(engine, symbol, logits, indices, out, 2, 9, 4, 1.25,
                    workspace, ct.c_size_t(size), status=True)
        if size < workspace.nbytes:
            assert rc != 0 and out.isnan().all() and (indices == -1).all()
        else:
            assert rc == 0
    weights, selected = logits.double().softmax(-1).topk(4)
    np.testing.assert_array_equal(indices, selected.numpy())
    expected = (weights / weights.sum(-1, keepdim=True) * 1.25).float()
    if variant == "pytorch_bf16":
        exact(out, expected)
    else:
        torch.testing.assert_close(out, expected, atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_ple_stages(engine, dtype):
    rows, streams, width, taps, dilation = 5, 2, 32, 3, 2
    history = (taps - 1) * dilation
    x, key = (values(rows, streams, width, seed=i) for i in (1, 2))
    value = values(rows, width, seed=3)
    norms = [values(streams, width, seed=i) for i in (4, 5, 6)]
    weights = values(streams, width, taps, seed=7) + 0.001
    weights = weights.to(torch.float16 if dtype == "fp16" else torch.bfloat16)
    state = values(history, streams, width, seed=8) + 0.002
    carry = torch.full_like(state, torch.nan)
    output, *scratch = [torch.full_like(x, torch.nan) for _ in range(5)]
    invoke(engine, "qwen4_ple_gate_conv_inject_llama_" + dtype, x, key, value,
           *norms, weights.view(torch.int16).numpy(), output, *scratch, state,
           carry, rows, streams, width, taps, dilation, 1e-6)

    def norm(tensor, weight):
        return torch.nn.functional.rms_norm(tensor.double(), (width,), eps=1e-6) * weight.double()

    k, q = norm(key, norms[0]), norm(x, norms[1])
    dot = (k * q).sum(-1, keepdim=True) / width**0.5
    gate = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot).sigmoid()
    gated = gate * value[:, None]
    normalized = norm(gated, norms[2])
    for actual, expected in zip(scratch, (k, q, gated, normalized)):
        torch.testing.assert_close(actual, expected.float(), rtol=3e-6, atol=1e-6)
    window = torch.cat((state.double(), normalized))
    torch.testing.assert_close(carry, window[-history:].float(), rtol=3e-6, atol=1e-6)
    if dtype == "bf16":
        window = window.float().bfloat16().double()
    frames = window.unfold(0, history + 1, 1)[..., ::dilation]
    conv = (frames * weights.double()).sum(-1)
    ref = x + gated + torch.nn.functional.silu(conv)
    torch.testing.assert_close(output, ref.float(), rtol=3e-6, atol=2e-6)


@pytest.mark.parametrize("storage", ["fp32", "bf16"])
def test_vision_rotary_dispatch(engine, storage):
    tokens, dim = 35, 32
    positions = torch.stack((torch.arange(tokens) // 7, torch.arange(tokens) % 7)).int()
    q = values(4, tokens, dim)
    k = values(2, tokens, dim, seed=2)
    before = q.clone(), k.clone()
    variant = "bf16_storage_" if storage == "bf16" else ""
    invoke(engine, "mrope_qk_vision_" + variant + "parallel_dispatch",
           q, k, positions.numpy(), 4, 2, tokens, dim, dim, dim, 8, 8, 0, 0,
           32768, 10000., 1., 0., 1., 32., 1.)
    freq = 10000. ** (-torch.arange(8, dtype=torch.float64) / 8)
    angles = (positions.T[..., None] * freq).flatten(1)
    for source, actual in zip(before, (q, k)):
        a, b = source.double().chunk(2, -1)
        expected = torch.cat((a * angles.cos() - b * angles.sin(),
                              b * angles.cos() + a * angles.sin()), -1).float()
        if storage == "bf16":
            exact(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)


def test_mixed_fp16_projection(engine):
    # Preserve information lost if the activation is rounded to FP16. Use
    # actual encoder K, odd tails, and a shape large enough for row dispatch.
    rng = torch.Generator().manual_seed(703)
    for m, n, k in [(3, 11, 4304), (65, 67, 81)]:
        x = torch.randn(m, k, generator=rng)
        w = (torch.randn(n, k, generator=rng) / k**0.5).half()
        x[:, 0] = 12.8231
        w[0].zero_()
        w[0, 0] = 1
        ref = (x.double() @ w.double().T).float()
        for bias in (None, torch.randn(n, generator=rng)):
            out = torch.full((m, n), torch.nan)
            invoke(engine, "gemm_nt_f16_fp32_input", x, w.numpy(), bias, out, m, n, k)
            expected = ref if bias is None else ref + bias
            torch.testing.assert_close(out, expected, rtol=3e-6, atol=5e-6)
            assert torch.equal(out[:, 0], expected[:, 0])
            assert not torch.equal(x[:, 0], x[:, 0].half().float())


def test_layernorm_unrolled_slice(engine):
    for width in (32, 65, 768):
        x = values(3, width)
        x[0].fill_(2.0)
        gamma, beta = values(width, seed=2), values(width, seed=3)
        y = torch.full_like(x, torch.nan)
        mean = torch.full((3,), torch.nan)
        rstd = torch.full_like(mean, torch.nan)
        invoke(engine, "layernorm_forward_unrolled_slice",
               x, gamma, beta, y, mean, rstd, 3, width, 1e-5)
        ref = torch.native_layer_norm(x.double(), (width,), gamma.double(), beta.double(), 1e-5)
        for actual, expected in zip((y, mean, rstd), ref):
            torch.testing.assert_close(actual, expected.reshape_as(actual).float(), rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("strict", [False, True])
def test_gemma4_full_unit_scale(engine, strict):
    _check_full_attention(engine, strict, "attention_forward_full_head_major_gqa_flash_strided_gemma4", 1.0)


@pytest.mark.parametrize("strict", [False, True])
def test_siglip_full_attention(engine, strict):
    _check_full_attention(engine, strict, "attention_forward_full_head_major_gqa_flash_strided", 32 ** -0.5)


def _check_full_attention(engine, strict, symbol, scale):
    rng = torch.Generator().manual_seed(330)
    q = torch.randn(4, 7, 32, generator=rng) * 0.25
    k, v = torch.randn(2, 2, 11, 32, generator=rng)
    out = torch.full_like(q, torch.nan)
    original = engine.ck_strict_parity_enabled()
    try:
        engine.ck_set_strict_parity(int(strict))
        invoke(engine, symbol,
               q, k, v, out, 4, 2, 7, 32, 32, 11)
    finally:
        engine.ck_set_strict_parity(original)
    keys, values = (x[:, :7].half().float().repeat_interleave(2, dim=0) for x in (k, v))
    expected = ((q @ keys.transpose(-1, -2)) * scale).softmax(-1) @ values
    torch.testing.assert_close(out, expected, atol=2e-6, rtol=2e-6)


def test_gemma4_clipped_projection(engine):
    rng = np.random.default_rng(312)
    x = rng.normal(size=(5, 37)).astype("f4")
    w = rng.normal(size=(11, 37)).astype("f2")
    bias = rng.normal(size=11).astype("f4")
    limits = np.array([-1.25, 1.0, -2.0, 2.5], dtype="f4")
    y = np.full((5, 11), np.nan, dtype="f4")
    invoke(engine, "gemm_nt_f16_clipped_n8", x, w, bias,
           *(limits[i:i+1] for i in range(4)), y, 5, 11, 37)
    ref = np.broadcast_to(bias, y.shape).copy()
    rounded = x.clip(*limits[:2]).astype("f2").astype("f4")
    for i in range(37):
        ref += rounded[:, i, None] * w[None, :, i].astype("f4")
    np.testing.assert_array_equal(y, ref.clip(*limits[2:]))


@pytest.mark.parametrize("half", [False, True])
def test_gemma4_strict_causal_token_output(engine, monkeypatch, half):
    monkeypatch.setenv("CK_STRICT_ATTN_F16_UNFUSED", "1" if half else "0")
    rng = torch.Generator().manual_seed(331)
    q = torch.randn(4, 5, 32, generator=rng) * 0.25
    k, v = torch.randn(2, 2, 5, 32, generator=rng)
    out = torch.full((5, 4, 32), torch.nan)
    original = engine.ck_strict_parity_enabled()
    try:
        engine.ck_set_strict_parity(1)
        invoke(engine, "attention_forward_causal_head_major_gqa_flash_strided_gemma4_token_output",
               q, k, v, out, 4, 2, 5, 32, 32, 5)
    finally:
        engine.ck_set_strict_parity(original)
    if half:
        q, k, v = (x.half().float() for x in (q, k, v))
    scores = q @ k.repeat_interleave(2, dim=0).transpose(-1, -2)
    scores.masked_fill_(torch.ones(5, 5, dtype=torch.bool).triu(1), -torch.inf)
    probabilities = scores.softmax(-1)
    if half:
        probabilities = probabilities.half().float()
    expected = probabilities @ v.repeat_interleave(2, dim=0)
    torch.testing.assert_close(out, expected.transpose(0, 1), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("strict", [False, True])
def test_exact_router_bias_order(engine, strict):
    # Cross the dispatch threshold. Integer factors keep every product exact,
    # while the first two terms expose when the bias enters the FP32 sum.
    rows, width, channels = 33, 19, 129
    rng = np.random.default_rng(49)
    a = rng.integers(-8, 9, (rows, width)).astype(np.float32)
    b = rng.integers(-8, 9, (channels, width)).astype(np.float32)
    bias = rng.integers(-4, 5, channels).astype(np.float32)
    a[0] = 0
    a[0, :2] = (2**24, -(2**24))
    b[0, :2] = 1
    bias[0] = 1
    out = np.full((rows, channels), np.nan, dtype=np.float32)
    expected = np.zeros_like(out)
    if strict:
        expected += bias
    for k in range(width):
        expected += np.outer(a[:, k], b[:, k])
    if not strict:
        expected += bias
    assert expected[0, 0] == (0 if strict else 1)
    original = engine.ck_strict_parity_enabled()
    try:
        engine.ck_set_strict_parity(int(strict))
        invoke(engine, "gemm_nt_fp32_exact_parallel_dispatch",
               a, b, bias, out, rows, channels, width)
    finally:
        engine.ck_set_strict_parity(original)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_native_rmsnorm_dispatch(engine, strict, strided):
    rows, width = 33, 67
    pitch = width + 5 if strided else width
    x = values(rows, pitch)
    x[:, width:] = torch.nan
    gamma = values(width, seed=2)
    out = torch.full((rows, width), torch.nan)
    inv = torch.full((rows,), torch.nan)
    original = engine.ck_strict_parity_enabled()
    try:
        engine.ck_set_strict_parity(int(strict))
        if strided:
            invoke(engine, "rmsnorm_forward_strided_f32", x, gamma, out, inv,
                   rows, width, pitch, width, 1e-6)
        else:
            invoke(engine, "rmsnorm_forward_parallel_dispatch", x, gamma, out, inv,
                   rows, width, width, 1e-6)
    finally:
        engine.ck_set_strict_parity(original)
    active = x[:, :width].double()
    reference = (active.square().mean(-1) + 1e-6).rsqrt()
    torch.testing.assert_close(inv, reference.float(), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(out, (active * reference[:, None] * gamma).float(),
                               atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("shared", [False, True])
def test_nvfp4_swiglu(engine, shared):
    rng = np.random.default_rng(411)
    rows, width, experts = 3, 64, 3
    hidden = rng.standard_normal((rows, width), dtype=np.float32)
    # One NVFP4 block per row. The low and high nibbles each encode eight
    # values within every group of sixteen. UE4M3 codes 48/56/64 give
    # scales 1/4, 1/2 and 1 for the doubled E2M1 lookup table.
    lut = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32)
    args, matrices = [], []
    for _ in range(3):
        codes = rng.integers(0, 16, (experts, width, 4, 16), dtype=np.uint8)
        packed = (codes[..., :8] | (codes[..., 8:] << 4)).reshape(experts, width, 32)
        powers = rng.integers(0, 3, (experts, width, 4), dtype=np.uint8)
        scales = np.array([1/64, 1/32, 1/16], np.float32)
        args.extend([np.concatenate((48 + 8*powers, packed), axis=-1), scales])
        decoded = lut[codes] * np.exp2(powers.astype(np.float32) - 2)[..., None]
        matrices.append(decoded.reshape(experts, width, width) * scales[:, None, None])

    def q8(x):
        blocks = x.reshape(-1, 32)
        peak = np.abs(blocks).max(axis=1, keepdims=True)
        factor = np.divide(127, peak, out=np.zeros_like(peak), where=peak != 0)
        return (np.rint(blocks * factor) * (peak / 127).astype(np.float16)).reshape(x.shape)

    avx2 = engine.ck_nvfp4_uses_avx2()

    def dot(matrix, vector):
        if not avx2:
            # The portable kernel rounds once per sixteen-value subgroup.
            groups = (matrix.astype(np.float64) * vector).reshape(width, 4, 16).sum(-1)
            result = np.zeros(width, np.float32)
            for block in groups.T:
                result += block.astype(np.float32)
            return result
        # Each group of four products is exactly representable for this
        # dyadic fixture. Sum the two halves before reducing the eight lanes.
        partials = (matrix.astype(np.float64) * vector).reshape(width, 2, 8, 4).sum(-1)
        lanes = partials.sum(1).astype(np.float32)
        pairs = lanes[:, :4] + lanes[:, 4:]
        return (pairs[:, 0] + pairs[:, 1]) + (pairs[:, 2] + pairs[:, 3])

    def expert(x, index):
        gate, up, down = (w[index] for w in matrices)
        h = q8(x)
        g = dot(gate, h)
        return dot(down, q8((g / (1 + np.exp(-g))) * dot(up, h)))

    query = engine.moe_swiglu_nvfp4_workspace_bytes
    query.argtypes, query.restype = [ct.c_int, ct.c_int], ct.c_size_t
    scratch = np.empty(query(width, width), np.uint8)
    out = np.full_like(hidden, np.nan)
    if shared:
        routed = rng.standard_normal(hidden.shape, dtype=np.float32)
        expected = 0.75 * (routed + np.stack([expert(x, 0) for x in hidden]))
        symbol = "moe_swiglu_shared_forward_nvfp4_workspace"
        inputs = [hidden, routed, *args, out, rows, width, width, 0.75]
    else:
        indices = np.array([[2, 0], [1, 2], [0, 1]], np.int32)
        weights = np.array([[0.25, 0.75], [0.5, 0.5], [0.875, 0.125]], np.float32)
        expected = np.stack([sum(w * expert(x, i) for i, w in zip(ids, probs))
                             for x, ids, probs in zip(hidden, indices, weights)])
        symbol = "moe_swiglu_expert_forward_nvfp4_workspace"
        inputs = [hidden, indices, weights, *args, out, rows, width, width, experts, 2]
    assert invoke(engine, symbol, *inputs, scratch, ct.c_size_t(scratch.nbytes - 1), status=True) != 0
    assert np.isnan(out).all()
    assert invoke(engine, symbol, *inputs, scratch, ct.c_size_t(scratch.nbytes), status=True) == 0
    np.testing.assert_array_equal(out, expected)


def test_regular_decode_strict_cache(engine):
    rng = torch.Generator().manual_seed(861)
    q = torch.randn(4, 16, generator=rng)
    k, v = torch.randn(2, 2, 9, 16, generator=rng)
    k[:, 5:] = v[:, 5:] = torch.nan
    out = torch.full_like(q, torch.nan)
    original = engine.ck_strict_parity_enabled()
    try:
        engine.ck_set_strict_parity(1)
        invoke(engine, "attention_forward_decode_head_major_gqa_regular",
               q, k, v, out, 4, 2, 5, 9, 16, 16)
    finally:
        engine.ck_set_strict_parity(original)
    keys, vals = (t[:, :5].half().float().repeat_interleave(2, 0) for t in (k, v))
    ref = f16kv_reference(q.half().float(), keys, vals)
    torch.testing.assert_close(out, ref, atol=2e-6, rtol=1e-6)
