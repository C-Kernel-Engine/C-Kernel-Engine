"""Standalone comparisons for providers in the v8 circuit resolver snapshot."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def engine():
    os.environ.setdefault("CK_SLEEF_LIBRARY", str(Path(torch.__file__).parent / "lib/libtorch_cpu.so"))
    return ct.CDLL(str(Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"))


def invoke(engine, name, *args, status=False):
    fn = getattr(engine, name)
    params = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            assert arg.is_contiguous() and arg.dtype == torch.float32
            params.append(ct.c_void_p(arg.data_ptr()))
        elif isinstance(arg, np.ndarray):
            assert arg.flags.c_contiguous
            params.append(ct.c_void_p(arg.ctypes.data))
        elif arg is None:
            params.append(ct.c_void_p())
        elif isinstance(arg, float):
            params.append(ct.c_float(arg))
        elif isinstance(arg, int):
            params.append(ct.c_int(arg))
        else:
            assert isinstance(arg, ct.c_size_t)
            params.append(arg)
    fn.argtypes = list(map(type, params))
    fn.restype = ct.c_int if status else None
    return fn(*params)


def values(*shape, seed=1):
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=rng).bfloat16().float()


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
        # Prefix maxima give the rescaling coefficients independently of the
        # kernel's running softmax. Round each value update to FP16.
        keys = k[:, :3].repeat_interleave(2, 0)
        vals = v[:, :3].repeat_interleave(2, 0)
        scores = (q[:, None] * keys).sum(-1, keepdim=True) / 4
        peaks = scores.cummax(1).values
        weights = (scores - peaks).exp()
        acc = vals[:, 0]
        for i in range(1, 3):
            acc = (acc * (peaks[:, i - 1] - peaks[:, i]).exp()).half().float()
            acc = (acc + weights[:, i] * vals[:, i]).half().float()
        ref = acc / (scores - peaks[:, -1:]).exp().sum(1)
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


@pytest.mark.parametrize("op", ["gemv", "gemm"])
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
    if op == "gemm":
        invoke(engine, "gemm_nt_q8_0_q8_0_contract", x, packed, bias, y, 3, 7, 64)
        np.testing.assert_array_equal(y, x @ w.T + bias)
    else:
        invoke(engine, "gemv_q8_0_q8_0_contract", y[0], packed, x[0], 7, 64)
        np.testing.assert_array_equal(y[0], w @ x[0])


def test_q5_dispatch(engine):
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
    bias = np.arange(7, dtype="f4")
    y = np.full((3, 7), np.nan, dtype="f4")
    scratch = np.zeros(4096, dtype="u1")
    invoke(engine, "gemm_nt_q5_k_parallel_dispatch_with_scratch",
           x, packed, bias, y, 3, 7, 256, scratch, ct.c_size_t(scratch.nbytes))
    np.testing.assert_array_equal(y, x.sum(1, keepdims=True) * codes * 0.25 + bias)
