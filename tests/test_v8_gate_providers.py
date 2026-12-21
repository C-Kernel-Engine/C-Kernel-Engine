"""Compare mapped recurrent and activation providers against PyTorch."""
import ctypes as ct

import pytest
import torch

from tests.v8_provider_helpers import engine, invoke, values


@pytest.mark.parametrize("dispatch", ["forward", "parallel_dispatch"])
@pytest.mark.parametrize("gate", ["silu", "sigmoid"])
def test_norm_gate(engine, gate, dispatch):
    x = values(17, 3, 33)
    x[0, 0].zero_()
    x[-1] *= 0.001
    z = values(*x.shape, seed=2)
    weight = values(33, seed=3)
    y = torch.full_like(x, torch.nan)
    prefix = "recurrent_norm_gate" if gate == "silu" else "recurrent_norm_sigmoid_gate"
    invoke(engine, f"{prefix}_llama_avx2_{dispatch}", x, z, weight, y, *x.shape, 1e-6)
    norm = torch.nn.functional.rms_norm(x.double(), (33,), weight.double(), 1e-6)
    multiplier = torch.nn.functional.silu(z.double()) if gate == "silu" else z.double().sigmoid()
    torch.testing.assert_close(y, (norm * multiplier).float(), rtol=2e-6, atol=1e-6)


def test_recurrent_silu(engine):
    x = values(7, 37)
    y = torch.full_like(x, torch.nan)
    invoke(engine, "recurrent_silu_forward_ggml", x, y, *x.shape)
    torch.testing.assert_close(y, torch.nn.functional.silu(x.double()).float(), atol=1e-6, rtol=2e-6)


def test_attention_sigmoid_storage(engine):
    x, gate = (values(5, 3, 19, seed=i) + 0.0011 for i in (1, 2))
    out = torch.full_like(x, torch.nan)
    invoke(engine, "attn_gate_sigmoid_mul_pytorch_bf16_storage", x, gate, out, *x.shape)
    ref = x.bfloat16() * gate.bfloat16().sigmoid()
    torch.testing.assert_close(out, ref.float(), atol=0, rtol=0)


def test_inplace_gelu(engine):
    x = torch.tensor([-12., -10., -2., -0.75, -0.125, 0., 0.1875, 0.5, 1., 2., 10., 12.])
    x = x.repeat(5501)
    expected = torch.nn.functional.gelu(x.double(), approximate="tanh").half().float()
    invoke(engine, "gelu_ggml_inplace", x, ct.c_size_t(x.numel()))
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


def test_hyper_injection(engine):
    residual = values(7, 3, 19)
    block = values(7, 19, seed=2)
    weights = values(7, 3, seed=3)
    y = torch.full_like(residual, torch.nan)
    invoke(engine, "hyper_stream_inject_f32", residual, block, weights, y, *y.shape)
    torch.testing.assert_close(y, residual + block[:, None] * weights[..., None], rtol=0, atol=0)
