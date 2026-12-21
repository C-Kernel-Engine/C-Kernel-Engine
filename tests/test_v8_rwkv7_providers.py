"""Independent RWKV-7 block references for the v8 circuit provider audit."""

import ctypes as ct
import math

import pytest
import torch

from tests.v8_provider_helpers import bf16_bits, engine, invoke, values


WIDTH = 17


def vector(seed):
    return values(WIDTH, seed=seed) / 4


def output():
    return torch.full((WIDTH,), torch.nan)


def check(actual, expected):
    torch.testing.assert_close(actual, expected.float(), atol=1e-6, rtol=2e-6)


def test_shifts(engine):
    x, previous = vector(1), vector(2)
    weights = [vector(i) for i in range(3, 9)]
    results = [output() for _ in weights]
    carry = output()
    assert invoke(engine, "ck_rwkv7_time_mix_shifts", x, previous, *weights,
                  *results, carry, WIDTH, status=True) == 0
    for weight, result in zip(weights, results):
        check(result, torch.lerp(x.double(), previous.double(), weight.double()))
    assert torch.equal(carry, x)


def test_key_factor(engine):
    key, factor = vector(1), vector(2)
    expected = key * factor
    assert invoke(engine, "ck_rwkv7_apply_kk_factor", key, factor, key, WIDTH, status=True) == 0
    assert torch.equal(key, expected)


def test_scale_key(engine):
    key, a, scale = vector(1), vector(2), vector(3)
    out = output()
    assert invoke(engine, "ck_rwkv7_scale_k", key, a, scale, out, WIDTH, status=True) == 0
    check(out, key.double() * (1 + (a.double() - 1) * scale.double()))


def factors(rank, seed):
    return values(WIDTH, rank, seed=seed) / 4, values(rank, WIDTH, seed=seed + 1) / 4


def test_lora_gates(engine):
    xw, xa, xg = vector(1), vector(2), vector(3)
    w1, w2 = factors(3, 4)
    a1, a2 = factors(4, 6)
    g1, g2 = factors(5, 8)
    w0, a0 = vector(10), vector(11)
    w, a, g = output(), output(), output()
    assert invoke(engine, "ck_rwkv7_lora_gates", xw, xa, xg, w1, w2, w0, a1, a2, a0,
                  g1, g2, WIDTH, 3, 4, 5, w, a, g, status=True) == 0
    check(w, -math.exp(-0.5) * torch.sigmoid(torch.tanh(xw @ w1) @ w2 + w0))
    check(a, torch.sigmoid(xa @ a1 @ a2 + a0))
    check(g, torch.sigmoid(xg @ g1) @ g2)


def test_produce(engine):
    value, out, first = vector(1), output(), output()
    assert invoke(engine, "ck_rwkv7_vgate_vmix", value, None, None, None, None, None,
                  WIDTH, 3, out, first, None, status=True) == 0
    assert torch.equal(value, out) and torch.equal(value, first)


def test_mix(engine):
    value, first, x = vector(1), vector(2), vector(3)
    w1, w2 = factors(3, 4)
    bias = vector(6)
    out, carry, gate = output(), output(), output()
    assert invoke(engine, "ck_rwkv7_vgate_vmix", value, first, x, w1, w2, bias,
                  WIDTH, 3, out, carry, gate, status=True) == 0
    expected = torch.sigmoid(x @ w1 @ w2 + bias)
    check(gate, expected)
    check(out, torch.lerp(value, first, expected))
    assert torch.equal(carry, first)


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
def test_channelmix(engine, dtype):
    hidden = 35
    x, previous, mu = vector(1), vector(2), vector(3)
    wv, wk = factors(hidden, 4)
    if dtype == "f32":
        wk, wv = wk + 0.0001, wv - 0.0001
    expected = wv.double() @ (wk.double() @ torch.lerp(
        x.double(), previous.double(), mu.double())).relu().square()
    name = "ck_rwkv7_channelmix_decode"
    if dtype == "bf16":
        name += "_bf16"
        wk, wv = bf16_bits(wk), bf16_bits(wv)
    scratch = torch.full((WIDTH + hidden,), torch.nan)
    out = output()
    assert invoke(engine, name, x, previous, mu, wk, wv, previous, out, WIDTH, hidden,
                  scratch, ct.c_size_t(scratch.numel()), status=True) == 0
    check(out, expected)
    assert torch.equal(previous, x)
