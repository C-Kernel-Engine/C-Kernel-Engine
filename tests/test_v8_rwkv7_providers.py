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


@pytest.mark.parametrize("provider", [
    "rwkv7_channelmix_decode_bf16",
    "rwkv7_channelmix_decode_f32",
    "rwkv7_kk_factor_f32",
    "rwkv7_lora_gates_f32",
    "rwkv7_norm_kk_f32",
    "rwkv7_scale_k_f32",
    "rwkv7_time_mix_shifts_f32",
    "rwkv7_vgate_produce_f32",
    "rwkv7_vgate_vmix_f32",
    "rwkv7_wkv_decode_f32",
])
def test_generated_decode(tmp_path, provider, monkeypatch):
    """Exercise the same map in token-serial prefill and incremental decode."""
    for phase in ("prefill", "decode"):
        work = tmp_path / phase
        work.mkdir()
        _generated_decode_phase(work, provider, phase, monkeypatch)


def _generated_decode_phase(tmp_path, provider, phase, monkeypatch):
    """Run the same Torch oracles through the map's generated C entry point."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from scripts.check_kernel_source_abi import signature
    from tests.test_v8_decision_provider_replay import _provider_call
    from tests.test_v8_rwkv7_decode_oracle import FIXTURE, Rwkv7DecodeOracleTest
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    kernel = json.loads(path.read_text())
    impl = kernel["impl"]
    symbol = impl["function"]
    params = []
    bindings = {p["name"]: (p["type"], None) for p in signature(symbol, impl["c_declaration"])[1]}
    call, _ = _provider_call("step", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_replay_step", "params": params}, [call],
        mode=phase, provider_warnings="report")
    runtime = SimpleNamespace(**{symbol: run})
    for width in (1, 17, 64, 65):
        monkeypatch.setitem(globals(), "WIDTH", width)
        _compare_generated(runtime, provider, FIXTURE, Rwkv7DecodeOracleTest)
        if provider in ("rwkv7_norm_kk_f32", "rwkv7_wkv_decode_f32"):
            break  # These fixtures supply their own per-head geometry.


def _compare_generated(runtime, provider, fixture, oracle_type):
    import json
    import numpy as np

    if "channelmix" in provider:
        test_channelmix(runtime, provider.split("_")[-1])
    elif "norm_kk" in provider:
        oracle = oracle_type()
        oracle.fn = runtime
        oracle.test_norm_kk_independent_heads()
    elif "wkv_decode" in provider:
        for case in json.loads(fixture.read_text())["cases"]:
            state, output = oracle_type().run_wkv(runtime, case)
            np.testing.assert_allclose(state, case["state_out"], atol=5e-5, rtol=0)
            np.testing.assert_allclose(output, case["y"], atol=5e-5, rtol=0)
    else:
        checks = {"rwkv7_kk_factor_f32": test_key_factor, "rwkv7_lora_gates_f32": test_lora_gates,
                  "rwkv7_scale_k_f32": test_scale_key, "rwkv7_time_mix_shifts_f32": test_shifts,
                  "rwkv7_vgate_produce_f32": test_produce, "rwkv7_vgate_vmix_f32": test_mix}
        checks[provider](runtime)
