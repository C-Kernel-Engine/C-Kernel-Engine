"""Exercise the SQLite bridge through generated native C and independent NumPy oracles."""
import ctypes
import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_decision_provider_replay import _provider_call
from tests.test_v8_audio_linear_upsample import oracle as interpolate
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay
from tests.v8_kernel_oracle_evidence import compare_serial
from version.v8.scripts.xray_kernel_ledger_v8 import history, inventory


def case(provider):
    rng = np.random.default_rng(254)
    frames, bins = 9, 17
    x = rng.standard_normal((frames, bins)).astype("f4")
    if "upsample" in provider:
        ref = interpolate(x, 3)
        out = np.full_like(ref, np.nan)
        return (dict(input=x, input_elements=x.size, output=out, output_elements=out.size,
                     frames=frames, channels=bins, factor=3), [x], ref, out, 0.0)
    if "spectrum" in provider:
        x[0, :2] = [-200, 200]
        phase = rng.uniform(-4, 4, x.shape).astype("f4")
        data = np.concatenate((x, phase), axis=1)
        polar = np.minimum(np.exp(x.astype("f8")), 3) * np.exp(1j * phase.astype("f8"))
        ref = np.stack((polar.real, polar.imag)).astype("f4")
        out = np.full_like(ref, np.nan)
        return (dict(input=data, input_elements=data.size, real=out[0], real_elements=x.size,
                     imag=out[1], imag_elements=x.size, frames=frames, bins=bins,
                     magnitude_limit=3.0), [data], ref, out, 5e-7)
    n, hop = 2 * (bins - 1), 7
    imag = rng.standard_normal(x.shape).astype("f4")
    window = np.hanning(n).astype("f4")
    waves = np.fft.irfft(x.astype("f8") + 1j * imag.astype("f8"), axis=1)
    sums = np.zeros(n + (frames - 1) * hop)
    weights = np.zeros_like(sums)
    for i, wave in enumerate(waves):
        span = slice(i * hop, i * hop + n)
        sums[span] += wave * window
        weights[span] += window.astype("f8") ** 2
    ref = (sums[5:-3] / weights[5:-3]).astype("f4")
    out = np.full_like(ref, np.nan)
    scratch = np.empty(2 * sums.size + n)
    return (dict(real=x, imag=imag, spectral_elements=x.size, window=window, window_elements=n,
                 frames=frames, n_fft=n, hop=hop, left_crop=5, right_crop=3, output=out,
                 output_elements=out.size, scratch=scratch, scratch_elements=scratch.size),
            [x, imag, window], ref, out, 0.0)


@pytest.mark.parametrize("provider", [
    "audio_upsample_linear_frames_f32_checked",
    "audio_spectrum_cartesian_f32_checked",
    "audio_istft_complex_window_f32_checked",
])
def test_serial_oracle(tmp_path, provider):
    args, operands, ref, out, atol = case(provider)
    bindings = {}
    for name, value in args.items():
        if name == "scratch":
            bindings[name] = ("double *", value.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        elif isinstance(value, np.ndarray):
            bindings[name] = ("const float *" if name in ("input", "window") or
                              (name in ("real", "imag") and "istft" in provider) else "float *", value)
        else:
            bindings[name] = ("float" if name == "magnitude_limit" else "size_t", value)
    params = []
    op, values = _provider_call("probe", provider, bindings, params)
    isa = os.environ.get("CK_XRAY_TEST_ISA", "portable")
    *_, loaded, run = compile_checked_provider_replay(
        tmp_path, dict(function="ck_oracle_probe", params=params), [op], target_isa=isa)
    assert run(*values) == 0
    db = Path(os.environ.get("CK_XRAY_TEST_LEDGER", tmp_path / "planner.sqlite3"))
    pairs = [("real", ref[0], out[0]), ("imag", ref[1], out[1])] if "spectrum" in provider else [
        ("output", ref, out)]
    for name, expected, result in pairs:
        row = compare_serial(tmp_path, loaded, expected, result, operands=operands, atol=atol,
                             output=name, path=db)
        assert row["threads"] == 1 and row["target_isa"] == isa
        assert row in history(db, provider)
    negative = tmp_path / "negative.sqlite3"
    with pytest.raises(ValueError, match="failed oracle"):
        compare_serial(tmp_path, loaded, expected, result + 1, output=name, operands=operands, atol=atol, path=negative)
    assert not next(history(negative))["passed"]
    (tmp_path / "call.json").write_text("{}")
    with pytest.raises(ValueError, match="stale build"):
        compare_serial(tmp_path, loaded, expected, result, output=name, operands=operands, atol=atol, path=negative)
    with sqlite3.connect(negative) as conn:
        conn.execute("UPDATE kernel_oracles_v1 SET payload='{}'")
    with pytest.raises(ValueError, match="corrupt"):
        list(history(negative))


def test_inventory_includes_alternate_schedules_and_unverified_sites():
    rows = {r["provider"]: r for r in inventory()}
    schedules = rows["attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract"]["attention"]
    assert schedules["bf16_pytorch_cpu_flash"]["binding"]["status"] == "validated"
    assert schedules["bf16_pytorch_cpu_flash_exp_u20_single"]["binding"]["status"] == "observed"
    assert any(row["logical_sites"] for row in rows.values())


@pytest.mark.parametrize("provider", [
    "ssm_conv1d_forward", "ssm_conv1d_forward_ref",
    "ssm_conv1d_forward_llama_production_serial", "ssm_conv1d_backward_ref",
])
def test_ordered_ssm(tmp_path, provider):
    import torch

    # Independent grouped convolution and autograd check the indexing.
    # The explicit FP32 oracle also detects reassociation and contraction.
    rng = np.random.default_rng(451)
    s, c, t, k = 3, 5, 13, 7
    x = rng.normal(size=(s, c, t+k-1)).astype("f4")
    w = rng.normal(size=(c, k)).astype("f4")
    g = rng.normal(size=(s, t, c)).astype("f4")
    tx, tw = (torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in (x, w))
    y = torch.nn.functional.conv1d(tx, tw[:, None], groups=c).transpose(1, 2)
    y.backward(torch.from_numpy(g).double())
    dx, dw, out = np.zeros_like(x), np.zeros_like(w), np.zeros_like(g)
    for i in range(s):
        for j in range(t):
            window = x[i, :, j:j+k]
            dx[i, :, j:j+k] += g[i, j, :, None] * w
            dw += g[i, j, :, None] * window
            for tap in range(k):
                out[i, j] += window[:, tap] * w[:, tap]
    assert np.any(out != y.detach().float().numpy())
    assert np.any(dw != tw.grad.float().numpy())
    backward = provider.endswith("backward_ref")
    expected = dict(d_conv_x=dx, d_kernel=dw) if backward else dict(out=out)
    outputs = {key: np.full_like(a, np.nan) for key, a in expected.items()}
    args = dict(conv_x=("const float *", x), kernel=("const float *", w),
                d_out=("const float *", g), kernel_size=("int", k), num_channels=("int", c),
                num_tokens=("int", t), num_seqs=("int", s))
    args.update({key: ("float *", a) for key, a in outputs.items()})
    params = []
    op, values = _provider_call("ordered", provider, args, params)
    *_, loaded, run = compile_checked_provider_replay(
        tmp_path, dict(function="ck_ssm_probe", params=params), [op],
        mode="backward" if backward else "prefill", provider_warnings="report",
        target_isa=os.environ.get("CK_XRAY_TEST_ISA", "portable"))
    assert run(*values) == 0
    torch_ref = dict(out=y.detach(), d_conv_x=tx.grad, d_kernel=tw.grad)
    for key, result in outputs.items():
        np.testing.assert_array_equal(result, expected[key])
        np.testing.assert_allclose(result, torch_ref[key].numpy(), atol=5e-6, rtol=1e-6)
        pytorch = provider == "ssm_conv1d_forward"
        compare_serial(tmp_path, loaded, torch_ref[key].float() if pytorch else expected[key],
                       result, output=key, operands=[x, w, g] if backward else [x, w],
                       atol=5e-6 if pytorch else 0.0,
                       path=Path(os.environ.get("CK_XRAY_TEST_LEDGER", tmp_path / "test.sqlite3")))
