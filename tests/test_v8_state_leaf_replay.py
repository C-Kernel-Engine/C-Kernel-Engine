"""State-space scan, depthwise convolution and delta rule references."""
import json
from pathlib import Path

import numpy as np
import pytest


def _reference(name, rng, dims, given):
    def data(key, *shape):
        given[key] = (rng.integers(-7, 8, shape) / 16).astype("f4")
        return given[key].astype("f8")

    n, t, c, size = 2, 5, 7, 4
    if name.startswith("ssm_"):
        dims.update(num_seqs=n, num_tokens=t, num_channels=c, kernel_size=size)
        x = data("conv_x", n, c, t + size - 1)
        kernel = data("kernel", c, size)
        panels = np.lib.stride_tricks.sliding_window_view(x, size, axis=-1)
        if "backward" not in name:
            return dict(out=np.einsum("bctk,ck->btc", panels, kernel))
        grad = data("d_out", n, t, c)
        dx = np.zeros_like(x)
        for j in range(size):
            dx[:, :, j:j+t] += grad.swapaxes(1, 2) * kernel[None, :, j, None]
        return dict(d_conv_x=dx, d_kernel=np.einsum("bctk,btc->ck", panels, grad))

    if "conv1d" in name:
        dims.update(rows=t, conv_dim=c, kernel_size=size, channel_begin=1, channel_end=c-1)
        state = data("state_in", c, size)
        x = data("x", t, c)
        weight = data("weight", c, size)
        bias = data("bias", c)
        history = np.concatenate([state, x.T], axis=1)
        windows = np.lib.stride_tricks.sliding_window_view(history, size, axis=1)[:, 1:]
        z = np.einsum("ctk,ck->tc", windows, weight) + bias
        out, final = z / (1 + np.exp(-z)), history[:, -size:]
        if "range" in name:
            out[:, [0, -1]] = np.nan
            final[[0, -1]] = np.nan
        return dict(conv_out=out, state_out=final)

    if "scan" in name:
        if name.endswith("_parallel_dispatch"):
            n = 1  # This entry fixes batch to one in its call ABI.
        h, width, s = 4, 3, 5
        dims.update(batch=n, seq_len=t, num_heads=h, head_dim=width, state_dim=s,
                    num_groups=2, head_begin=1, head_end=h-1)
        state = data("state_init", n, h, width, s)
        x = data("x", n, t, h, width)
        dt = data("dt", n, t, h)
        a, d = data("a", h), data("d", h)
        b, c = [np.repeat(data(k, n, t, 2, s), 2, axis=2) for k in ("b", "c")]
        y = np.empty_like(x)
        for j in range(t):
            state *= np.exp(dt[:, j] * a)[..., None, None]
            state += np.einsum("bh,bhd,bhs->bhds", dt[:, j], x[:, j], b[:, j])
            y[:, j] = np.einsum("bhds,bhs->bhd", state, c[:, j]) + d[:, None] * x[:, j]
        if "range" in name:
            state[:, [0, -1]] = np.nan
            y[:, :, [0, -1]] = np.nan
        return dict(state_out=state, y=y)

    h, d = 3, 17
    dims.update(num_heads=h, state_dim=d, norm_eps=1e-6)
    q, k, v = [data(key, h, d) for key in ("q", "k", "v")]
    gate = np.exp(data("g", h))[:, None, None]
    beta = 1 / (1 + np.exp(-data("beta", h)))[:, None]
    prior = gate * data("state_in", h, d, d)
    delta = beta * (v - np.einsum("hi,hij->hj", k, prior))
    state = prior + k[..., None] * delta[:, None]
    out = np.einsum("hi,hij->hj", q, state) / np.sqrt(d)
    if "backward" not in name:
        return dict(state_out=state, out=out)
    given["state_out"] = state.astype("f4")
    do = data("d_out", h, d) / np.sqrt(d)
    ds = data("d_state_out", h, d, d) + q[..., None] * do[:, None]
    dd = np.einsum("hi,hij->hj", k, ds)
    dv = beta * dd
    dp = ds - k[..., None] * dv[:, None]
    return dict(d_q=np.einsum("hij,hj->hi", state, do),
                d_k=np.einsum("hij,hj->hi", ds, delta) - np.einsum("hij,hj->hi", prior, dv),
                d_v=dv, d_state_in=dp * gate, d_g=(prior * dp).sum((1, 2)),
                d_beta=(dd * delta * (1 - beta)).sum(1))


@pytest.mark.parametrize("provider", [
    "gated_deltanet_autoregressive_forward",
    "mamba2_conv1d_decode_f32",
    "mamba2_selective_scan_f32",
    "gated_deltanet_autoregressive_backward_ref",
    "gated_deltanet_autoregressive_forward_avx",
    "gated_deltanet_autoregressive_forward_avx2",
    "gated_deltanet_autoregressive_forward_ref",
    "mamba2_conv1d_decode_f32_native",
    "mamba2_conv1d_f32_channel_range",
    "mamba2_selective_scan_f32_native",
    "mamba2_selective_scan_f32_head_range",
    "ssm_conv1d_backward_ref",
    "ssm_conv1d_forward_llama_production_serial",
    "ssm_conv1d_forward_ref",
])
def test_state_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    given, dims = {}, {}
    expected = _reference(name, np.random.default_rng(1931), dims, given)
    bindings, storage = {}, {}
    for param in spec["call_abi"]["params"]:
        key = param["name"]
        if "cast" not in param:
            bindings[key] = ("float" if key == "norm_eps" else "int", dims[key])
            continue
        typ = param["cast"]
        if key in given:
            array = given[key]
        else:
            array = np.full(expected[key].shape, np.nan, dtype="f4")
        storage[key] = array
        bindings[key] = (typ, array)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_state_leaf", "params": params}, [call],
        mode=spec.get("selection", {}).get("phases", ["prefill"])[0], provider_warnings="report",
        target_isa="avx2_fma" if "_avx" in name else "portable")
    assert run(*args) == 0
    for key, reference in expected.items():
        np.testing.assert_allclose(storage[key], reference, atol=1e-6, rtol=1e-5, equal_nan=True)
