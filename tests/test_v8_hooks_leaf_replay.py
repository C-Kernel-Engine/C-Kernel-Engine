"""Typed diagnostic callbacks for staged audio convolution and recurrent blocks."""
import ctypes as ct

import numpy as np
import pytest

from version.v8.scripts.diagnostic_records_v8 import callback_type


class Job(ct.Structure):
    _fields_ = [(name, ct.POINTER(ct.c_float)) for name in ("input", "weight", "bias", "staged")]
    _fields_ += [(name, ct.c_size_t) for name in (
        "input_stride input_channels output_channels input_frames kernel_size stride padding "
        "dilation output_frames channel_begin channel_end").split()]


def _audio(provider):
    x, w, b = [np.random.default_rng(seed).normal(size=shape).astype("f4")
               for seed, shape in enumerate([(2, 19), (3, 2, 3), (3,)])]
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0, 0), (1, 1))), 3, axis=1)
    expected = np.einsum("ctk,ock->ot", frames.astype("f8"), w) + b[:, None]
    output = np.full((3, 19), np.nan, "f4")
    scratch = np.full_like(output, np.nan)
    fp = ct.POINTER(ct.c_float)
    job = Job(*(a.ctypes.data_as(fp) for a in (x, w, b, output)), 19, 2, 3, 19, 3, 1, 1, 1, 19, 0, 3)
    if provider.startswith("audio_"):
        return dict(job=("const ck_audio_conv1d_job *", ct.byref(job)),
                    unused=("void *", "NULL")), [(output, expected)]

    @callback_type("ck_audio_conv1d_compute_fn")
    def compute(ptr, context):
        # Reconstruct the staged result using only the job supplied by C.
        j = ct.cast(ptr, ct.POINTER(Job)).contents
        if (j.input_channels, j.output_channels, j.input_frames, j.output_frames,
                j.input_stride, j.kernel_size, j.channel_begin, j.channel_end,
                j.stride, j.dilation, j.padding) != (2, 3, 19, 19, 19, 3, 0, 3, 1, 1, 1):
            return
        buf = np.ctypeslib.as_array(j.staged, (3, 19))
        for oc in range(3):
            buf[oc] = j.bias[oc]
            for ic in range(2):
                taps = np.ctypeslib.as_array(j.weight, (3, 2, 3))[oc, ic]
                row = np.ctypeslib.as_array(j.input, (2, 19))[ic]
                buf[oc] += np.correlate(row, taps, mode="same")

    dims = dict(input_elements=x.size, input_stride=19, weight_elements=w.size, bias_elements=3,
                output_elements=output.size, output_stride=19, scratch_elements=scratch.size,
                input_channels=2, output_channels=3, input_frames=19, kernel_size=3, stride=1,
                padding=1, dilation=1, output_frames=19)
    bindings = {k: ("size_t", v) for k, v in dims.items()}
    bindings.update(input=("const float *", x), weight=("const float *", w), bias=("const float *", b),
                    output=("float *", output), scratch=("float *", scratch), scan=("int", 0),
                    compute=("ck_audio_conv1d_compute_fn", compute), compute_context=("void *", "NULL"))
    return bindings, [(scratch, expected), (output, expected)]


def _block():
    from tests.test_v8_provider_leaf_parity import _time_mix_reference

    rng = np.random.default_rng(364)
    d = 16
    arrays = {k: rng.normal(0, .25, d).astype("f4")
              for k in ("h", "att_shift_in", "ln_g", "ln_b")}
    x = arrays["h"].astype("f8")
    y = (x - x.mean()) / np.sqrt(x.var() + 1e-5) * arrays["ln_g"] + arrays["ln_b"]
    mixes = {}
    for key in "rwkvag":
        mu = arrays["mu_"+key] = rng.normal(0, .25, d).astype("f4")
        mixes[key] = y + mu * (arrays["att_shift_in"] - y)
    for key in "rkvo":
        arrays["W"+key] = rng.normal(0, .25, (d, d)).astype("f4")
    init = dict(r=arrays["Wr"] @ mixes["r"], k_raw=arrays["Wk"] @ mixes["k"],
                v_in=arrays["Wv"] @ mixes["v"], **{"x"+k: mixes[k] for k in "wagv"})
    tail, ranks, state, proj, first = _time_mix_reference(init)
    for key, value in tail.items():
        if key not in init:
            arrays[{"ln_w": "gn_w", "ln_b": "gn_b"}.get(key, key)] = value

    @callback_type("ck_rwkv7_gemv_fn")
    def gemv(w, src, dst, context):
        view = np.ctypeslib.as_array
        view(dst, (d,))[:] = view(w, (d, d)) @ view(src, (d,))
        return 0

    @callback_type("ck_rwkv7_layer_norm_fn")
    def normalize(src, gamma, bias, dst, size, context):
        def view(ptr):
            return np.ctypeslib.as_array(ptr, (size,))
        z = view(src)
        view(dst)[:] = (z - z.mean()) / np.sqrt(z.var()+1e-5) * view(gamma) + view(bias)
        return 0

    bindings = {k: ("const float *", v) for k, v in arrays.items()}
    bindings.update({f"rank_{k}": ("int", v) for k, v in ranks.items()})
    bindings.update(dim=("int", d), num_heads=("int", 2), head_dim=("int", 8),
                    is_layer_zero=("int", 0), norm_eps=("float", 1e-5), ctx=("void *", "NULL"),
                    gemv=("ck_rwkv7_gemv_fn", gemv), layer_norm=("ck_rwkv7_layer_norm_fn", normalize),
                    scratch=("float *", np.empty(19*d, "f4")), scratch_elems=("size_t", 19*d))
    expected = dict(h_out=x + arrays["Wo"] @ proj, state_out=state, att_shift_out=y, v_first_out=first)
    for key, ref in expected.items():
        bindings[key] = "float *", np.full_like(ref, np.nan, dtype="f4")
    return bindings, [(bindings[k][1], v) for k, v in expected.items()]


@pytest.mark.parametrize("provider", [
    "audio_conv1d_compute_avx2",
    "ck_audio_conv1d_checked_execute",
    "ck_rwkv7_time_mix_block",
])
def test_hooks_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    block = "rwkv" in provider
    bindings, checks = _block() if block else _audio(provider)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_callback_leaf", "params": params}, [call],
        mode="decode" if block else "prefill", provider_warnings="report",
        target_isa="avx2_fma" if "avx2" in provider else "portable")
    if block:
        assert run(*args[:-1], 19*16-1) == -1
    elif "checked" in provider:
        short = list(args)
        short[11] -= 1
        assert run(*short) == -2
        assert np.isnan(checks[-1][0]).all()
    assert run(*args) == 0
    for actual, expected in checks:
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-5)
