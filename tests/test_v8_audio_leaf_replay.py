"""Audio extent, spectral and memory planner checks through generated C calls."""
import ctypes
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_dense_leaf_replay import _rounded


def _arena(*buffers):
    cursor = 63
    for size in buffers:
        cursor = (cursor + 63) // 64 * 64 + size
    return cursor


def _reference(name, dims, given):
    rng = np.random.default_rng(2098)
    frames, fft, hop = 7, 16, 4
    bins = fft // 2 + 1
    samples = (frames - 1) * hop
    padded = samples + fft
    dims.update(frames=frames, n_fft=fft, hop=hop, samples=samples, left_crop=2, right_crop=3,
                input_channels=3, output_channels=5, input_frames=9, output_frames=5,
                stride=2, kernel_size=3, groups=1, padding=1, channels=3, rows=7,
                kernel_height=3, kernel_width=3, input_height=7, input_width=9,
                padding_height=1, padding_width=1, stride_height=2, stride_width=2,
                output_height=4, output_width=5, hidden_size=64, output_size=33,
                feature_frames=9, feature_channels=7, conv_channels=5,
                input_rate=44100, output_rate=16000)

    if "onednn" in name:
        rows, columns = (5, 9) if "conv1d" in name else (20, 27)
        x, y = rows * columns, rows * 5
        return dict(result=_arena(4*x, 4*y, 2*x, 2*y, 2*5))
    if "encoder_finalize" in name:
        return dict(result=_arena(4*frames*64, 4*64, 2*frames*64, 2*frames*33))
    if "subsampling" in name:
        return dict(result=2 * 4 * 5 * 4 * 5)
    if "resampled" in name:
        return dict(result=1 + 8 * 16000 // 44100)
    if "conv" in name:
        return dict(scratch_elements=25)
    if "layernorm" in name:
        return dict(elements=7 * (3 + 2))
    if "complex_window" in name:
        return dict(spectrum=frames*bins, samples=padded-5, scratch=2*padded+fft)
    if "istft" in name:
        return dict(spectral_elements=frames*bins, output_samples=samples,
                    scratch_elements=2*padded+fft)
    if "plan" in name:
        return dict(frames=frames, spectral_elements=frames*bins*2)
    if "batch_norm" in name:
        dims["epsilon"] = 1e-5
        x = given["input"] = rng.normal(size=(3, frames)).astype("f4")
        for key in ("running_mean", "running_variance", "weight", "bias"):
            given[key] = rng.uniform(.2, 1, 3).astype("f4")
        z = (x.T - given["running_mean"]) / np.sqrt(given["running_variance"] + dims["epsilon"])
        return dict(output=_rounded(z * given["weight"] + given["bias"]).T)
    if "whisper" in name:
        dims.update(n_samples=640, n_frames=4)
        x = given["samples"] = rng.normal(0, .02, 640).astype("f4")
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, 200, mode="reflect"), 400)
        return dict(power=np.abs(np.fft.rfft(windows[:640:160] * np.hanning(401)[:-1]))**2)
    assert "trace" in name
    n = 2 * bins * frames
    dims.update(samples_capacity=samples, samples_count=samples, window_capacity=fft,
                table_capacity=bins*fft, output_capacity=n, output_stride=frames,
                scratch_capacity=n, complex_trace_capacity=n)
    x = given["samples"] = rng.normal(size=samples).astype("f4")
    window = given["window"] = np.hanning(fft + 1)[:-1].astype("f4")
    angle = -2 * np.pi * np.outer(np.arange(bins), np.arange(fft)) / fft
    given.update(cos_table=np.cos(angle).astype("f4"), sin_table=np.sin(angle).astype("f4"))
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, fft//2, mode="reflect"), fft)
    spectrum = np.fft.rfft(windows[::hop].astype("f8") * window).T
    # Reflection makes the first window even. At the negative real axis the
    # sign of tiny table rounding errors selects +pi or -pi. Preserve that
    # distinction while independently checking the complex FFT below.
    phase = np.angle(spectrum)
    for j in range(1, bins - 1):
        if spectrum[j, 0].real < 0 and abs(spectrum[j, 0].imag) < 1e-12:
            imag = 0.0
            for a, b, c in zip(windows[0], window, given["sin_table"][j]):
                imag += float(a) * float(b) * float(c)
            phase[j, 0] = np.copysign(np.pi, imag)
    return dict(output=np.vstack((np.abs(spectrum), phase)),
                complex_trace=np.stack((spectrum.real, spectrum.imag), -1))


@pytest.mark.parametrize("provider", [
    "audio_conv1d_checked_workspace",
    "audio_conv_transpose1d_dense_f32_workspace",
    "audio_istft_complex_window_plan",
    "audio_istft_mag_phase_plan_f32",
    "audio_batch_norm_inference_channel_major_pytorch_bf16_storage",
    "audio_fastconformer_subsampling_workspace_bytes",
    "audio_resampled_frame_count",
    "audio_whisper_stft_power_reference_f32",
    "audio_stft_mag_phase_plan_f32",
    "audio_stft_mag_phase_trace_checked_f32",
    "audio_conv1d_channel_major_pytorch_onednn_3_12_bf16_storage_workspace_bytes",
    "audio_conv2d_nchw_pytorch_onednn_3_12_bf16_storage_workspace_bytes",
    "audio_encoder_finalize_pytorch_bf16_storage_workspace_bytes",
    "layernorm_rows_checked_workspace",
])
def test_audio_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    abi = spec["call_abi"]
    dims, given, bindings, storage = {}, {}, {}, {}
    expected = _reference(name, dims, given)
    for param in abi["params"]:
        key = param["name"]
        if "cast" not in param:
            typ = "size_t" if "size_t " + key in spec["impl"]["c_declaration"] else (
                "float" if key == "epsilon" else "int")
            bindings[key] = (typ, dims[key])
            continue
        typ = param["cast"]
        if typ == "size_t *":
            storage[key] = ctypes.c_size_t()
            value = ctypes.byref(storage[key])
        elif key == "scratch" and "trace" in name:
            value = np.empty(dims["scratch_capacity"], dtype="f4")
        elif key in given:
            value = given[key]
        else:
            storage[key] = np.full(expected[key].shape, np.nan, dtype="f8" if "double" in typ else "f4")
            value = storage[key]
            if typ == "double *":
                value = value.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        bindings[key] = (typ, value)
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    if "scalar_result" in abi:
        scalar = abi["scalar_result"]
        call["returns_status"] = False
        params.append({"name": "result", "c_type": scalar + " *"})
        storage["result"] = ctypes.c_int() if scalar == "int" else ctypes.c_size_t()
        args.append(ctypes.byref(storage["result"]))
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_audio_leaf", "params": params}, [call], provider_warnings="report")
    if "trace" in name:
        invalid = list(args)
        invalid[-1] -= 1
        assert run(*invalid) != 0
        assert np.isnan(storage["output"]).all()
    assert run(*args) == 0
    for key, ref in expected.items():
        if isinstance(ref, int):
            assert storage[key].value == ref
        else:
            np.testing.assert_allclose(storage[key], ref, rtol=2e-4 if key == "power" else 1e-5,
                                       atol=2e-5 if key == "power" else 1e-6)
