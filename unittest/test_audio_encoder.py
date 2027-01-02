#!/usr/bin/env python3
"""Oracle coverage for reusable audio-transformer primitive kernels."""

from __future__ import annotations

import ctypes
import math
import os
import struct

import numpy as np

# This file validates scalar C providers. Pin the PyTorch oracle before import
# so a runner's AVX2/AVX-512 SLEEF dispatch cannot silently change reference
# arithmetic while the C provider remains scalar.
os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")

import torch
import torch.nn.functional as F

from lib_loader import load_lib


lib = load_lib("libckernel_audio.so", "libckernel_engine.so")
attention_lib = load_lib("libckernel_attention.so", "libckernel_engine.so")
gelu_lib = load_lib("libckernel_gelu.so", "libckernel_engine.so")
_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_I16_P = ctypes.POINTER(ctypes.c_int16)
_U8_P = ctypes.POINTER(ctypes.c_uint8)


class CKAudioWavInfo(ctypes.Structure):
    _fields_ = [
        ("format_tag", ctypes.c_int),
        ("channels", ctypes.c_int),
        ("sample_rate", ctypes.c_int),
        ("bits_per_sample", ctypes.c_int),
        ("frames", ctypes.c_int),
        ("data_offset", ctypes.c_size_t),
        ("data_bytes", ctypes.c_size_t),
    ]


def _fptr(array: np.ndarray) -> _FLOAT_P:
    return array.ctypes.data_as(_FLOAT_P)


def _i16ptr(array: np.ndarray) -> _I16_P:
    return array.ctypes.data_as(_I16_P)


lib.audio_pcm_s16_to_mono_f32.argtypes = [
    _I16_P, ctypes.c_int, ctypes.c_int, _FLOAT_P,
]
lib.audio_pcm_s16_to_mono_f32.restype = ctypes.c_int
lib.audio_resampled_frame_count.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.audio_resampled_frame_count.restype = ctypes.c_int
lib.audio_resample_linear_f32.argtypes = [
    _FLOAT_P, ctypes.c_int, ctypes.c_int, _FLOAT_P, ctypes.c_int, ctypes.c_int,
]
lib.audio_resample_linear_f32.restype = ctypes.c_int
lib.audio_stft_precompute_tables_f32.argtypes = [
    ctypes.c_int, _FLOAT_P, _FLOAT_P, _FLOAT_P,
]
lib.audio_stft_precompute_tables_f32.restype = ctypes.c_int
lib.audio_stft_power_precomputed_f32.argtypes = [
    _FLOAT_P, ctypes.c_int, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, _FLOAT_P, ctypes.c_int,
]
lib.audio_stft_power_precomputed_f32.restype = ctypes.c_int
lib.audio_stft_power_centered_window_f32.argtypes = [
    _FLOAT_P, ctypes.c_int, _FLOAT_P, ctypes.c_int, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, _FLOAT_P, ctypes.c_int,
]
lib.audio_stft_power_centered_window_f32.restype = ctypes.c_int
lib.audio_log_mel_time_major_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_float,
]
lib.audio_log_mel_time_major_f32.restype = ctypes.c_int
lib.audio_whisper_stft_power_reference_f32.argtypes = [
    _FLOAT_P, ctypes.c_int, _FLOAT_P, ctypes.c_int,
]
lib.audio_whisper_stft_power_reference_f32.restype = ctypes.c_int
lib.audio_conv1d_channel_major_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
lib.audio_conv1d_channel_major_f32.restype = ctypes.c_int
lib.audio_conv1d_channel_major_grouped_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
lib.audio_conv1d_channel_major_grouped_f32.restype = ctypes.c_int
lib.audio_conv2d_whc_grouped_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
lib.audio_conv2d_whc_grouped_f32.restype = ctypes.c_int
lib.audio_fastconformer_subsampling_workspace_bytes.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
lib.audio_fastconformer_subsampling_workspace_bytes.restype = ctypes.c_size_t
lib.audio_fastconformer_subsampling_f32.argtypes = [
    *([_FLOAT_P] * 14),
    ctypes.c_void_p,
    ctypes.c_size_t,
    *([ctypes.c_int] * 8),
    ctypes.POINTER(ctypes.c_int),
]
lib.audio_fastconformer_subsampling_f32.restype = ctypes.c_int
lib.audio_fastconformer_block_workspace_bytes.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
lib.audio_fastconformer_block_workspace_bytes.restype = ctypes.c_size_t
lib.audio_fastconformer_block_f32.argtypes = [
    *([_FLOAT_P] * 42),
    ctypes.c_void_p,
    ctypes.c_size_t,
    *([ctypes.c_int] * 6),
    ctypes.c_float,
    ctypes.c_float,
]
lib.audio_fastconformer_block_f32.restype = ctypes.c_int
lib.audio_glu_split_channel_major_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int,
]
lib.audio_glu_split_channel_major_f32.restype = ctypes.c_int
lib.audio_relative_shift_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int,
]
lib.audio_relative_shift_f32.restype = ctypes.c_int
lib.audio_transpose_channel_to_token_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int,
]
lib.audio_transpose_channel_to_token_f32.restype = ctypes.c_int
attention_lib.attention_forward_query_key_head_major_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
]
attention_lib.attention_forward_query_key_head_major_f32.restype = ctypes.c_int
attention_lib.attention_forward_query_key_head_major_f32_decode_heads.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
]
attention_lib.attention_forward_query_key_head_major_f32_decode_heads.restype = ctypes.c_int
attention_lib.attention_forward_query_key_head_major_f32_packed_k.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
]
attention_lib.attention_forward_query_key_head_major_f32_packed_k.restype = ctypes.c_int
attention_lib.ck_set_num_threads.argtypes = [ctypes.c_int]
attention_lib.ck_set_num_threads.restype = None
attention_lib.ck_get_num_threads.argtypes = []
attention_lib.ck_get_num_threads.restype = ctypes.c_int
attention_lib.ck_threadpool_global_destroy.argtypes = []
attention_lib.ck_threadpool_global_destroy.restype = None
attention_lib.attention_forward_query_key_head_major_tiled_f16kv_fp32.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
]
attention_lib.attention_forward_query_key_head_major_tiled_f16kv_fp32.restype = ctypes.c_int
lib.audio_wav_parse_memory.argtypes = [
    _U8_P, ctypes.c_size_t, ctypes.POINTER(CKAudioWavInfo),
]
lib.audio_wav_parse_memory.restype = ctypes.c_int
lib.audio_wav_decode_pcm16_mono_f32.argtypes = [
    _U8_P, ctypes.c_size_t, ctypes.POINTER(CKAudioWavInfo), _FLOAT_P, ctypes.c_int,
]
lib.audio_wav_decode_pcm16_mono_f32.restype = ctypes.c_int
lib.audio_wav_decode_memory_pcm16_mono_f32.argtypes = [
    _U8_P, ctypes.c_size_t, _FLOAT_P, ctypes.c_int,
    ctypes.POINTER(CKAudioWavInfo),
]
lib.audio_wav_decode_memory_pcm16_mono_f32.restype = ctypes.c_int
lib.audio_wav_decode_memory_pcm16_mono_window_f32.argtypes = [
    _U8_P, ctypes.c_size_t, ctypes.c_int, _FLOAT_P, ctypes.c_int,
    ctypes.POINTER(CKAudioWavInfo),
]
lib.audio_wav_decode_memory_pcm16_mono_window_f32.restype = ctypes.c_int
lib.audio_resample_windowed_sinc_f32.argtypes = [
    _FLOAT_P, ctypes.c_int, ctypes.c_int, _FLOAT_P, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
]
lib.audio_resample_windowed_sinc_f32.restype = ctypes.c_int
lib.audio_pad_or_truncate_f32.argtypes = [
    _FLOAT_P, ctypes.c_int, _FLOAT_P, ctypes.c_int,
]
lib.audio_pad_or_truncate_f32.restype = ctypes.c_int
lib.audio_preemphasis_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_float,
]
lib.audio_preemphasis_f32.restype = ctypes.c_int
lib.audio_hann_window_f32.argtypes = [_FLOAT_P, ctypes.c_int, ctypes.c_int]
lib.audio_hann_window_f32.restype = ctypes.c_int
lib.audio_feature_normalize_per_feature_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int, ctypes.c_float,
]
lib.audio_feature_normalize_per_feature_f32.restype = ctypes.c_int
lib.audio_relative_sinusoidal_position_f32.argtypes = [
    _FLOAT_P, ctypes.c_int, ctypes.c_int,
]
lib.audio_relative_sinusoidal_position_f32.restype = ctypes.c_int
lib.audio_batch_norm_inference_channel_major_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, ctypes.c_float,
]
lib.audio_batch_norm_inference_channel_major_f32.restype = ctypes.c_int
lib.audio_lstm_step_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, ctypes.c_size_t,
    ctypes.c_int, ctypes.c_int,
]
lib.audio_lstm_step_f32.restype = ctypes.c_int
lib.audio_conformer_relative_attention_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    _FLOAT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
    _FLOAT_P, ctypes.c_size_t,
]
lib.audio_conformer_relative_attention_f32.restype = ctypes.c_int
lib.audio_scaled_residual_add_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, ctypes.c_float, _FLOAT_P, ctypes.c_size_t,
]
lib.audio_scaled_residual_add_f32.restype = ctypes.c_int
lib.audio_argmax_first_f32.argtypes = [
    _FLOAT_P, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
lib.audio_argmax_first_f32.restype = ctypes.c_int
lib.ck_set_num_threads.argtypes = [ctypes.c_int]
lib.ck_set_num_threads.restype = None
lib.ck_get_num_threads.argtypes = []
lib.ck_get_num_threads.restype = ctypes.c_int
lib.ck_threadpool_global_destroy.argtypes = []
lib.ck_threadpool_global_destroy.restype = None


def test_scaled_residual_add_preserves_separate_fp32_operations() -> None:
    rng = np.random.default_rng(20260912)
    residual = rng.normal(size=2051).astype(np.float32)
    branch = rng.normal(size=2051).astype(np.float32)
    expected = (residual + np.float32(0.5) * branch).astype(np.float32)
    actual = np.empty_like(expected)

    status = lib.audio_scaled_residual_add_f32(
        _fptr(residual), _fptr(branch), ctypes.c_float(0.5),
        _fptr(actual), actual.size,
    )

    assert status == 0
    assert np.array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_argmax_first_matches_numpy_across_vector_lane_ties() -> None:
    values = np.full(8198, -10.0, dtype=np.float32)
    values[15] = 7.0
    values[16] = 7.0
    values[4097] = 7.0

    actual = ctypes.c_int(-1)
    status = lib.audio_argmax_first_f32(
        _fptr(values), values.size, ctypes.byref(actual),
    )

    assert status == 0
    assert actual.value == int(np.argmax(values)) == 15


def test_argmax_first_rejects_nonfinite_input() -> None:
    values = np.array([1.0, np.nan, 2.0], dtype=np.float32)
    actual = ctypes.c_int(-1)

    status = lib.audio_argmax_first_f32(
        _fptr(values), values.size, ctypes.byref(actual),
    )

    assert status == -3
    assert actual.value == -1
lib.audio_stft_power_fft400_f32.argtypes = [
    _FLOAT_P, ctypes.c_int, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, _FLOAT_P, ctypes.c_int, _FLOAT_P,
]
lib.audio_stft_power_fft400_f32.restype = ctypes.c_int
lib.audio_whisper_mel_filters_slaney_f32.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, _FLOAT_P,
]
lib.audio_whisper_mel_filters_slaney_f32.restype = ctypes.c_int
lib.audio_whisper_log_mel_from_power_reference_f32.argtypes = [
    _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int, _FLOAT_P,
]
lib.audio_whisper_log_mel_from_power_reference_f32.restype = ctypes.c_int
lib.audio_whisper_log_mel_window_wav_pcm16_f32.argtypes = [
    _U8_P, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
    _FLOAT_P, _FLOAT_P, _FLOAT_P, _FLOAT_P,
    ctypes.c_int, ctypes.c_int, _FLOAT_P,
]
lib.audio_whisper_log_mel_window_wav_pcm16_f32.restype = ctypes.c_int
gelu_lib.gelu_erf_fp64_f32_inplace.argtypes = [_FLOAT_P, ctypes.c_size_t]
gelu_lib.gelu_erf_fp64_f32_inplace.restype = None
gelu_lib.gelu_erf_fp64_f32_parallel_dispatch.argtypes = [_FLOAT_P, ctypes.c_size_t]
gelu_lib.gelu_erf_fp64_f32_parallel_dispatch.restype = None


def check_wav_pcm16() -> None:
    pcm = np.array(
        [[-32768, -32768], [32767, 32767], [-1000, 1000], [1234, 5678]],
        dtype="<i2",
    )
    fmt = struct.pack("<HHIIHH", 1, 2, 48000, 48000 * 4, 4, 16)
    junk = b"abc"
    chunks = (
        b"JUNK" + struct.pack("<I", len(junk)) + junk + b"\0"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"data" + struct.pack("<I", pcm.nbytes) + pcm.tobytes()
    )
    wav = np.frombuffer(
        b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks,
        dtype=np.uint8,
    )
    info = CKAudioWavInfo()
    assert lib.audio_wav_parse_memory(
        wav.ctypes.data_as(_U8_P), wav.size, ctypes.byref(info)
    ) == 0
    assert (info.channels, info.sample_rate, info.bits_per_sample, info.frames) == (
        2, 48000, 16, 4,
    )
    actual = np.empty(info.frames, dtype=np.float32)
    assert lib.audio_wav_decode_pcm16_mono_f32(
        wav.ctypes.data_as(_U8_P), wav.size, ctypes.byref(info),
        _fptr(actual), actual.size,
    ) == info.frames
    expected = np.array(
        [-1.0, 32767.0 / 32768.0, 0.0, 3456.0 / 32768.0], dtype=np.float32,
    )
    assert np.array_equal(actual, expected)
    fused_actual = np.empty(info.frames, dtype=np.float32)
    fused_info = CKAudioWavInfo()
    assert lib.audio_wav_decode_memory_pcm16_mono_f32(
        wav.ctypes.data_as(_U8_P), wav.size, _fptr(fused_actual),
        fused_actual.size, ctypes.byref(fused_info),
    ) == info.frames
    assert np.array_equal(fused_actual, expected)
    assert (
        fused_info.channels,
        fused_info.sample_rate,
        fused_info.frames,
    ) == (2, 48000, 4)
    window = np.empty(2, dtype=np.float32)
    window_info = CKAudioWavInfo()
    assert lib.audio_wav_decode_memory_pcm16_mono_window_f32(
        wav.ctypes.data_as(_U8_P), wav.size, 2, _fptr(window),
        window.size, ctypes.byref(window_info),
    ) == 2
    assert np.array_equal(window, expected[2:])
    assert window_info.frames == 4
    assert lib.audio_wav_decode_memory_pcm16_mono_window_f32(
        wav.ctypes.data_as(_U8_P), wav.size, 0, None,
        window.size, ctypes.byref(window_info),
    ) == -1
    assert lib.audio_wav_decode_memory_pcm16_mono_window_f32(
        wav.ctypes.data_as(_U8_P), wav.size, 4, _fptr(window),
        window.size, ctypes.byref(window_info),
    ) == -7
    truncated = wav[:-1].copy()
    assert lib.audio_wav_parse_memory(
        truncated.ctypes.data_as(_U8_P), truncated.size, ctypes.byref(info)
    ) == -3
    print("audio_wav_pcm16_chunked_decode max_diff=0 tol=0 [PASS]")


def check_pcm() -> None:
    stereo = np.array(
        [[-32768, -32768], [32767, 32767], [-1000, 1000], [1234, 5678]],
        dtype=np.int16,
    )
    actual = np.empty(stereo.shape[0], dtype=np.float32)
    assert lib.audio_pcm_s16_to_mono_f32(
        _i16ptr(stereo), stereo.shape[0], stereo.shape[1], _fptr(actual)
    ) == 0
    expected = np.array([-1.0, 32767.0 / 32768.0, 0.0, 3456.0 / 32768.0], dtype=np.float32)
    assert np.array_equal(actual, expected)
    print("audio_pcm_s16_stereo_to_mono max_diff=0 tol=0 [PASS]")


def check_pad_or_truncate() -> None:
    source = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    padded = np.full(5, 99.0, dtype=np.float32)
    assert lib.audio_pad_or_truncate_f32(
        _fptr(source), source.size, _fptr(padded), padded.size
    ) == source.size
    assert np.array_equal(padded, np.array([1.0, -2.0, 3.0, 0.0, 0.0], dtype=np.float32))
    truncated = np.empty(2, dtype=np.float32)
    assert lib.audio_pad_or_truncate_f32(
        _fptr(source), source.size, _fptr(truncated), truncated.size
    ) == truncated.size
    assert np.array_equal(truncated, source[:2])
    print("audio_pad_or_truncate max_diff=0 tol=0 [PASS]")


def check_preemphasis() -> None:
    source = np.array([0.25, -0.5, 1.0, 0.125, -0.75], dtype=np.float32)
    coefficient = np.float32(0.97)
    expected = source.copy()
    expected[1:] = source[1:] - coefficient * source[:-1]

    actual = np.empty_like(source)
    assert lib.audio_preemphasis_f32(
        _fptr(source), _fptr(actual), source.size, float(coefficient),
    ) == 0
    assert np.array_equal(actual, expected)

    inplace = source.copy()
    assert lib.audio_preemphasis_f32(
        _fptr(inplace), _fptr(inplace), inplace.size, float(coefficient),
    ) == 0
    assert np.array_equal(inplace, expected)
    print("audio_preemphasis max_diff=0 tol=0 [PASS]")


def check_hann_window() -> None:
    for frames, periodic in ((10, 0), (11, 1)):
        denominator = frames if periodic else frames - 1
        expected = np.asarray(
            [
                0.5 - 0.5 * math.cos(2.0 * math.pi * frame / denominator)
                for frame in range(frames)
            ],
            dtype=np.float32,
        )
        actual = np.empty(frames, dtype=np.float32)
        assert lib.audio_hann_window_f32(
            _fptr(actual), frames, periodic,
        ) == 0
        assert np.array_equal(actual, expected)

    guard = np.array([17.0, 19.0, 23.0], dtype=np.float32)
    before = guard.copy()
    assert lib.audio_hann_window_f32(_fptr(guard), 1, 0) != 0
    assert np.array_equal(guard, before)
    assert lib.audio_hann_window_f32(_fptr(guard), 3, 2) != 0
    assert np.array_equal(guard, before)
    print("audio_hann_window max_diff=0 tol=0 [PASS]")


def check_per_feature_normalization() -> None:
    source = np.array(
        [[1.0, 5.0, -2.0], [2.0, 5.0, 0.0], [4.0, 5.0, 6.0], [9.0, 5.0, 8.0]],
        dtype=np.float32,
    )
    epsilon = np.float32(1.0e-5)
    mean = source.astype(np.float64).mean(axis=0)
    centered = source.astype(np.float64) - mean
    variance = np.sum(centered * centered, axis=0) / (source.shape[0] - 1)
    std = np.sqrt(variance.astype(np.float32), dtype=np.float32) + epsilon
    expected = (centered.astype(np.float32) * (np.float32(1.0) / std)).astype(np.float32)

    actual = np.empty_like(source)
    assert lib.audio_feature_normalize_per_feature_f32(
        _fptr(source), _fptr(actual), source.shape[1], source.shape[0], float(epsilon),
    ) == 0
    assert np.array_equal(actual, expected)

    single = np.array([[3.0, -4.0]], dtype=np.float32)
    assert lib.audio_feature_normalize_per_feature_f32(
        _fptr(single), _fptr(single), 2, 1, float(epsilon),
    ) == 0
    assert np.array_equal(single, np.zeros_like(single))
    print("audio_per_feature_normalization max_diff=0 tol=0 [PASS]")


def check_relative_sinusoidal_position() -> None:
    frames, channels = 7, 16
    actual = np.empty((2 * frames - 1, channels), dtype=np.float32)
    assert lib.audio_relative_sinusoidal_position_f32(
        _fptr(actual), frames, channels,
    ) == 0
    position_ids = torch.arange(frames - 1, -frames, -1, dtype=torch.float32)
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, channels, 2, dtype=torch.float32) / channels)
    )
    frequencies = torch.outer(position_ids, inv_freq)
    expected = torch.stack((frequencies.sin(), frequencies.cos()), dim=-1).reshape(
        2 * frames - 1, channels,
    ).numpy()
    maximum = float(np.max(np.abs(actual - expected)))
    assert maximum <= 6.0e-8, maximum
    assert lib.audio_relative_sinusoidal_position_f32(
        _fptr(actual), frames, channels - 1,
    ) == -2
    assert lib.audio_relative_sinusoidal_position_f32(
        _fptr(actual), 2**30 + 1, channels,
    ) == -2
    print(f"audio_relative_sinusoidal_position max_diff={maximum:.8e} tol=6e-08 [PASS]")


def check_batch_norm_inference() -> None:
    rng = np.random.default_rng(20260912)
    channels, frames = 5, 11
    source = rng.normal(0.0, 0.7, (channels, frames)).astype(np.float32)
    mean = rng.normal(0.0, 0.2, channels).astype(np.float32)
    variance = rng.uniform(0.2, 1.4, channels).astype(np.float32)
    weight = rng.normal(1.0, 0.15, channels).astype(np.float32)
    bias = rng.normal(0.0, 0.1, channels).astype(np.float32)
    epsilon = 1.0e-5
    expected = F.batch_norm(
        torch.from_numpy(source)[None], torch.from_numpy(mean),
        torch.from_numpy(variance), torch.from_numpy(weight),
        torch.from_numpy(bias), training=False, momentum=0.1, eps=epsilon,
    )[0].numpy()
    actual = np.empty_like(source)
    assert lib.audio_batch_norm_inference_channel_major_f32(
        _fptr(source), _fptr(mean), _fptr(variance), _fptr(weight), _fptr(bias),
        _fptr(actual), channels, frames, epsilon,
    ) == 0
    maximum = float(np.max(np.abs(actual - expected)))
    assert maximum <= 2.5e-7, maximum
    invalid_variance = variance.copy()
    invalid_variance[-1] = -1.0
    untouched = np.full_like(source, np.float32(123.0))
    assert lib.audio_batch_norm_inference_channel_major_f32(
        _fptr(source), _fptr(mean), _fptr(invalid_variance), _fptr(weight),
        _fptr(bias), _fptr(untouched), channels, frames, epsilon,
    ) == -3
    assert np.all(untouched == np.float32(123.0))
    print(f"audio_batch_norm_inference max_diff={maximum:.8e} tol=2.5e-07 [PASS]")


def check_lstm_step() -> None:
    rng = np.random.default_rng(20260913)
    input_size, hidden_size = 6, 5
    source = rng.normal(0.0, 0.2, input_size).astype(np.float32)
    hidden = rng.normal(0.0, 0.2, hidden_size).astype(np.float32)
    cell = rng.normal(0.0, 0.2, hidden_size).astype(np.float32)
    weight_ih = rng.normal(0.0, 0.15, (4 * hidden_size, input_size)).astype(np.float32)
    weight_hh = rng.normal(0.0, 0.15, (4 * hidden_size, hidden_size)).astype(np.float32)
    bias_ih = rng.normal(0.0, 0.05, 4 * hidden_size).astype(np.float32)
    bias_hh = rng.normal(0.0, 0.05, 4 * hidden_size).astype(np.float32)

    module = torch.nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
    with torch.no_grad():
        module.weight_ih_l0.copy_(torch.from_numpy(weight_ih))
        module.weight_hh_l0.copy_(torch.from_numpy(weight_hh))
        module.bias_ih_l0.copy_(torch.from_numpy(bias_ih))
        module.bias_hh_l0.copy_(torch.from_numpy(bias_hh))
        expected_output, (expected_hidden, expected_cell) = module(
            torch.from_numpy(source)[None, None],
            (torch.from_numpy(hidden.copy())[None, None], torch.from_numpy(cell.copy())[None, None]),
        )

    actual_hidden = hidden.copy()
    actual_cell = cell.copy()
    actual_output = np.empty(hidden_size, dtype=np.float32)
    scratch = np.empty(4 * hidden_size, dtype=np.float32)
    assert lib.audio_lstm_step_f32(
        _fptr(source), _fptr(weight_ih), _fptr(weight_hh), _fptr(bias_ih),
        _fptr(bias_hh), _fptr(actual_hidden), _fptr(actual_cell),
        _fptr(actual_output), _fptr(scratch), scratch.nbytes, input_size, hidden_size,
    ) == 0
    expected_output_np = expected_output[0, 0].numpy()
    expected_hidden_np = expected_hidden[0, 0].numpy()
    expected_cell_np = expected_cell[0, 0].numpy()
    maximum = max(
        float(np.max(np.abs(actual_output - expected_output_np))),
        float(np.max(np.abs(actual_hidden - expected_hidden_np))),
        float(np.max(np.abs(actual_cell - expected_cell_np))),
    )
    assert maximum <= 1.0e-7, maximum
    assert lib.audio_lstm_step_f32(
        _fptr(source), _fptr(weight_ih), _fptr(weight_hh), _fptr(bias_ih),
        _fptr(bias_hh), _fptr(actual_hidden), _fptr(actual_cell),
        _fptr(actual_output), _fptr(scratch), scratch.nbytes - 1, input_size, hidden_size,
    ) == -3
    print(f"audio_lstm_step max_diff={maximum:.8e} tol=1e-07 [PASS]")


def check_resample() -> None:
    source = np.random.default_rng(20260720).normal(0.0, 0.2, 97).astype(np.float32)
    output_frames = lib.audio_resampled_frame_count(source.size, 48000, 16000)
    assert output_frames == 33
    actual = np.empty(output_frames, dtype=np.float32)
    assert lib.audio_resample_linear_f32(
        _fptr(source), source.size, 48000, _fptr(actual), output_frames, 16000
    ) == 0
    expected = source[np.arange(output_frames, dtype=np.int64) * 3]
    assert np.array_equal(actual, expected)
    invalid = np.empty(output_frames + 1, dtype=np.float32)
    assert lib.audio_resample_linear_f32(
        _fptr(source), source.size, 48000, _fptr(invalid), invalid.size, 16000
    ) == -2
    print("audio_resample_linear_48k_to_16k max_diff=0 tol=0 [PASS]")

    source = np.random.default_rng(44100).normal(0.0, 0.2, 127).astype(np.float32)
    output_frames = lib.audio_resampled_frame_count(source.size, 44100, 16000)
    actual = np.empty(output_frames, dtype=np.float32)
    assert lib.audio_resample_linear_f32(
        _fptr(source), source.size, 44100, _fptr(actual), output_frames, 16000
    ) == 0
    expected = np.empty_like(actual)
    for output_index in range(output_frames):
        numerator = output_index * 44100
        left = numerator // 16000
        remainder = numerator % 16000
        right = min(left + 1, source.size - 1)
        fraction = np.float32(remainder) / np.float32(16000)
        expected[output_index] = np.float32(
            source[left] + fraction * np.float32(source[right] - source[left])
        )
    max_diff = float(np.max(np.abs(actual - expected)))
    assert max_diff <= 1.0e-7, max_diff
    print(
        f"audio_resample_linear_44k1_to_16k max_diff={max_diff:.8e} "
        "tol=1.0e-07 [PASS]"
    )


def _windowed_sinc_reference(
    source: np.ndarray, input_rate: int, output_rate: int, radius: int,
) -> np.ndarray:
    output_frames = 1 + ((source.size - 1) * output_rate) // input_rate
    output = np.empty(output_frames, dtype=np.float32)
    cutoff = min(1.0, output_rate / input_rate)
    for frame in range(output_frames):
        coordinate = frame * input_rate / output_rate
        center = math.floor(coordinate)
        weighted = 0.0
        weight_sum = 0.0
        for tap in range(center - radius + 1, center + radius + 1):
            if tap < 0 or tap >= source.size:
                continue
            distance = coordinate - tap
            scaled = cutoff * distance
            sinc = 1.0 if abs(scaled) < 1.0e-12 else math.sin(math.pi * scaled) / (math.pi * scaled)
            window_x = distance / radius
            if abs(window_x) >= 1.0:
                continue
            weight = cutoff * sinc * (0.5 * (1.0 + math.cos(math.pi * window_x)))
            weighted += float(source[tap]) * weight
            weight_sum += weight
        output[frame] = weighted / weight_sum if weight_sum else 0.0
    return output


def check_bandlimited_resample() -> None:
    input_rate = 44100
    output_rate = 16000
    radius = 16
    source = np.random.default_rng(16000).normal(0.0, 0.2, 257).astype(np.float32)
    expected = _windowed_sinc_reference(source, input_rate, output_rate, radius)
    actual = np.empty_like(expected)
    assert lib.audio_resample_windowed_sinc_f32(
        _fptr(source), source.size, input_rate, _fptr(actual), actual.size,
        output_rate, radius,
    ) == 0
    max_diff = float(np.max(np.abs(actual - expected)))
    assert max_diff <= 3.0e-8, max_diff

    time = np.arange(4800, dtype=np.float64) / 48000.0
    alias_source = np.sin(2.0 * math.pi * 12000.0 * time).astype(np.float32)
    alias_frames = lib.audio_resampled_frame_count(alias_source.size, 48000, 16000)
    linear = np.empty(alias_frames, dtype=np.float32)
    filtered = np.empty(alias_frames, dtype=np.float32)
    assert lib.audio_resample_linear_f32(
        _fptr(alias_source), alias_source.size, 48000, _fptr(linear), alias_frames, 16000
    ) == 0
    assert lib.audio_resample_windowed_sinc_f32(
        _fptr(alias_source), alias_source.size, 48000, _fptr(filtered), alias_frames,
        16000, radius,
    ) == 0
    trim = radius
    linear_rms = float(np.sqrt(np.mean(linear[trim:-trim] ** 2)))
    filtered_rms = float(np.sqrt(np.mean(filtered[trim:-trim] ** 2)))
    assert filtered_rms < linear_rms * 0.05, (linear_rms, filtered_rms)
    print(
        f"audio_resample_windowed_sinc max_diff={max_diff:.8e} tol=3.0e-08 [PASS] "
        f"alias_rejection={linear_rms / max(filtered_rms, 1.0e-20):.2f}x"
    )


def check_precomputed_stft() -> None:
    n_fft = 400
    hop = 160
    bins = n_fft // 2 + 1
    samples = np.random.default_rng(73).normal(0.0, 0.1, 3200).astype(np.float32)
    frames = samples.size // hop
    window = np.empty(n_fft, dtype=np.float32)
    cos_table = np.empty((bins, n_fft), dtype=np.float32)
    sin_table = np.empty_like(cos_table)
    assert lib.audio_stft_precompute_tables_f32(
        n_fft, _fptr(window), _fptr(cos_table), _fptr(sin_table)
    ) == 0
    angle = -2 * np.pi * np.outer(np.arange(bins), np.arange(n_fft)) / n_fft
    hann = np.hanning(n_fft + 1)[:-1]
    table_error = max(float(np.abs(window - hann).max()),
                      float(np.abs(cos_table - np.cos(angle)).max()),
                      float(np.abs(sin_table - np.sin(angle)).max()))
    # Allow the FP32 phase rounding of a 400-sample DFT.
    assert table_error <= 1.5e-4, table_error
    print(f"audio_stft_tables max_diff={table_error:.8e} tol=1.5e-04 [PASS]")
    direct = np.empty((frames, bins), dtype=np.float32)
    table = np.empty_like(direct)
    assert lib.audio_whisper_stft_power_reference_f32(
        _fptr(samples), samples.size, _fptr(direct), frames
    ) == 0
    assert lib.audio_stft_power_precomputed_f32(
        _fptr(samples), samples.size, _fptr(window), _fptr(cos_table),
        _fptr(sin_table), n_fft, hop, _fptr(table), frames
    ) == 0
    assert np.array_equal(table, direct)
    print("audio_stft_precomputed_vs_direct max_diff=0 tol=0 [PASS]")

    fft_power = np.empty_like(direct)
    fft_scratch = np.empty(n_fft * 2, dtype=np.float32)
    assert lib.audio_stft_power_fft400_f32(
        _fptr(samples), samples.size, _fptr(window), _fptr(cos_table),
        _fptr(sin_table), hop, _fptr(fft_power), frames, _fptr(fft_scratch),
    ) == 0
    padded = np.pad(samples, n_fft // 2, mode="reflect")
    segments = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:frames]
    reference = np.abs(np.fft.rfft(segments * hann)) ** 2
    for label, result in (("table", table), ("fft400", fft_power)):
        delta = float(np.abs(result - reference).max())
        assert delta <= 4e-4, (label, delta)
        print(f"audio_stft_{label}_numpy max_diff={delta:.8e} tol=4.0e-04 [PASS]")
    max_diff = float(np.max(np.abs(fft_power - direct)))
    rmse = float(np.sqrt(np.mean((fft_power - direct) ** 2)))
    assert max_diff <= 4.0e-4, max_diff
    assert rmse <= 5.0e-5, rmse
    print(
        f"audio_stft_fft400_vs_direct max_diff={max_diff:.8e} tol=4.0e-04 [PASS] "
        f"rmse={rmse:.8e} rmse_tol=5.0e-05"
    )


def check_centered_window_stft_and_log_mel() -> None:
    n_fft = 16
    window_length = 10
    hop = 4
    bins = n_fft // 2 + 1
    samples = np.random.default_rng(512400).normal(0.0, 0.2, 33).astype(np.float32)
    window = np.hanning(window_length + 1)[:-1].astype(np.float32)
    frames = samples.size // hop + 1
    table_window = np.empty(n_fft, dtype=np.float32)
    cos_table = np.empty((bins, n_fft), dtype=np.float32)
    sin_table = np.empty_like(cos_table)
    assert lib.audio_stft_precompute_tables_f32(
        n_fft, _fptr(table_window), _fptr(cos_table), _fptr(sin_table)
    ) == 0

    expected = np.empty((frames, bins), dtype=np.float32)
    window_start = (n_fft - window_length) // 2
    for frame in range(frames):
        for frequency in range(bins):
            real = np.float32(0.0)
            imag = np.float32(0.0)
            for sample in range(window_length):
                fft_sample = window_start + sample
                source = frame * hop + fft_sample - n_fft // 2
                if source < 0 or source >= samples.size:
                    continue
                value = np.float32(samples[source] * window[sample])
                real = np.float32(real + np.float32(value * cos_table[frequency, fft_sample]))
                imag = np.float32(imag + np.float32(value * sin_table[frequency, fft_sample]))
            expected[frame, frequency] = np.float32(real * real + imag * imag)

    actual = np.empty_like(expected)
    assert lib.audio_stft_power_centered_window_f32(
        _fptr(samples), samples.size, _fptr(window), window_length,
        _fptr(cos_table), _fptr(sin_table), n_fft, hop, 0,
        _fptr(actual), frames,
    ) == 0
    max_diff = float(np.max(np.abs(actual - expected)))
    assert max_diff <= 2.0e-6, max_diff

    filters = np.random.default_rng(128257).uniform(0.0, 0.2, (3, bins)).astype(np.float32)
    epsilon = np.float32(2.0 ** -24)
    actual_mel = np.empty((frames, filters.shape[0]), dtype=np.float32)
    assert lib.audio_log_mel_time_major_f32(
        _fptr(actual), _fptr(filters), _fptr(actual_mel), frames, bins,
        filters.shape[0], float(epsilon),
    ) == 0
    expected_mel = np.log(actual @ filters.T + epsilon).astype(np.float32)
    mel_diff = float(np.max(np.abs(actual_mel - expected_mel)))
    assert mel_diff <= 1.0e-6, mel_diff
    print(f"audio_log_mel_time_major max_diff={mel_diff:.8e} tol=1.0e-06 [PASS]")
    print(
        f"audio_centered_window_stft max_diff={max_diff:.8e} tol=2.0e-06 [PASS] "
        f"log_mel_max_diff={mel_diff:.8e} tol=1.0e-06"
    )


def check_grouped_conv2d() -> None:
    rng = np.random.default_rng(20260829)

    def run_case(
        channels_in: int,
        channels_out: int,
        groups: int,
        *,
        width: int = 7,
        height: int = 6,
        kernel_width: int = 3,
        kernel_height: int = 3,
        stride_width: int = 2,
        stride_height: int = 2,
        padding_width: int = 1,
        padding_height: int = 1,
        with_bias: bool = True,
    ) -> float:
        output_width = (width + 2 * padding_width - kernel_width) // stride_width + 1
        output_height = (height + 2 * padding_height - kernel_height) // stride_height + 1
        input_value = rng.normal(0.0, 0.2, (channels_in, height, width)).astype(np.float32)
        weight = rng.normal(
            0.0, 0.1,
            (channels_out, channels_in // groups, kernel_height, kernel_width),
        ).astype(np.float32)
        bias = (rng.normal(0.0, 0.05, channels_out).astype(np.float32)
                if with_bias else None)
        scalar = np.empty((channels_out, output_height, output_width), dtype=np.float32)
        serial_simd = np.empty_like(scalar)
        actual = np.empty((channels_out, output_height, output_width), dtype=np.float32)
        original_threads = lib.ck_get_num_threads()
        original_simd_override = os.environ.get("CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD")
        try:
            os.environ["CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD"] = "1"
            assert lib.audio_conv2d_whc_grouped_f32(
                _fptr(input_value), _fptr(weight),
                _fptr(bias) if bias is not None else None, _fptr(scalar),
                width, height, channels_in, channels_out, kernel_width, kernel_height,
                stride_width, stride_height, padding_width, padding_height, groups,
                output_width, output_height,
            ) == 0
            os.environ.pop("CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD", None)
            lib.ck_set_num_threads(1)
            assert lib.audio_conv2d_whc_grouped_f32(
                _fptr(input_value), _fptr(weight),
                _fptr(bias) if bias is not None else None, _fptr(serial_simd),
                width, height, channels_in, channels_out, kernel_width, kernel_height,
                stride_width, stride_height, padding_width, padding_height, groups,
                output_width, output_height,
            ) == 0
            lib.ck_set_num_threads(max(2, original_threads))
            assert lib.audio_conv2d_whc_grouped_f32(
                _fptr(input_value), _fptr(weight),
                _fptr(bias) if bias is not None else None, _fptr(actual),
                width, height, channels_in, channels_out, kernel_width, kernel_height,
                stride_width, stride_height, padding_width, padding_height, groups,
                output_width, output_height,
            ) == 0
        finally:
            lib.ck_set_num_threads(original_threads)
            if original_simd_override is None:
                os.environ.pop("CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD", None)
            else:
                os.environ["CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD"] = original_simd_override
        assert np.array_equal(actual.view(np.uint32), scalar.view(np.uint32))
        assert np.array_equal(serial_simd.view(np.uint32), scalar.view(np.uint32))
        expected = F.conv2d(
            torch.from_numpy(input_value[None]), torch.from_numpy(weight),
            torch.from_numpy(bias) if bias is not None else None,
            stride=(stride_height, stride_width),
            padding=(padding_height, padding_width), groups=groups,
        ).numpy()[0]
        difference = np.abs(actual - expected)
        maximum = float(np.max(difference))
        assert maximum <= 3.0e-7, maximum
        return maximum

    regular = run_case(3, 5, 1)
    depthwise = run_case(4, 4, 4)
    pointwise_tail = run_case(
        17, 9, 1, width=19, height=5, kernel_width=1, kernel_height=1,
        stride_width=1, stride_height=1, padding_width=0, padding_height=0)
    grouped_pointwise = [
        run_case(14, 18, 2, width=width, height=3, kernel_width=1, kernel_height=1,
                 stride_width=1, stride_height=1, padding_width=0, padding_height=0,
                 with_bias=width % 2 == 0)
        for width in (5, 6, 42, 43, 44)
    ]
    stride_two_width = [
        run_case(4, 6, 2, width=width, height=7)
        for width in (17, 18, 19, 33, 34)
    ]
    depthwise_width = run_case(
        8, 8, 8, width=19, height=5, stride_width=1, stride_height=1,
        with_bias=False)
    caller_simd_override = os.environ.get("CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD")
    os.environ["CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD"] = "caller-owned"
    try:
        stride_one_general = run_case(
            3, 5, 1, width=17, height=7, stride_width=1, stride_height=1)
        assert os.environ["CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD"] == "caller-owned"
    finally:
        if caller_simd_override is None:
            os.environ.pop("CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD", None)
        else:
            os.environ["CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD"] = caller_simd_override
    grouped_stride_one = run_case(
        4, 6, 2, width=16, height=7, stride_width=1, stride_height=1)
    asymmetric = run_case(
        4, 6, 2, width=17, height=8, kernel_width=3, kernel_height=2,
        stride_width=1, stride_height=2, padding_width=1, padding_height=0)
    threshold_diffs = [
        run_case(
            3, 5, 1, width=output_width, height=5,
            stride_width=1, stride_height=1)
        for output_width in (7, 8, 9, 15, 16, 17)
    ]
    maximum = max(regular, depthwise, pointwise_tail, *grouped_pointwise,
                  *stride_two_width, depthwise_width, stride_one_general,
                  grouped_stride_one, asymmetric, *threshold_diffs)
    assert maximum <= 3.0e-7
    print(
        f"audio_grouped_conv2d max_diff={maximum:.8e} tol=3.0e-07 [PASS] "
        f"regular_max_diff={regular:.8e} depthwise_max_diff={depthwise:.8e} "
        f"pointwise_tail_max_diff={pointwise_tail:.8e} "
        f"grouped_pointwise_max_diff={max(grouped_pointwise):.8e} "
        f"stride_two_width_max_diff={max(stride_two_width):.8e} "
        f"depthwise_width_max_diff={depthwise_width:.8e} "
        f"stride_one_general_max_diff={stride_one_general:.8e} "
        f"grouped_stride_one_max_diff={grouped_stride_one:.8e} "
        f"asymmetric_max_diff={asymmetric:.8e} "
        f"threshold_max_diff={max(threshold_diffs):.8e}"
    )


def check_fastconformer_subsampling() -> None:
    rng = np.random.default_rng(20260919)
    feature_frames, live_frames, feature_channels = 9, 8, 16
    conv_channels, hidden_size = 4, 6
    kernel_size, stride = 3, 2

    features = rng.normal(0.0, 0.2, (feature_frames, feature_channels)).astype(np.float32)
    weights = [
        rng.normal(0.0, 0.1, (conv_channels, 1, 3, 3)).astype(np.float32),
        rng.normal(0.0, 0.03, conv_channels).astype(np.float32),
        rng.normal(0.0, 0.1, (conv_channels, 1, 3, 3)).astype(np.float32),
        rng.normal(0.0, 0.03, conv_channels).astype(np.float32),
        rng.normal(0.0, 0.1, (conv_channels, conv_channels, 1, 1)).astype(np.float32),
        rng.normal(0.0, 0.03, conv_channels).astype(np.float32),
        rng.normal(0.0, 0.1, (conv_channels, 1, 3, 3)).astype(np.float32),
        rng.normal(0.0, 0.03, conv_channels).astype(np.float32),
        rng.normal(0.0, 0.1, (conv_channels, conv_channels, 1, 1)).astype(np.float32),
        rng.normal(0.0, 0.03, conv_channels).astype(np.float32),
    ]

    value = torch.from_numpy(features)[None, None]
    live = live_frames
    for weight_index, groups, apply_relu in ((0, 1, True), (2, conv_channels, False)):
        value = F.conv2d(
            value,
            torch.from_numpy(weights[weight_index]),
            torch.from_numpy(weights[weight_index + 1]),
            stride=2,
            padding=1,
            groups=groups,
        )
        live = (live + 1) // 2
        value[:, :, live:, :] = 0.0
        if apply_relu:
            value = torch.relu(value)
    value = F.conv2d(value, torch.from_numpy(weights[4]), torch.from_numpy(weights[5]))
    value[:, :, live:, :] = 0.0
    value = torch.relu(value)
    value = F.conv2d(
        value, torch.from_numpy(weights[6]), torch.from_numpy(weights[7]),
        stride=2, padding=1, groups=conv_channels,
    )
    live = (live + 1) // 2
    value[:, :, live:, :] = 0.0
    value = F.conv2d(value, torch.from_numpy(weights[8]), torch.from_numpy(weights[9]))
    value[:, :, live:, :] = 0.0
    value = torch.relu(value)
    tokens = value.permute(0, 2, 1, 3).reshape(value.shape[2], -1)
    linear_weight = rng.normal(0.0, 0.1, (hidden_size, tokens.shape[1])).astype(np.float32)
    linear_bias = rng.normal(0.0, 0.03, hidden_size).astype(np.float32)
    expected = F.linear(
        tokens, torch.from_numpy(linear_weight), torch.from_numpy(linear_bias)
    ).numpy()

    workspace_bytes = int(lib.audio_fastconformer_subsampling_workspace_bytes(
        feature_frames, feature_channels, conv_channels, kernel_size, stride,
    ))
    assert workspace_bytes > 0
    workspace = np.empty(workspace_bytes, dtype=np.uint8)
    actual = np.empty_like(expected)
    produced = ctypes.c_int(-1)
    arguments = [
        _fptr(features),
        *(_fptr(weight) for weight in weights),
        _fptr(linear_weight),
        _fptr(linear_bias),
        _fptr(actual),
        ctypes.c_void_p(workspace.ctypes.data),
        workspace_bytes,
        feature_frames,
        live_frames,
        feature_channels,
        conv_channels,
        hidden_size,
        kernel_size,
        stride,
        actual.shape[0],
        ctypes.byref(produced),
    ]
    assert lib.audio_fastconformer_subsampling_f32(*arguments) == 0
    assert produced.value == expected.shape[0]
    difference = np.abs(actual - expected)
    maximum = float(np.max(difference))
    rmse = float(np.sqrt(np.mean(difference * difference)))
    assert maximum <= 3.0e-7, maximum
    assert rmse <= 1.0e-7, rmse

    undersized = list(arguments)
    undersized[15] = workspace_bytes - 1
    assert lib.audio_fastconformer_subsampling_f32(*undersized) == -2
    insufficient_output = list(arguments)
    insufficient_output[23] = actual.shape[0] - 1
    assert lib.audio_fastconformer_subsampling_f32(*insufficient_output) == -3
    print(
        "audio_fastconformer_subsampling "
        f"max_diff={maximum:.8e} tol=3.0e-07 [PASS] "
        f"rmse={rmse:.8e} rmse_tol=1.0e-07"
    )


def check_fastconformer_block() -> None:
    rng = np.random.default_rng(20260920)
    frames, hidden_size, intermediate_size = 5, 8, 13
    heads, head_dim, conv_kernel = 2, 4, 3
    norm_epsilon = batch_epsilon = 1.0e-5

    def random(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return rng.normal(0.0, scale, shape).astype(np.float32)

    def norm_pair() -> tuple[np.ndarray, np.ndarray]:
        return random((hidden_size,), 0.03) + 1.0, random((hidden_size,), 0.02)

    input_value = random((frames, hidden_size), 0.2)
    relative_positions = random((2 * frames - 1, hidden_size), 0.2)
    ff1_norm_weight, ff1_norm_bias = norm_pair()
    ff1_up_weight = random((intermediate_size, hidden_size))
    ff1_up_bias = random((intermediate_size,), 0.02)
    ff1_down_weight = random((hidden_size, intermediate_size))
    ff1_down_bias = random((hidden_size,), 0.02)
    attn_norm_weight, attn_norm_bias = norm_pair()
    q_weight, k_weight, v_weight = (
        random((hidden_size, hidden_size)) for _ in range(3)
    )
    q_bias, k_bias, v_bias = (random((hidden_size,), 0.02) for _ in range(3))
    relative_weight = random((hidden_size, hidden_size))
    attn_bias_u = random((hidden_size,), 0.03)
    attn_bias_v = random((hidden_size,), 0.03)
    attn_out_weight = random((hidden_size, hidden_size))
    attn_out_bias = random((hidden_size,), 0.02)
    conv_norm_weight, conv_norm_bias = norm_pair()
    conv_pw1_weight = random((2 * hidden_size, hidden_size, 1))
    conv_pw1_bias = random((2 * hidden_size,), 0.02)
    conv_dw_weight = random((hidden_size, 1, conv_kernel))
    conv_dw_bias = random((hidden_size,), 0.02)
    conv_bn_mean = random((hidden_size,), 0.04)
    conv_bn_variance = np.abs(random((hidden_size,), 0.08)) + 0.5
    conv_bn_weight = random((hidden_size,), 0.03) + 1.0
    conv_bn_bias = random((hidden_size,), 0.02)
    conv_pw2_weight = random((hidden_size, hidden_size, 1))
    conv_pw2_bias = random((hidden_size,), 0.02)
    ff2_norm_weight, ff2_norm_bias = norm_pair()
    ff2_up_weight = random((intermediate_size, hidden_size))
    ff2_up_bias = random((intermediate_size,), 0.02)
    ff2_down_weight = random((hidden_size, intermediate_size))
    ff2_down_bias = random((hidden_size,), 0.02)
    out_norm_weight, out_norm_bias = norm_pair()

    def tensor(value: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(value)

    def layer_norm(value: torch.Tensor, weight: np.ndarray, bias: np.ndarray) -> torch.Tensor:
        return F.layer_norm(value, (hidden_size,), tensor(weight), tensor(bias), norm_epsilon)

    value = tensor(input_value)
    branch = F.linear(
        F.silu(F.linear(layer_norm(value, ff1_norm_weight, ff1_norm_bias),
                        tensor(ff1_up_weight), tensor(ff1_up_bias))),
        tensor(ff1_down_weight), tensor(ff1_down_bias),
    )
    value = value + 0.5 * branch
    normalized = layer_norm(value, attn_norm_weight, attn_norm_bias)
    query = F.linear(normalized, tensor(q_weight), tensor(q_bias)).reshape(frames, heads, head_dim)
    key = F.linear(normalized, tensor(k_weight), tensor(k_bias)).reshape(frames, heads, head_dim)
    val = F.linear(normalized, tensor(v_weight), tensor(v_bias)).reshape(frames, heads, head_dim)
    relative = F.linear(tensor(relative_positions), tensor(relative_weight), None).reshape(
        2 * frames - 1, heads, head_dim
    )
    u = tensor(attn_bias_u).reshape(heads, head_dim)
    v = tensor(attn_bias_v).reshape(heads, head_dim)
    scores = torch.empty((heads, frames, frames), dtype=torch.float32)
    for query_frame in range(frames):
        for key_frame in range(frames):
            relative_frame = frames - 1 + key_frame - query_frame
            scores[:, query_frame, key_frame] = (
                ((query[query_frame] + u) * key[key_frame]).sum(dim=-1)
                + ((query[query_frame] + v) * relative[relative_frame]).sum(dim=-1)
            ) * (head_dim ** -0.5)
    probabilities = torch.softmax(scores, dim=-1)
    attended = torch.einsum("hqk,khd->qhd", probabilities, val).reshape(frames, hidden_size)
    value = value + F.linear(attended, tensor(attn_out_weight), tensor(attn_out_bias))
    channel = layer_norm(value, conv_norm_weight, conv_norm_bias).T[None]
    packed = F.conv1d(channel, tensor(conv_pw1_weight), tensor(conv_pw1_bias))
    gated = packed[:, :hidden_size] * torch.sigmoid(packed[:, hidden_size:])
    convolved = F.conv1d(
        gated, tensor(conv_dw_weight), tensor(conv_dw_bias),
        padding=conv_kernel // 2, groups=hidden_size,
    )
    convolved = (convolved - tensor(conv_bn_mean)[None, :, None]) / torch.sqrt(
        tensor(conv_bn_variance)[None, :, None] + batch_epsilon
    )
    convolved = convolved * tensor(conv_bn_weight)[None, :, None]
    convolved = convolved + tensor(conv_bn_bias)[None, :, None]
    convolved = F.silu(convolved)
    value = value + F.conv1d(
        convolved, tensor(conv_pw2_weight), tensor(conv_pw2_bias)
    )[0].T
    branch = F.linear(
        F.silu(F.linear(layer_norm(value, ff2_norm_weight, ff2_norm_bias),
                        tensor(ff2_up_weight), tensor(ff2_up_bias))),
        tensor(ff2_down_weight), tensor(ff2_down_bias),
    )
    expected = layer_norm(
        value + 0.5 * branch, out_norm_weight, out_norm_bias
    ).numpy()

    ordered = [
        input_value, relative_positions,
        ff1_norm_weight, ff1_norm_bias, ff1_up_weight, ff1_up_bias,
        ff1_down_weight, ff1_down_bias, attn_norm_weight, attn_norm_bias,
        q_weight, q_bias, k_weight, k_bias, v_weight, v_bias,
        relative_weight, attn_bias_u, attn_bias_v, attn_out_weight,
        attn_out_bias, conv_norm_weight, conv_norm_bias, conv_pw1_weight,
        conv_pw1_bias, conv_dw_weight, conv_dw_bias, conv_bn_mean,
        conv_bn_variance, conv_bn_weight, conv_bn_bias, conv_pw2_weight,
        conv_pw2_bias, ff2_norm_weight, ff2_norm_bias, ff2_up_weight,
        ff2_up_bias, ff2_down_weight, ff2_down_bias, out_norm_weight,
        out_norm_bias,
    ]
    workspace_bytes = int(lib.audio_fastconformer_block_workspace_bytes(
        frames, hidden_size, intermediate_size, heads,
    ))
    assert workspace_bytes > 0
    configured_threads = int(lib.ck_get_num_threads())
    extra_score_rows = max(configured_threads, heads) - heads
    minimum_workspace_bytes = (
        workspace_bytes - extra_score_rows * frames * np.dtype(np.float32).itemsize
    )
    assert minimum_workspace_bytes > 0
    workspace = np.empty(workspace_bytes, dtype=np.uint8)
    actual = np.empty_like(expected)
    arguments = [
        *(_fptr(item) for item in ordered), _fptr(actual),
        ctypes.c_void_p(workspace.ctypes.data), workspace_bytes,
        frames, hidden_size, intermediate_size, heads, head_dim, conv_kernel,
        norm_epsilon, batch_epsilon,
    ]
    assert lib.audio_fastconformer_block_f32(*arguments) == 0
    difference = np.abs(actual - expected)
    maximum = float(np.max(difference))
    rmse = float(np.sqrt(np.mean(difference * difference)))
    assert maximum <= 2.0e-6, maximum
    assert rmse <= 5.0e-7, rmse

    minimum_workspace = np.empty(minimum_workspace_bytes, dtype=np.uint8)
    minimum_workspace_output = np.empty_like(expected)
    minimum_workspace_arguments = list(arguments)
    minimum_workspace_arguments[41] = _fptr(minimum_workspace_output)
    minimum_workspace_arguments[42] = ctypes.c_void_p(
        minimum_workspace.ctypes.data
    )
    minimum_workspace_arguments[43] = minimum_workspace_bytes
    assert lib.audio_fastconformer_block_f32(*minimum_workspace_arguments) == 0
    assert np.array_equal(
        minimum_workspace_output.view(np.uint32), actual.view(np.uint32)
    )

    in_place = input_value.copy()
    in_place_arguments = list(arguments)
    in_place_arguments[0] = _fptr(in_place)
    in_place_arguments[41] = _fptr(in_place)
    assert lib.audio_fastconformer_block_f32(*in_place_arguments) == 0
    assert np.array_equal(in_place, actual)

    undersized = list(arguments)
    undersized[43] = minimum_workspace_bytes - 1
    assert lib.audio_fastconformer_block_f32(*undersized) == -3
    invalid_geometry = list(arguments)
    invalid_geometry[48] = head_dim + 1
    assert lib.audio_fastconformer_block_f32(*invalid_geometry) == -2
    assert lib.audio_fastconformer_block_workspace_bytes(
        2**30 + 1, hidden_size, intermediate_size, heads,
    ) == 0
    print(
        "audio_fastconformer_block "
        f"max_diff={maximum:.8e} tol=2.0e-06 [PASS] "
        f"rmse={rmse:.8e} rmse_tol=5.0e-07"
    )


def check_split_glu() -> None:
    rng = np.random.default_rng(20260830)
    channels, frames = 1280, 37
    packed = rng.normal(0.0, 0.7, (2 * channels, frames)).astype(np.float32)
    actual = np.empty((channels, frames), dtype=np.float32)
    assert lib.audio_glu_split_channel_major_f32(
        _fptr(packed), _fptr(actual), channels, frames,
    ) == 0
    value = torch.from_numpy(packed[:channels])
    gate = torch.from_numpy(packed[channels:])
    # Vector sigmoid and scalar expf can round in opposite directions.
    # Anchor absolute error to a single FP32 rounding of the FP64 oracle.
    reference = (value.double() * torch.sigmoid(gate.double())).float().numpy()
    expected = (value * torch.sigmoid(gate)).numpy()
    maximum = float(np.max(np.abs(actual - reference)))
    difference = actual - expected
    rmse = float(np.sqrt(np.mean(difference * difference)))
    assert maximum <= 1.2e-7, maximum
    assert rmse <= 2.0e-8, rmse
    np.testing.assert_array_max_ulp(actual, reference, maxulp=2)
    np.testing.assert_array_max_ulp(actual, expected, maxulp=3)
    print(
        "audio_split_glu "
        f"max_diff={maximum:.8e} tol=1.2e-07 [PASS] "
        f"rmse={rmse:.8e} rmse_tol=2.0e-08"
    )


def check_relative_shift() -> None:
    heads, frames = 3, 11
    raw_frames = 2 * frames - 1
    raw = np.arange(heads * frames * raw_frames, dtype=np.float32).reshape(
        heads, frames, raw_frames,
    )
    actual = np.empty((heads, frames, frames), dtype=np.float32)
    assert lib.audio_relative_shift_f32(
        _fptr(raw), _fptr(actual), heads, frames,
    ) == 0
    expected = np.empty_like(actual)
    for query in range(frames):
        for key in range(frames):
            expected[:, query, key] = raw[:, query, frames - 1 + key - query]
    assert np.array_equal(actual, expected)
    print("audio_relative_shift max_diff=0 tol=0 [PASS] exact_index_mapping")


def check_conformer_relative_attention() -> None:
    rng = np.random.default_rng(20260914)
    frames, heads, head_dim = 7, 3, 4
    channels = heads * head_dim
    query = rng.normal(0.0, 0.25, (frames, channels)).astype(np.float32)
    key = rng.normal(0.0, 0.25, (frames, channels)).astype(np.float32)
    value = rng.normal(0.0, 0.25, (frames, channels)).astype(np.float32)
    relative = rng.normal(0.0, 0.25, (2 * frames - 1, channels)).astype(np.float32)
    bias_u = rng.normal(0.0, 0.1, (heads, head_dim)).astype(np.float32)
    bias_v = rng.normal(0.0, 0.1, (heads, head_dim)).astype(np.float32)
    scale = np.float32(head_dim**-0.5)

    q = torch.from_numpy(query).reshape(frames, heads, head_dim).permute(1, 0, 2)
    k = torch.from_numpy(key).reshape(frames, heads, head_dim).permute(1, 0, 2)
    v = torch.from_numpy(value).reshape(frames, heads, head_dim).permute(1, 0, 2)
    r = torch.from_numpy(relative).reshape(2 * frames - 1, heads, head_dim).permute(1, 0, 2)
    content = (q + torch.from_numpy(bias_u)[:, None, :]) @ k.transpose(1, 2)
    position_raw = (q + torch.from_numpy(bias_v)[:, None, :]) @ r.transpose(1, 2)
    position = torch.empty((heads, frames, frames), dtype=torch.float32)
    for query_frame in range(frames):
        for key_frame in range(frames):
            position[:, query_frame, key_frame] = position_raw[
                :, query_frame, frames - 1 + key_frame - query_frame,
            ]
    probability = torch.softmax((content + position) * float(scale), dim=-1)
    expected = (probability @ v).permute(1, 0, 2).reshape(frames, channels).numpy()

    actual = np.empty_like(query)
    row_parallel = np.empty_like(query)
    scratch = np.empty((heads, frames), dtype=np.float32)
    row_scratch = np.empty((64, frames), dtype=np.float32)
    assert lib.audio_conformer_relative_attention_f32(
        _fptr(query), _fptr(key), _fptr(value), _fptr(relative),
        _fptr(bias_u), _fptr(bias_v), _fptr(actual), frames, heads,
        head_dim, float(scale), _fptr(scratch), scratch.nbytes,
    ) == 0
    assert lib.audio_conformer_relative_attention_f32(
        _fptr(query), _fptr(key), _fptr(value), _fptr(relative),
        _fptr(bias_u), _fptr(bias_v), _fptr(row_parallel), frames, heads,
        head_dim, float(scale), _fptr(row_scratch), row_scratch.nbytes,
    ) == 0
    assert np.array_equal(row_parallel.view(np.uint32), actual.view(np.uint32))
    maximum = float(np.max(np.abs(actual - expected)))
    rmse = float(np.sqrt(np.mean((actual - expected) ** 2)))
    assert maximum <= 1.5e-7, maximum
    assert rmse <= 4.0e-8, rmse
    assert lib.audio_conformer_relative_attention_f32(
        _fptr(query), _fptr(key), _fptr(value), _fptr(relative),
        _fptr(bias_u), _fptr(bias_v), _fptr(actual), frames, heads,
        head_dim, float(scale), _fptr(scratch), scratch.nbytes - 1,
    ) == -3
    assert lib.audio_conformer_relative_attention_f32(
        _fptr(query), _fptr(key), _fptr(value), _fptr(relative),
        _fptr(bias_u), _fptr(bias_v), _fptr(actual), 2**30 + 1, heads,
        head_dim, float(scale), _fptr(scratch), scratch.nbytes,
    ) == -2
    assert lib.audio_conformer_relative_attention_f32(
        _fptr(query), _fptr(key), _fptr(value), _fptr(relative),
        _fptr(bias_u), _fptr(bias_v), _fptr(actual), 2**30, 3,
        1, 1.0, _fptr(scratch), scratch.nbytes,
    ) == -2

    worker_frames, worker_heads, worker_head_dim = 257, 1, 8
    worker_rng = np.random.default_rng(20260923)
    worker_channels = worker_heads * worker_head_dim
    worker_query = worker_rng.normal(
        0.0, 0.25, (worker_frames, worker_channels)
    ).astype(np.float32)
    worker_key = worker_rng.normal(
        0.0, 0.25, (worker_frames, worker_channels)
    ).astype(np.float32)
    worker_value = worker_rng.normal(
        0.0, 0.25, (worker_frames, worker_channels)
    ).astype(np.float32)
    worker_relative = worker_rng.normal(
        0.0, 0.25, (2 * worker_frames - 1, worker_channels)
    ).astype(np.float32)
    worker_bias_u = worker_rng.normal(0.0, 0.1, worker_channels).astype(np.float32)
    worker_bias_v = worker_rng.normal(0.0, 0.1, worker_channels).astype(np.float32)
    minimum_output = np.empty_like(worker_query)
    expanded_output = np.empty_like(worker_query)
    guard_words = 16
    guard_pattern = np.uint32(0x7FC12345)

    def guarded_scratch(rows: int) -> tuple[np.ndarray, np.ndarray]:
        backing = np.full(
            guard_words + rows * worker_frames + guard_words,
            guard_pattern,
            dtype=np.uint32,
        )
        payload = backing[guard_words:-guard_words].view(np.float32).reshape(
            rows, worker_frames
        )
        return backing, payload

    minimum_backing, minimum_scratch = guarded_scratch(worker_heads)
    expanded_backing, expanded_scratch = guarded_scratch(4)
    original_threads = int(lib.ck_get_num_threads())
    used_worker_count = 0
    try:
        lib.ck_threadpool_global_destroy()
        lib.ck_set_num_threads(4)
        assert lib.ck_get_num_threads() == 4
        worker_arguments = [
            _fptr(worker_query), _fptr(worker_key), _fptr(worker_value),
            _fptr(worker_relative), _fptr(worker_bias_u), _fptr(worker_bias_v),
        ]
        assert lib.audio_conformer_relative_attention_f32(
            *worker_arguments, _fptr(minimum_output), worker_frames,
            worker_heads, worker_head_dim, float(worker_head_dim**-0.5),
            _fptr(minimum_scratch), minimum_scratch.nbytes,
        ) == 0
        assert lib.audio_conformer_relative_attention_f32(
            *worker_arguments, _fptr(expanded_output), worker_frames,
            worker_heads, worker_head_dim, float(worker_head_dim**-0.5),
            _fptr(expanded_scratch), expanded_scratch.nbytes,
        ) == 0
        assert np.array_equal(
            expanded_output.view(np.uint32), minimum_output.view(np.uint32)
        )
        used_worker_rows = np.any(
            expanded_scratch.view(np.uint32) != guard_pattern, axis=1
        )
        used_worker_count = int(np.count_nonzero(used_worker_rows))
        assert used_worker_count > worker_heads
        for backing in (minimum_backing, expanded_backing):
            assert np.all(backing[:guard_words] == guard_pattern)
            assert np.all(backing[-guard_words:] == guard_pattern)
    finally:
        lib.ck_threadpool_global_destroy()
        lib.ck_set_num_threads(original_threads)
    print(
        "audio_conformer_relative_attention "
        f"max_diff={maximum:.8e} tol=1.5e-07 [PASS] "
        f"rmse={rmse:.8e} rmse_tol=4e-08 "
        f"one_head_workers_used={used_worker_count}"
    )


def check_global_log_mel_window() -> None:
    sample_rate = 16000
    samples = (
        np.sin(np.arange(1920, dtype=np.float64) * (2.0 * np.pi * 440.0 / sample_rate))
        * 12000.0
    ).astype("<i2")
    fmt = struct.pack("<HHIIHH", 1, 1, sample_rate, sample_rate * 2, 2, 16)
    chunks = (
        b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"data" + struct.pack("<I", samples.nbytes) + samples.tobytes()
    )
    wav = np.frombuffer(
        b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks,
        dtype=np.uint8,
    )
    decoded = samples.astype(np.float32) / np.float32(32768.0)
    window = np.empty(400, dtype=np.float32)
    cos_table = np.empty((201, 400), dtype=np.float32)
    sin_table = np.empty((201, 400), dtype=np.float32)
    filters = np.empty((4, 201), dtype=np.float32)
    assert lib.audio_stft_precompute_tables_f32(
        400, _fptr(window), _fptr(cos_table), _fptr(sin_table)
    ) == 0
    assert lib.audio_whisper_mel_filters_slaney_f32(
        sample_rate, 400, filters.shape[0], _fptr(filters)
    ) == 0
    # Triangular Slaney filters with area normalization, computed independently.
    top = 15 + 27 * np.log(8.) / np.log(6.4)
    mel = np.linspace(0, top, filters.shape[0] + 2)
    hz = np.where(mel < 15, mel * 1000 / 15, 1000 * 6.4 ** ((mel - 15) / 27))
    bins = np.fft.rfftfreq(400, 1 / sample_rate)
    slopes = (bins - hz[:-1, None]) / np.diff(hz)[:, None]
    triangles = np.maximum(0, np.minimum(slopes[:-1], 1 - slopes[1:]))
    normalization = (2 / (hz[2:] - hz[:-2]))[:, None]
    reference = triangles * normalization
    delta = float(np.abs(filters - reference).max())
    assert delta < 1e-9, delta
    assert not np.signbit(filters[0, 0])
    print(f"audio_slaney_filters max_diff={delta:.8e} tol=1e-09 [PASS]")

    rounded = np.empty_like(filters)
    triangle = lib.audio_mel_filters_slaney_round_triangle_f32
    triangle.argtypes = lib.audio_whisper_mel_filters_slaney_f32.argtypes
    triangle.restype = ctypes.c_int
    assert triangle(sample_rate, 400, rounded.shape[0], _fptr(rounded)) == 0
    rounded_ref = (triangles.astype(np.float32) * normalization).astype(np.float32)
    rounded_ref[0, 0] = -0.0
    np.testing.assert_array_equal(rounded.view(np.uint32), rounded_ref.view(np.uint32))
    print("audio_slaney_rounded max_diff=0 tol=0 [PASS]")

    power = np.empty((12, 201), dtype=np.float32)
    scratch = np.empty(800, dtype=np.float32)
    assert lib.audio_stft_power_fft400_f32(
        _fptr(decoded), decoded.size, _fptr(window), _fptr(cos_table),
        _fptr(sin_table), 160, _fptr(power), power.shape[0], _fptr(scratch)
    ) == 0
    complete = np.empty((4, 12), dtype=np.float32)
    assert lib.audio_whisper_log_mel_from_power_reference_f32(
        _fptr(power), _fptr(filters), complete.shape[0], complete.shape[1],
        _fptr(complete)
    ) == 0

    raw = np.log10(np.maximum(1e-10, filters.astype(np.float64) @ power.T))
    reference = (np.maximum(raw, raw.max() - 8) + 4) / 4
    delta = float(np.abs(reference - complete).max())
    assert delta <= 1e-6, delta
    print(f"audio_whisper_log_mel max_diff={delta:.8e} tol=1e-06 [PASS]")

    actual = np.full((4, 12), 99.0, dtype=np.float32)
    valid = lib.audio_whisper_log_mel_window_wav_pcm16_f32(
        wav.ctypes.data_as(_U8_P), wav.size, 4 * 160, sample_rate,
        _fptr(window), _fptr(cos_table), _fptr(sin_table), _fptr(filters),
        actual.shape[0], actual.shape[1], _fptr(actual)
    )
    expected = np.zeros_like(actual)
    expected[:, :8] = complete[:, 4:]
    assert valid == 8
    assert np.array_equal(actual, expected)
    print("audio_global_log_mel_window max_diff=0 tol=0 [PASS] tail_zero=1")


def _check_conv(name: str, cin: int, cout: int, frames: int, stride: int) -> None:
    rng = np.random.default_rng(cin * 1000 + cout + frames + stride)
    source = rng.normal(0.0, 0.15, (cin, frames)).astype(np.float32)
    weight = rng.normal(0.0, 0.08, (cout, cin, 3)).astype(np.float32)
    bias = rng.normal(0.0, 0.03, cout).astype(np.float32)
    output_frames = (frames + 2 - 3) // stride + 1
    actual = np.empty((cout, output_frames), dtype=np.float32)
    assert lib.audio_conv1d_channel_major_f32(
        _fptr(source), _fptr(weight), _fptr(bias), _fptr(actual),
        cin, cout, frames, 3, stride, 1, output_frames,
    ) == 0
    expected = F.conv1d(
        torch.from_numpy(source)[None], torch.from_numpy(weight),
        torch.from_numpy(bias), stride=stride, padding=1,
    )[0].numpy()
    max_diff = float(np.max(np.abs(actual - expected)))
    rmse = float(np.sqrt(np.mean((actual - expected) ** 2)))
    assert max_diff <= 2.0e-5, (name, max_diff)
    assert rmse <= 2.0e-6, (name, rmse)
    print(
        f"{name} max_diff={max_diff:.8e} tol=2.0e-05 [PASS] "
        f"rmse={rmse:.8e} rmse_tol=2.0e-06"
    )


def check_grouped_conv1d() -> None:
    rng = np.random.default_rng(20260912)
    maximum = 0.0
    for cin, cout, groups in ((8, 12, 4), (16, 16, 16)):
        frames, kernel, stride, padding = 19, 5, 1, 2
        output_frames = (frames + 2 * padding - kernel) // stride + 1
        source = rng.normal(0.0, 0.15, (cin, frames)).astype(np.float32)
        weight = rng.normal(0.0, 0.08, (cout, cin // groups, kernel)).astype(np.float32)
        bias = rng.normal(0.0, 0.03, cout).astype(np.float32)
        actual = np.empty((cout, output_frames), dtype=np.float32)
        assert lib.audio_conv1d_channel_major_grouped_f32(
            _fptr(source), _fptr(weight), _fptr(bias), _fptr(actual), cin, cout,
            frames, kernel, stride, padding, groups, output_frames,
        ) == 0
        expected = F.conv1d(
            torch.from_numpy(source)[None], torch.from_numpy(weight),
            torch.from_numpy(bias), stride=stride, padding=padding, groups=groups,
        )[0].numpy()
        difference = np.abs(actual - expected)
        maximum = max(maximum, float(difference.max()))
        assert float(difference.max()) <= 3.0e-7, (groups, float(difference.max()))
    invalid = np.empty((12, 19), dtype=np.float32)
    assert lib.audio_conv1d_channel_major_grouped_f32(
        _fptr(source), _fptr(weight), _fptr(bias), _fptr(invalid), 16, 12,
        frames, kernel, stride, padding, 5, output_frames,
    ) < 0
    assert lib.audio_conv1d_channel_major_grouped_f32(
        _fptr(source), _fptr(weight), _fptr(bias), _fptr(invalid), 16, 12,
        frames, kernel, stride, 2**30, 4, output_frames,
    ) == -3
    print(f"audio_grouped_conv1d max_diff={maximum:.8e} tol=3.0e-07 [PASS] groups=4,depthwise invalid_group_rejected=1")


def check_conv_stride2_production_equivalence() -> None:
    cin, cout, frames, output_frames = 512, 512, 3000, 1500
    rng = np.random.default_rng(2026080102)
    source = rng.normal(0.0, 0.15, (cin, frames)).astype(np.float32)
    weight = rng.normal(0.0, 0.08, (cout, cin, 3)).astype(np.float32)
    bias = rng.normal(0.0, 0.03, cout).astype(np.float32)
    baseline = np.empty((cout, output_frames), dtype=np.float32)
    optimized = np.empty_like(baseline)
    previous = os.environ.get("CK_DISABLE_AUDIO_CONV_STRIDE2_CONTIGUOUS")
    try:
        os.environ["CK_DISABLE_AUDIO_CONV_STRIDE2_CONTIGUOUS"] = "1"
        assert lib.audio_conv1d_channel_major_f32(
            _fptr(source), _fptr(weight), _fptr(bias), _fptr(baseline),
            cin, cout, frames, 3, 2, 1, output_frames,
        ) == 0
        os.environ.pop("CK_DISABLE_AUDIO_CONV_STRIDE2_CONTIGUOUS", None)
        assert lib.audio_conv1d_channel_major_f32(
            _fptr(source), _fptr(weight), _fptr(bias), _fptr(optimized),
            cin, cout, frames, 3, 2, 1, output_frames,
        ) == 0
    finally:
        if previous is None:
            os.environ.pop("CK_DISABLE_AUDIO_CONV_STRIDE2_CONTIGUOUS", None)
        else:
            os.environ["CK_DISABLE_AUDIO_CONV_STRIDE2_CONTIGUOUS"] = previous
    assert np.array_equal(optimized, baseline)
    print(
        "audio_conv1d_whisper_stem2_production "
        f"compared={optimized.size} max_diff=0 tol=0 [PASS]"
    )


def check_transpose() -> None:
    source = np.arange(7 * 13, dtype=np.float32).reshape(7, 13)
    actual = np.empty((13, 7), dtype=np.float32)
    assert lib.audio_transpose_channel_to_token_f32(
        _fptr(source), _fptr(actual), 7, 13
    ) == 0
    assert np.array_equal(actual, source.T)
    print("audio_channel_to_token_transpose max_diff=0 tol=0 [PASS]")


def check_pytorch_erf_gelu() -> None:
    edge = np.array(
        [
            -20.0, -10.0, -5.0, -3.0, -1.0, -0.5, -0.0,
            0.0, 0.5, 1.0, 3.0, 5.0, 10.0, 20.0,
        ],
        dtype=np.float32,
    )
    random = np.random.default_rng(20260725).normal(0.0, 2.5, 16384).astype(np.float32)
    source = np.concatenate((edge, random))
    actual = source.copy()
    gelu_lib.gelu_erf_fp64_f32_inplace(_fptr(actual), actual.size)
    inv_sqrt_2 = 0.707106781186547524400844362104849039
    expected = np.asarray(
        [
            np.float32(
                0.5 * float(value)
                * (1.0 + math.erf(float(value) * inv_sqrt_2))
            )
            for value in source
        ],
        dtype=np.float32,
    )
    assert np.array_equal(actual, expected)
    print(
        "audio_erf_gelu_fp64_scalar max_diff=0 tol=0 [PASS]",
        flush=True,
    )

    parallel = source.copy()
    gelu_lib.gelu_erf_fp64_f32_parallel_dispatch(_fptr(parallel), parallel.size)
    assert np.array_equal(parallel, expected)
    print(
        "audio_erf_gelu_fp64_parallel max_diff=0 tol=0 [PASS]",
        flush=True,
    )

    pytorch = F.gelu(torch.from_numpy(source), approximate="none").numpy()
    observed = np.abs(actual - pytorch)
    print(
        "audio_pytorch_erf_gelu_observed "
        f"max_diff={float(np.max(observed)):.8e} "
        f"rmse={float(np.sqrt(np.mean(observed * observed))):.8e} "
        f"torch={torch.__version__} "
        f"cpu={torch.backends.cpu.get_cpu_capability()}",
        flush=True,
    )


def _check_cross_attention(name: str, heads: int, query_tokens: int, key_tokens: int, dim: int) -> None:
    rng = np.random.default_rng(heads * 100000 + query_tokens * 1000 + key_tokens + dim)
    query = rng.normal(0.0, 0.12, (heads, query_tokens, dim)).astype(np.float32)
    key = rng.normal(0.0, 0.12, (heads, key_tokens, dim)).astype(np.float32)
    value = rng.normal(0.0, 0.12, (heads, key_tokens, dim)).astype(np.float32)
    actual = np.empty_like(query)
    packed_actual = np.empty_like(query)
    scratch = np.empty((heads, query_tokens, key_tokens), dtype=np.float32)
    key_transpose_scratch = np.empty((heads, dim, key_tokens), dtype=np.float32)
    scale = np.float32(1.0 / math.sqrt(dim))
    serial = np.empty_like(query)
    original_threads = attention_lib.ck_get_num_threads()
    attention_lib.ck_threadpool_global_destroy()
    attention_lib.ck_set_num_threads(1)
    assert attention_lib.attention_forward_query_key_head_major_f32(
        _fptr(query), _fptr(key), _fptr(value), _fptr(serial), _fptr(scratch),
        heads, query_tokens, key_tokens, dim, float(scale),
    ) == 0
    serial_decode_scratch = None
    if query_tokens == 1:
        serial_decode = np.empty_like(query)
        serial_decode_scratch = np.full((heads, key_tokens), np.nan, dtype=np.float32)
        assert attention_lib.attention_forward_query_key_head_major_f32_decode_heads(
            _fptr(query), _fptr(key), _fptr(value), _fptr(serial_decode),
            _fptr(serial_decode_scratch), heads, query_tokens, key_tokens, dim,
            float(scale),
        ) == 0
        assert np.array_equal(serial_decode, serial), name
        assert np.isfinite(serial_decode_scratch).all(), name
    attention_lib.ck_threadpool_global_destroy()
    attention_lib.ck_set_num_threads(20)
    if query_tokens == 1:
        assert attention_lib.attention_forward_query_key_head_major_f32_decode_heads(
            _fptr(query), _fptr(key), _fptr(value), _fptr(actual), _fptr(scratch),
            heads, query_tokens, key_tokens, dim, float(scale),
        ) == 0
        for replay in range(8192):
            actual.fill(np.nan)
            assert attention_lib.attention_forward_query_key_head_major_f32_decode_heads(
                _fptr(query), _fptr(key), _fptr(value), _fptr(actual), _fptr(scratch),
                heads, query_tokens, key_tokens, dim, float(scale),
            ) == 0
            assert np.array_equal(actual, serial), (name, replay)
            assert np.array_equal(scratch.reshape(heads, key_tokens), serial_decode_scratch), (
                name, replay,
            )
    else:
        assert attention_lib.attention_forward_query_key_head_major_f32(
            _fptr(query), _fptr(key), _fptr(value), _fptr(actual), _fptr(scratch),
            heads, query_tokens, key_tokens, dim, float(scale),
        ) == 0
    assert attention_lib.attention_forward_query_key_head_major_f32_packed_k(
        _fptr(query), _fptr(key), _fptr(value), _fptr(packed_actual), _fptr(scratch),
        _fptr(key_transpose_scratch),
        heads, query_tokens, key_tokens, dim, float(scale),
    ) == 0
    assert np.array_equal(actual, serial), name
    assert np.array_equal(packed_actual, serial), name
    # Head-local traversal must retain exclusive query-indexed scratch ownership.
    # Use exactly the public workspace extent, with guards, across uneven workers.
    if query_tokens > 1:
        for workers in (1, 2, 4, 8):
            attention_lib.ck_threadpool_global_destroy()
            attention_lib.ck_set_num_threads(workers)
            for replay in range(3):
                guarded_output = np.full(query.size + 2, -12345.0, dtype=np.float32)
                guarded_scores = np.full(query_tokens * key_tokens + 2, -12345.0, dtype=np.float32)
                guarded_keys = np.full(heads * dim * key_tokens + 2, -12345.0, dtype=np.float32)
                output_view = guarded_output[1:-1].reshape(query.shape)
                assert attention_lib.attention_forward_query_key_head_major_f32_packed_k(
                    _fptr(query), _fptr(key), _fptr(value), _fptr(output_view),
                    _fptr(guarded_scores[1:-1]), _fptr(guarded_keys[1:-1]),
                    heads, query_tokens, key_tokens, dim, float(scale),
                ) == 0
                assert np.array_equal(output_view, serial), (name, workers, replay)
                for guarded in (guarded_output, guarded_scores, guarded_keys):
                    assert guarded[0] == -12345.0 and guarded[-1] == -12345.0, name
    tq = torch.from_numpy(query)
    tk = torch.from_numpy(key)
    tv = torch.from_numpy(value)
    expected = (torch.softmax((tq @ tk.transpose(-1, -2)) * float(scale), dim=-1) @ tv).numpy()
    max_diff = float(np.max(np.abs(actual - expected)))
    rmse = float(np.sqrt(np.mean((actual - expected) ** 2)))
    assert max_diff <= 2.0e-6, (name, max_diff)
    assert rmse <= 3.0e-7, (name, rmse)
    attention_lib.ck_threadpool_global_destroy()
    attention_lib.ck_set_num_threads(original_threads)
    print(
        f"{name} max_diff={max_diff:.8e} tol=2.0e-06 [PASS] "
        f"rmse={rmse:.8e} rmse_tol=3.0e-07"
    )


def check_tiled_f16kv_encoder_attention() -> None:
    rng = np.random.default_rng(20260801)
    heads, tokens, dim = 2, 257, 64
    query = rng.normal(0.0, 0.12, (heads, tokens, dim)).astype(np.float32)
    key = rng.normal(0.0, 0.12, query.shape).astype(np.float32)
    value = rng.normal(0.0, 0.12, query.shape).astype(np.float32)
    actual = np.empty_like(query)
    scale = np.float32(1.0 / math.sqrt(dim))
    assert attention_lib.attention_forward_query_key_head_major_tiled_f16kv_fp32(
        _fptr(query), _fptr(key), _fptr(value), _fptr(actual),
        heads, tokens, tokens, dim, float(scale),
    ) == 0

    tq = torch.from_numpy(query)
    tk = torch.from_numpy(key.astype(np.float16).astype(np.float32))
    tv = torch.from_numpy(value.astype(np.float16).astype(np.float32))
    expected = (
        torch.softmax((tq @ tk.transpose(-1, -2)) * float(scale), dim=-1) @ tv
    ).numpy()
    diff = actual - expected
    max_diff = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    assert max_diff <= 2.0e-5, max_diff
    assert rmse <= 2.0e-6, rmse
    print(
        "audio_encoder_tiled_f16kv_attention "
        f"max_diff={max_diff:.8e} tol=2.0e-05 [PASS] "
        f"rmse={rmse:.8e} rmse_tol=2.0e-06"
    )


def main() -> None:
    capability = torch.backends.cpu.get_cpu_capability()
    assert capability in {"DEFAULT", "NO AVX"}, capability
    torch.set_num_threads(1)
    test_scaled_residual_add_preserves_separate_fp32_operations()
    print("audio_scaled_residual_add max_diff=0 tol=0 [PASS]")
    test_argmax_first_matches_numpy_across_vector_lane_ties()
    test_argmax_first_rejects_nonfinite_input()
    print("audio_argmax_first max_diff=0 tol=0 [PASS]")
    relu = load_lib("libckernel_engine.so").relu_forward_inplace
    relu.argtypes = [_FLOAT_P, ctypes.c_size_t]
    relu.restype = None
    source = np.linspace(-4, 4, 259, dtype=np.float32)
    expected = np.maximum(source, 0)
    relu(_fptr(source), source.size)
    np.testing.assert_array_equal(source, expected)
    print("audio_relu_inplace max_diff=0 tol=0 [PASS]")
    check_wav_pcm16()
    check_pcm()
    check_pad_or_truncate()
    check_hann_window()
    check_preemphasis()
    check_relative_sinusoidal_position()
    check_batch_norm_inference()
    check_lstm_step()
    check_per_feature_normalization()
    check_resample()
    check_bandlimited_resample()
    check_precomputed_stft()
    check_centered_window_stft_and_log_mel()
    check_grouped_conv2d()
    check_fastconformer_subsampling()
    check_fastconformer_block()
    check_split_glu()
    check_relative_shift()
    check_conformer_relative_attention()
    check_global_log_mel_window()
    check_grouped_conv1d()
    _check_conv("audio_conv1d_whisper_stem1", 80, 384, 16, 1)
    _check_conv("audio_conv1d_whisper_stem2", 384, 384, 16, 2)
    check_conv_stride2_production_equivalence()
    check_pytorch_erf_gelu()
    check_transpose()
    _check_cross_attention("audio_encoder_self_attention_equal", 6, 11, 11, 64)
    _check_cross_attention("audio_cross_attention_unequal_small", 3, 5, 17, 8)
    _check_cross_attention("audio_cross_attention_worker_and_key_tails", 5, 33, 31, 17)
    _check_cross_attention("audio_cross_attention_whisper_decode", 6, 1, 1500, 64)
    check_tiled_f16kv_encoder_attention()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
