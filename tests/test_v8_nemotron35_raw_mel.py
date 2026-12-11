"""Generated raw mel with a left-aligned window and a checkpoint filterbank."""

import hashlib
import os
from pathlib import Path
import wave

import numpy as np
import pytest

from version.v8.scripts.build_raw_log_mel_v8 import build_raw_log_mel
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import GGUFReader, read_gguf_directory


def run(folder, pcm, filters, padded, window, hop):
    fft = (filters.shape[1] - 1) * 2
    graph, schema = build_raw_log_mel(len(pcm), padded, window, fft, hop, len(filters),
                                      coefficient=0.97, epsilon=2**-24)
    folder.mkdir()
    call, arena, view, _ = compile_checked_weight_graph(
        folder, graph, {"mel_filterbank": filters}, schema
    )
    view("input")[:] = pcm
    assert call(arena, len(arena)) == 0
    out = view("log_mel").copy()
    view("input")[-1] = np.nan
    assert call(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("log_mel"), out)
    return out


def test_generated_raw_mel_left_window(tmp_path):
    rng = np.random.default_rng(228)
    pcm = rng.normal(0, 0.12, 79).astype(np.float32)
    filters = rng.uniform(0.1, 0.7, (5, 33)).astype(np.float32)
    padded, window, hop, fft = 96, 45, 32, 64
    actual = run(tmp_path / "generated", pcm, filters, padded, window, hop)
    samples = np.zeros(padded, np.float32)
    samples[:len(pcm)] = pcm
    shifted = np.concatenate((samples[:1], samples[1:] - np.float32(0.97) * samples[:-1]))
    border = np.pad(shifted, (fft // 2, fft // 2))
    hann = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(window) / window)).astype(np.float32)

    def expected(window_start):
        rows = []
        for i in range(len(pcm) // hop + 1):
            start = i * hop + window_start
            power = abs(np.fft.rfft(hann * border[start:start + window], n=fft))**2
            rows.append(np.log(filters.astype(np.float64) @ power + 2**-24))
        return np.array(rows)

    np.testing.assert_allclose(actual, expected(0), atol=2e-5, rtol=2e-5)
    assert np.max(np.abs(actual - expected((fft - window) // 2))) > 0.05


def test_released_raw_mel_oracle_diagnostic(tmp_path):
    root = os.environ.get("CK_NEMOTRON35_PEE_RAW_MEL")
    if not root:
        pytest.skip("CK_NEMOTRON35_PEE_RAW_MEL is not configured")
    root = Path(root)
    source = Path(__file__).resolve().parents[1]
    wav = source / "version/v8/test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav"
    assert hashlib.sha256(wav.read_bytes()).hexdigest() == "5fceacff0315d49cb59fcc505bcecf1ed5f2f35c2897b1e65a59f30e5d922150"
    with wave.open(str(wav), "rb") as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000)
        pcm = (np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768)
    weights = root / "encoder.gguf"
    with weights.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "98b97e3b591a268229762fed39b7cbb26a322aa89a15f0bbee49d340bbdf6fe1"
        )
        stream.seek(0)
        reader = GGUFReader(stream)
        assert stream.read(4) == b"GGUF" and reader.u32() == 3
        count, fields = reader.u64(), reader.u64()
        _, tensors, start = read_gguf_directory(reader, fields, count, {"general.alignment"})
    filterbank = tensors["preprocessor.fb"]
    assert filterbank.dims == (257, 128) and filterbank.ggml_type == 0
    filters = np.memmap(weights, mode="r", dtype="<f4", offset=start + filterbank.offset, shape=(128, 257))
    actual = run(tmp_path / "generated", pcm, filters, 120000, 400, 160)
    reference = (root / "pee-oracle-public-wav/raw-mel.f32").read_bytes()
    assert hashlib.sha256(reference).hexdigest() == "80d0c2cc6a0a2593b26277e80f1de4d6290291d0d788feb71ab193d2b1ac6610"
    expected = np.frombuffer(reference, "<f4").reshape((744, 128))
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    error = actual.astype(np.float64) - expected
    print(f"Exploratory NeMo-Speech.cpp comparison: max_abs={np.max(np.abs(error)):.9g}, "
          f"rmse={np.sqrt(np.mean(error**2)):.9g}")
