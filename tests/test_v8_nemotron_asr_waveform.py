"""Test the PCM frontend and opt-in released WAV-to-text harness."""

import os
from pathlib import Path
import wave

import numpy as np
import pytest

from version.v8.scripts.build_nemotron_asr_waveform_frontend import extract_features
from version.v8.scripts.run_nemotron_asr_waveform import Acoustic, attention_ranges, read_pcm16


def test_native_pcm_frontend(tmp_path):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(94)
    pcm = rng.standard_normal(1003, dtype=np.float32) * np.float32(0.2)
    native = extract_features(tmp_path, pcm)
    wave_tensor = torch.from_numpy(pcm)
    audio = torch.cat((wave_tensor[:1], wave_tensor[1:] - 0.97 * wave_tensor[:-1]))
    spec = torch.stft(audio, 512, 160, 400, torch.hann_window(400, periodic=False),
                      return_complex=True, center=True, pad_mode="constant").abs().square()

    mel_max = 15 + np.log(8) / (np.log(6.4) / 27)
    mel = np.linspace(0, mel_max, 130)
    hz = np.where(mel < 15, (200 / 3) * mel, 1000 * np.exp((np.log(6.4) / 27) * (mel - 15)))
    bins = np.linspace(0, 8000, 257)[None, :]
    low = (bins - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None]
    high = (hz[2:, None] - bins) / (hz[2:] - hz[1:-1])[:, None]
    filters = np.maximum(0, np.minimum(low, high)) * (2 / (hz[2:] - hz[:-2]))[:, None]
    expected = torch.log(torch.from_numpy(filters.astype(np.float32)) @ spec + 2 ** -24).T.numpy()
    expected[-1] = 0
    np.testing.assert_allclose(native, expected, atol=1e-5, rtol=1e-5)
    pcm[0] = np.nan
    with pytest.raises(ValueError, match="finite mono FP32"):
        extract_features(tmp_path, pcm)


def test_key_ranges_after_eviction():
    for lookahead in (0, 1, 6, 13):
        chunk = lookahead + 1
        emitted = 11 * chunk
        past = min(70, emitted)
        spans = attention_ranges(emitted, past, chunk, lookahead)
        for row, (first, last, other, end) in enumerate(spans):
            keys = np.arange(emitted - past, emitted + chunk)
            age = (emitted + row) // chunk - keys // chunk
            np.testing.assert_array_equal(keys[first:last], keys[(age >= 0) & (age <= 70 // chunk)])
            assert last == other == end


def test_rejects_wrong_sample_rate(tmp_path):
    filename = tmp_path / "wrong.wav"
    with wave.open(str(filename), "wb") as stream:
        stream.setparams((1, 2, 8000, 200, "NONE", "not compressed"))
        stream.writeframes(np.zeros(200, dtype="<i2").tobytes())
    with pytest.raises(ValueError, match="mono 16 kHz PCM16"):
        read_pcm16(filename)


def test_released_recording(tmp_path):
    from tokenizers import Tokenizer

    filename = os.environ.get("CK_NEMOTRON_ASR_WAV")
    checkpoint = os.environ.get("CK_NEMOTRON_ASR_CHECKPOINT")
    trace = os.environ.get("CK_NEMOTRON_RNNT_ACOUSTIC_REFERENCE")
    if not filename or not checkpoint or not trace:
        pytest.skip("pinned WAV, released checkpoint and acoustic trace required")
    path = Path(filename)
    assert read_pcm16(path).size > 32000
    runtime = Acoustic(Path(checkpoint), tmp_path)
    tokenizer = Tokenizer.from_file(str(Path(checkpoint) / "tokenizer.json"))
    with np.load(trace, allow_pickle=False) as ref:
        first = None
        for mode in (6, 1, 6):
            acoustic, events = runtime.transcribe(path, mode)
            expected = ref[f"lk{mode}_acoustic"]
            print(f"lookahead {mode}: max abs {np.abs(acoustic - expected).max():.9g}", flush=True)
            np.testing.assert_allclose(acoustic, expected, atol=3e-5, rtol=1e-5)
            np.testing.assert_array_equal(events, ref[f"lk{mode}_events"])
            assert tokenizer.decode(events[events != runtime.decoder.blank].tolist()) == "Hello from CKE"
            if mode == 6:
                if first is None:
                    first = acoustic.copy()
                else:
                    np.testing.assert_array_equal(acoustic, first)


def test_released_recording_after_eviction(tmp_path):
    from tokenizers import Tokenizer

    filename = os.environ.get("CK_NEMOTRON_ASR_EVICTION_WAV")
    checkpoint = os.environ.get("CK_NEMOTRON_ASR_CHECKPOINT")
    trace = os.environ.get("CK_NEMOTRON_ASR_EVICTION_REFERENCE")
    if not filename or not checkpoint or not trace:
        pytest.skip("released WAV and acoustic trace with cache eviction required")
    runtime = Acoustic(Path(checkpoint), tmp_path)
    tokenizer = Tokenizer.from_file(str(Path(checkpoint) / "tokenizer.json"))
    acoustic, events = runtime.transcribe(Path(filename), 6)
    assert len(acoustic) == 84
    with np.load(trace, allow_pickle=False) as ref:
        expected = ref["lk6_acoustic"]
        print(f"eviction max abs {np.abs(acoustic - expected).max():.9g}", flush=True)
        np.testing.assert_allclose(acoustic, expected, atol=3e-5, rtol=1e-5)
        np.testing.assert_array_equal(events, ref["lk6_events"])
    assert tokenizer.decode(events[events != runtime.decoder.blank].tolist()) == (
        "Hello from CKE. Hello from CKE, hello from CKE"
    )


def test_centered_stft_and_log_mel_boundaries(tmp_path):
    """Read the unmasked last frame from the generated graph before applying the optional tail mask."""
    import json
    from version.v8.scripts.build_nemotron_asr_waveform_frontend import build_frontend
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    graph, config = build_frontend(640)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, {}, {}, source_config=config)
    calls = json.loads((tmp_path / "call.json").read_text())["operations"]
    functions = {call["template_op_id"]: call["function"] for call in calls}
    assert functions["stft"] == "audio_stft_power_centered_window_f32"
    assert functions["log_mel"] == "audio_log_mel_time_major_f32"

    # An impulse at either boundary and a final silent replay catch padding
    # errors and stale scratch. Evaluate the direct FP32 path against FP64 FFT.
    for position in (0, 319, 639, None):
        pcm = np.zeros(640, dtype=np.float32)
        if position is not None:
            pcm[position] = 0.5
        view("pcm")[:] = pcm
        assert run(arena, len(arena)) == 0
        emphasized = pcm.astype(np.float64)
        emphasized[1:] -= 0.97 * pcm[:-1].astype(np.float64)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(emphasized, 200), 400)[::160]
        power = np.abs(np.fft.rfft(windows * np.hanning(400), n=512)) ** 2
        np.testing.assert_allclose(view("power"), power, rtol=1e-5, atol=1e-6)
        # Isolate log-mel arithmetic using the actual stored power and filters.
        # test_native_pcm_frontend independently reconstructs the Slaney bank.
        mel = view("power").astype(np.float64) @ view("mel_filters").T
        np.testing.assert_allclose(view("output"), np.log(mel + 2 ** -24), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("samples", [160, 1003])
def test_generated_centered_tail(tmp_path, samples):
    from version.v8.scripts.build_nemotron_asr_waveform_frontend import build_frontend
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    graph, config = build_frontend(samples, mask_final=True)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, {}, {}, source_config=config)
    view("pcm")[:] = 0
    view("output")[:] = np.nan
    assert run(arena, len(arena)) == 0
    output = view("output")
    np.testing.assert_allclose(output[:-1], np.log(2.0 ** -24), atol=2e-6)
    assert not output[-1].view(np.uint32).any()


@pytest.mark.skipif(not os.getenv("CK_WORKER_RNNT") or not os.getenv("CK_RNNT_REFERENCE"),
                    reason="provision a compiled RNNT package and independent harness output")
def test_native_event_stream():
    import ctypes as c
    import json

    model = Path(os.environ["CK_WORKER_RNNT"]) / "model"
    ref = json.loads(Path(os.environ["CK_RNNT_REFERENCE"]).read_text())
    wav = (Path(__file__).resolve().parents[1] /
           "version/v8/test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav").read_bytes()
    lib = c.CDLL(str(model / "libmodel.so"))
    lib.ck_model_audio_transcription_output_capacity.argtypes = [c.c_char_p, c.c_size_t]
    lib.ck_model_audio_transcription_workspace_bytes.argtypes = [c.c_char_p, c.c_size_t, c.c_int]
    lib.ck_model_transcribe_audio_wav.argtypes = [
        c.c_char_p, c.c_size_t, c.POINTER(c.c_int32), c.POINTER(c.c_int32), c.c_int,
        c.POINTER(c.c_int), c.c_void_p, c.c_size_t,
    ]
    assert lib.ck_model_init_with_manifest(os.fsencode(model / "weights.bump"),
                                           os.fsencode(model / "weights_manifest.map")) == 0
    try:
        assert lib.ck_model_audio_transcription_output_capacity(wav, 20) == 0
        cap = lib.ck_model_audio_transcription_output_capacity(wav, len(wav))
        assert cap > 0
        workspace = lib.ck_model_audio_transcription_workspace_bytes
        workspace.restype = c.c_size_t
        size = workspace(wav, len(wav), cap)
        assert 0 < size < 2**31
        events, scratch = (c.c_int32 * cap)(), (c.c_int32 * cap)()
        count = c.c_int()
        work = c.create_string_buffer(size)
        args = wav, len(wav), events, scratch, cap, c.byref(count), work
        assert lib.ck_model_transcribe_audio_wav(*args, size-1) != 0
        assert lib.ck_model_transcribe_audio_wav(*args, size) == 0
        assert events[:count.value] == ref["events"]
        blank = lib.ck_model_audio_blank_token_id()
        ids = [v for v in events[:count.value] if v != blank]
        assert ids == ref["tokens"]
        text = c.create_string_buffer(4096)
        assert lib.ck_model_decode_tokens((c.c_int32 * len(ids))(*ids), len(ids), text, len(text)) > 0
        assert text.value.decode() == ref["text"]
    finally:
        lib.ck_model_free()
