"""Exercise the declared frontend through IR lowering, planning and generated C."""
import json
from pathlib import Path
import wave

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_declared_f32_graph

V8 = Path(__file__).resolve().parents[1] / "version/v8"


def reference(pcm):
    # Independent dense mel projection and NumPy real FFT.
    count = (len(pcm) + 80) // 160
    right = (count - 1) * 160 + 400 - 120 - len(pcm)
    padded = np.pad(pcm, (120, right), mode="symmetric")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160]
    centered = frames - frames.cumsum(axis=1)[:, -1:] / 400
    emphasized = centered - 0.97 * np.pad(centered, ((0, 0), (1, 0)), mode="edge")[:, :-1]
    power = abs(np.fft.rfft(emphasized * (np.hanning(400)**0.85).astype(np.float32), n=512))**2
    bins = np.log1p(np.fft.rfftfreq(512, 1 / 16000) / 700)
    edges = np.linspace(np.log1p(20 / 700), np.log1p(7600 / 700), 82)
    triangles = np.maximum(0, 1 - abs(bins[:, None] - edges[1:-1]) / (edges[1] - edges[0]))
    return np.log(np.maximum(power @ triangles, np.finfo(np.float32).eps))


def test_generated_filterbank(tmp_path):
    graph = json.loads((V8 / "circuits/kaldi_fbank_16k_1s.json").read_text())
    call, arena, view, _ = compile_declared_f32_graph(tmp_path, graph, {})
    pcm = view("pcm").reshape(-1)
    output = view("output").reshape(100, 80)
    with wave.open(str(V8 / "test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav")) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        pcm[:] = np.frombuffer(wav.readframes(16000), "<i2") / 32768.0
    assert call(arena, len(arena)) == 0
    np.testing.assert_allclose(output, reference(pcm), atol=1e-4, rtol=0)
    # dkaraush/tinyasr c2e03f26442ab2e4b9e14c3919a85eede2f86d84
    # Fbank::new().frames(&pcm, 0, 100), including both reflected edges.
    np.testing.assert_allclose(output[np.ix_([0, 50, 99], [0, 1, 17, 43, 79])], [
        [-14.745525, -14.556405, -15.942385, -12.066043, -12.212378],
        [-12.612106, -13.890590, -11.465384, -13.672982, -12.273072],
        [-5.494526, -3.989729, -0.047535, -4.661349, -9.270149],
    ], atol=1e-4, rtol=0)
    for value in (0, 0.25):
        pcm.fill(value)
        assert call(arena, len(arena)) == 0
        np.testing.assert_allclose(output, np.log(np.finfo(np.float32).eps), atol=1e-6)
    pcm[0], pcm[-1] = 1, -1
    assert call(arena, len(arena)) == 0
    np.testing.assert_allclose(output, reference(pcm), atol=1e-4, rtol=0)
    saved = output.copy()
    for bad in (np.nan, np.inf, -1.01, 1.01):
        pcm[-1] = bad
        assert call(arena, len(arena)) != 0
        np.testing.assert_array_equal(output, saved)


def test_generated_short_filterbank(tmp_path):
    """Exercise the declared 7,480-sample tail and its asymmetric reflection."""
    graph = json.loads((V8 / "circuits/kaldi_fbank_16k_47.json").read_text())
    call, arena, view, _ = compile_declared_f32_graph(tmp_path, graph, {})
    pcm = view("pcm").reshape(-1)
    assert pcm.size == 7480
    pcm[:] = np.random.default_rng(47).uniform(-0.5, 0.5, pcm.size)
    assert call(arena, len(arena)) == 0
    np.testing.assert_allclose(view("output").reshape(47, 80), reference(pcm), atol=1e-4, rtol=0)
