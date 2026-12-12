"""Verify native speaker fusion independently of the ASR and diarization stacks."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.nemotron35_pee_fusion_v8 import build_fusion, read_fusion


def layernorm(x, weight, bias):
    centered = x.astype(np.float64) - x.mean(axis=1, keepdims=True, dtype=np.float64)
    return centered / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-5) * weight + bias


def check_fusion(tmp_path, geometry, weights, states, probs, *, f16_projection_input=False):
    graph = build_fusion(len(states), *geometry, f16_projection_input=f16_projection_input)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph.circuit, weights, graph.weights)
    view("input")[:] = states
    view("speaker_probs")[:] = probs
    assert run(arena, len(arena)) == 0
    binary = (probs > np.float32(geometry[-1])).astype(np.float32)

    def normalize(x, branch):
        return layernorm(x, weights[f"fusion.{branch}_norm.weight"], weights[f"fusion.{branch}_norm.bias"])
    normalized = normalize(binary, "diar")
    speaker = normalized @ weights["fusion.diar_kernel"].T
    fused = normalize(states, "asr") + speaker
    np.testing.assert_array_equal(view("activity"), binary)
    np.testing.assert_allclose(view("diar_norm"), normalized, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(view("fused"), fused, atol=2e-5, rtol=2e-5)
    if f16_projection_input:
        fused = view("fused").astype(np.float16).astype(np.float64)
        np.testing.assert_array_equal(view("rounded"), fused)
    prefix = fused @ weights["fusion.proj.weight"].T + weights["fusion.proj.bias"]
    np.testing.assert_allclose(view("audio_prefix"), prefix, atol=2e-5, rtol=2e-5)
    output = view("audio_prefix").copy()
    view("speaker_probs")[0, -1] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("activity"), binary)
    np.testing.assert_array_equal(view("audio_prefix"), output)
    view("speaker_probs")[:] = probs
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("audio_prefix"), output)
    return output


def test_generated_pee_fusion(tmp_path):
    geometry = (5, 3, 4, 0.5)
    graph = build_fusion(2, *geometry)
    rng = np.random.default_rng(19)
    weights = {key: rng.normal(0.1, 0.3, shape).astype(np.float32)
               for key, (shape, _) in graph.weights.items()}
    states = np.array([[0, 3, 0, 1, 2], [0, 0, 4, -1, -1]], dtype=np.float32)
    threshold = np.float32(geometry[-1])
    probs = np.array([[np.nextafter(threshold, np.float32(0)), threshold,
                       np.nextafter(threshold, np.float32(1))], [1, 1, 0]], dtype=np.float32)
    actual = check_fusion(tmp_path, geometry, weights, states, probs, f16_projection_input=True)
    assert np.max(np.abs(actual[0] - actual[1])) > 0.1


def test_released_pee_fusion(tmp_path):
    captured = os.environ.get("CK_NEMOTRON35_PEE_RAW_MEL")
    if not captured:
        pytest.skip("released encoder and PEE capture are not configured")
    root = Path(captured)
    encoder = root / "encoder.gguf"
    with encoder.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "98b97e3b591a268229762fed39b7cbb26a322aa89a15f0bbee49d340bbdf6fe1"
        )
    geometry, weights, round_input = read_fusion(encoder)
    assert geometry == (1280, 8, 2688, 0.5)
    assert round_input
    def capture(name, width, sha):
        raw = (root / "pee-oracle-public-wav" / f"{name}.f32").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha
        return np.frombuffer(raw, dtype="<f4").reshape(93, width)

    states = capture("asr-states", geometry[0], "9952d83f667d7775cc2c5e5c2934dd4d8002b9149cc8ff3622dbda11af650699")
    probs = capture("speaker-probs", geometry[1], "7f7f818c639fe2d61114eee36342665f75761fd80c8b343b83dd739915ea867e")
    oracle = capture("audio-prefix", geometry[2], "33df577aca4559233991498314c94222ae904ea0de3a1671538d175d1f7ec1cf")
    actual = check_fusion(tmp_path, geometry, weights, states, probs, f16_projection_input=round_input)
    assert actual.shape == oracle.shape == (93, 2688)
    assert np.isfinite(oracle).all()
    error = (actual - oracle).astype(np.float64)
    print(f"pinned GGML prefix max={np.max(np.abs(error)):.9g}, "
          f"RMSE={np.sqrt(np.mean(error**2)):.9g} (diagnostic, no GGML threshold)")
