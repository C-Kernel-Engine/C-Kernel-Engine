"""PyTorch comparison of the generated FP32 RNNT scoring graph."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_nemotron_asr_rnnt_joint import build_circuit
from version.v8.scripts.capture_nemotron_asr_streaming_reference import CHECKPOINT, MODEL_SHA256, digest
from version.v8.scripts.compile_checked_bundle_v8 import compile_declared_f32_graph


def check_generated(tmp_path, weights, acoustic, prediction, expected, *, atol, rtol=0):
    rows, encoder_width = acoustic.shape
    _, joint_width = prediction.shape
    vocab = expected.shape[1]
    graph, config = build_circuit(
        rows, encoder_width=encoder_width, joint_width=joint_width, vocab=vocab,
    )
    run, arena, view, _ = compile_declared_f32_graph(tmp_path, graph, weights, source_config=config)
    view("acoustic")[:] = acoustic
    view("prediction")[:] = prediction
    assert run(arena, len(arena)) == 0
    scores = view("scores")
    print(f"max RNNT logit error: {np.max(np.abs(scores - expected)):.8g}")
    # The checked projections accumulate in FP64 and publish FP32 between
    # operations. PyTorch's FP32 GEMM uses a different reduction.
    projected = (acoustic.astype(np.float64) @ weights["encoder_projector.weight"].T
                 + weights["encoder_projector.bias"]).astype(np.float32)
    activated = np.maximum(projected + prediction, 0)
    fp64_scores = (activated.astype(np.float64) @ weights["joint.head.weight"].T
                   + weights["joint.head.bias"]).astype(np.float32)
    np.testing.assert_array_equal(view("projected"), projected)
    np.testing.assert_array_equal(view("activated"), activated)
    np.testing.assert_array_equal(scores, fp64_scores)
    np.testing.assert_allclose(scores, expected, atol=atol, rtol=rtol)
    np.testing.assert_array_equal(scores.argmax(1), expected.argmax(1))
    assert view("selected", np.int32)[0] == expected[-1].argmax()
    saved = scores.copy()
    view("prediction")[0, 1] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(scores, saved)
    view("acoustic")[:] = acoustic[::-1]
    view("prediction")[:] = prediction[::-1]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(scores, saved[::-1])


def test_synthetic_rnnt_joint(tmp_path):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2187)
    weights = {
        "encoder_projector.weight": rng.standard_normal((5, 7), dtype=np.float32),
        "encoder_projector.bias": rng.standard_normal(5, dtype=np.float32),
        "joint.head.weight": rng.standard_normal((6, 5), dtype=np.float32),
        "joint.head.bias": rng.standard_normal(6, dtype=np.float32),
    }
    x, y = (rng.standard_normal(shape, dtype=np.float32) for shape in ((3, 7), (3, 5)))
    w = {name: torch.from_numpy(value) for name, value in weights.items()}
    linear = torch.nn.functional.linear
    z = linear(torch.from_numpy(x), w["encoder_projector.weight"], w["encoder_projector.bias"])
    expected = linear((z + torch.from_numpy(y)).relu(), w["joint.head.weight"], w["joint.head.bias"])
    check_generated(tmp_path, weights, x, y, expected.numpy(), atol=1e-5)


def test_released_rnnt_joint(tmp_path):
    path = os.environ.get("CK_NEMOTRON_ASR_RNNT_REFERENCE")
    if not path:
        pytest.skip("set CK_NEMOTRON_ASR_RNNT_REFERENCE to a pinned publisher capture")
    data = Path(path) / "joint.npz"
    report = json.loads((Path(path) / "report.json").read_text())
    assert digest(data) == report["joint_sha256"]
    assert report["checkpoint"] == CHECKPOINT
    assert report["model_sha256"] == MODEL_SHA256
    with np.load(data, allow_pickle=False) as content:
        weights = {name: content[name] for name in (
            "encoder_projector.weight", "encoder_projector.bias", "joint.head.weight", "joint.head.bias",
        )}
        check_generated(tmp_path, weights, content["acoustic"], content["prediction"],
                        content["scores"], atol=3e-5, rtol=4e-7)


def test_joint_readout_is_required_by_composition():
    from version.v8.scripts.compile_rnnt_worker_v8 import CIRCUIT, validate_contracts

    graph, _ = build_circuit(1)
    doc = json.loads(CIRCUIT.read_text())
    rule = doc["required_numerical_contracts"]["argmax_last_row_checked"]
    contract = dict(doc, required_numerical_contracts={"argmax_last_row_checked": rule})
    validate_contracts({"joint": graph}, contract)
    contract["required_numerical_contracts"]["unused"] = rule
    with pytest.raises(ValueError, match="unused numerical"):
        validate_contracts({"joint": graph}, contract)
    graph["block_types"]["block"]["body"]["ops"].pop()
    with pytest.raises(ValueError, match="joint circuit drift"):
        validate_contracts({"joint": graph}, contract)


def test_worker_wav_bindings():
    from version.v8.scripts.compile_rnnt_worker_v8 import CIRCUIT, wav_bindings

    frontend = json.loads(CIRCUIT.read_text())["contract"]["audio_frontend"]
    bindings = wav_bindings(frontend)
    for slot in ("wav_parser", "wav_decoder"):
        assert bindings[slot]["function"] == frontend[slot]
        assert bindings[slot]["sources"]
        with pytest.raises(ValueError, match=slot):
            wav_bindings({**frontend, slot: "unknown"})
    with pytest.raises(ValueError, match="wav_decoder"):
        wav_bindings({**frontend, "wav_decoder": frontend["wav_parser"]})


def test_worker_stages_preserve_frontend_and_chunk_boundaries():
    from version.v8.scripts.build_rnnt_stages_v8 import build_chunk, build_frontend_stage
    from version.v8.scripts.build_nemotron_asr_waveform_frontend import build_frontend

    def operations(graph):
        return graph["block_types"]["block"]["body"]["ops"]

    whole, config = build_frontend(640)
    emphasis, first = build_frontend_stage(640, "emphasis")
    features, second = build_frontend_stage(640, "features")
    assert first == second == config
    assert set(emphasis["activation_buffers"]) == {"pcm", "preemphasized"}
    assert set(features["activation_buffers"]) == set(whole["activation_buffers"]) - {"pcm"}
    stft = next(op for op in operations(whole) if op["id"] == "stft")
    stft["graph_slots"]["inputs"]["samples"] = "external:preemphasized"
    assert operations(emphasis) + operations(features) == operations(whole)
    with pytest.raises(ValueError, match="unknown RNNT"):
        build_frontend_stage(640, "unknown")
    for past in (0, 7, 70):
        graph, _, _ = build_chunk(7, past)
        for field in ("activation_buffers", "activation_bindings"):
            assert list(graph[field])[:2] == ["ranges", "relative_input"]
        assert graph["native_entry"]["function"] == f"ck_nemotron_asr_acoustic_{past}"
