"""Capra action interpretation and opt-in generated checkpoint replay."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from version.v8.scripts.certify_capra_navigation_v8 import history_indices, parse_navigation


@pytest.mark.parametrize(
    "text, normalized, expected",
    [
        ("450 625 181", True, {"kind": "waypoint", "u": 324, "v": 400, "yaw_left_degrees": -179}),
        ("135 200 15", False, {"kind": "waypoint", "u": 135, "v": 200, "yaw_left_degrees": 15}),
        ("←←↑ STOP", True, {"kind": "turn", "steps": ["←", "←", "↑"]}),
        ("stop", True, {"kind": "stop"}),
        ("450 625", True, {"kind": "invalid"}),
    ],
)
def test_publisher_navigation_output_contract(text, normalized, expected):
    assert parse_navigation(text, coord_norm=normalized) == expected


@pytest.mark.parametrize(("count", "expected"), [
    (0, []),
    (1, [0]),
    (3, [0, 1, 2]),
    (16, [0, 2, 4, 6, 8, 10, 12, 15]),
])
def test_history_sampling(count, expected):
    assert history_indices(count) == expected


def test_pinned_capra_navigation(tmp_path):
    checkpoint = os.environ.get("CK_CAPRA_CHECKPOINT")
    encoder = os.environ.get("CK_CAPRA_ENCODER")
    decoder = os.environ.get("CK_CAPRA_DECODER")
    frame = os.environ.get("CK_CAPRA_FRAME")
    if not all((checkpoint, encoder, decoder, frame)):
        pytest.skip("provide CK_CAPRA_CHECKPOINT, CK_CAPRA_ENCODER, CK_CAPRA_DECODER and CK_CAPRA_FRAME")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    checkpoint = Path(checkpoint)
    pinned = {
        "model-00001-of-00003.safetensors": "a64aa5307921eb21a083abf5f885f51ab81c2351a924be19ec45aa095ed7bb66",
        "model-00002-of-00003.safetensors": "632acc8f4beb7c0a3ef1e71959689b105af7dfd0e5fefee02cef8b17f0688fd7",
        "model-00003-of-00003.safetensors": "d38476d907cce26f15c0cea1ed14ad53202f99c2458b2f1848547f0e575a19c9",
        "config.json": "ecc848ba529b15fa2ccc69d7034e96d90ccd8032e03466edab09d4e4af4733ec",
        "chat_template.jinja": "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",
    }
    for name, digest in pinned.items():
        with (checkpoint / name).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == digest, name
    assert hashlib.sha256(Path(frame).read_bytes()).hexdigest() == (
        "0669a6b7ce7380e7007dff8640a0faf63b6686d7823c7f79701275e3efee9d50"
    )
    root = Path(__file__).resolve().parents[1]
    report = tmp_path / "report.json"
    command = [
        sys.executable, str(root / "version/v8/scripts/certify_capra_navigation_v8.py"),
        "--encoder", encoder, "--decoder", decoder,
        "--frame", frame, "--goal", "the open path ahead", "--output", str(report),
    ]

    def replay(input_dir, *flags):
        trial = subprocess.run(
            [*command, "--checkpoint", str(input_dir), *flags],
            capture_output=True, text=True, timeout=180,
        )
        assert trial.returncode == 0, trial.stdout + trial.stderr
        return json.loads(report.read_text())

    result = replay(checkpoint)
    assert result["exact_generation"]
    assert result["prefill_pass"]
    assert result["cke"]["stop_token"] == 151645
    assert result["cke"]["action"] == {"kind": "waypoint", "u": 427, "v": 403, "yaw_left_degrees": -15}

    processor = tmp_path / "processor"
    processor.mkdir()
    for asset in checkpoint.iterdir():
        if asset.is_file() and ".safetensors" not in asset.name:
            (processor / asset.name).symlink_to(asset.resolve())
    assert replay(processor, "--native-only")["cke"] == result["cke"]


def test_pinned_capra_navigation_history(tmp_path):
    checkpoint = os.environ.get("CK_CAPRA_CHECKPOINT")
    encoder = os.environ.get("CK_CAPRA_ENCODER")
    decoder = os.environ.get("CK_CAPRA_DECODER")
    history_encoder = os.environ.get("CK_CAPRA_HISTORY_ENCODER")
    frame = os.environ.get("CK_CAPRA_FRAME")
    if not all((checkpoint, encoder, decoder, frame, history_encoder)):
        pytest.skip("set the Capra replay assets plus CK_CAPRA_HISTORY_ENCODER")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    directory = Path(frame).parent
    image_hashes = {
        "00032.png": "94291a5087ab371744ab1b46da98224d5d66531fd7b7c2fe0e16d5c560490d92",
        "00092.png": "0669a6b7ce7380e7007dff8640a0faf63b6686d7823c7f79701275e3efee9d50",
        "00137.png": "3c6b7c5a16802d926c755e06bb6797e9536d0d37e14f63c0f8c05b1fcd528b04",
    }
    for name, digest in image_hashes.items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
    script = Path(__file__).resolve().parents[1] / "version/v8/scripts/certify_capra_navigation_v8.py"
    out = tmp_path / "history.json"
    trial = subprocess.run([
        sys.executable, str(script),
        "--checkpoint", checkpoint, "--encoder", encoder, "--decoder", decoder,
        "--history-encoder", history_encoder, "--frame", str(directory / "00137.png"),
        "--history", str(directory / "00032.png"), str(directory / "00092.png"),
        "--goal", "the open path ahead", "--output", str(out),
    ], capture_output=True, text=True, timeout=180)
    assert trial.returncode == 0, trial.stdout + trial.stderr
    report = json.loads(out.read_text())
    assert report["visual_spans"] == [[94, 8, 8], [161, 8, 8], [233, 16, 16]]
    assert report["exact_generation"] and report["prefill_pass"]
    assert report["cke"]["action"] == {"kind": "waypoint", "u": 359, "v": 403, "yaw_left_degrees": 0}


    from version.v8.scripts import run_multimodal_bridge_v8 as bridge

    runtime = bridge._load_prebuilt_decoder_runtime(Path(decoder), required_context=512)
    lib = bridge._load_decoder_lib(runtime["so_path"], engine_so=runtime["engine_so"])
    assert lib.ck_model_init_with_manifest(
        os.fsencode(runtime["weights_bump"]), os.fsencode(runtime["manifest_map"]),
    ) == 0
    try:
        token_ids = (ctypes.c_int32 * 8)()
        visual_rows = (ctypes.c_float * (2 * 10240))()
        overlap = (ctypes.c_int32 * 6)(1, 1, 1, 1, 1, 1)
        disjoint = (ctypes.c_int32 * 6)(1, 1, 1, 4, 1, 1)
        assert lib.ck_model_forward_visual_spans(
            token_ids, 8, visual_rows, 2, 10240, overlap, 2, None,
        ) == -3
        assert lib.ck_model_forward_visual_spans(
            token_ids, 8, visual_rows, 1, 10240, disjoint, 2, None,
        ) == -4
        logits = (ctypes.c_float * lib.ck_model_get_vocab_size())()
        assert lib.ck_model_forward_visual_spans(
            token_ids, 8, visual_rows, 2, 10240, disjoint, 2, logits,
        ) == 0
    finally:
        lib.ck_model_free()
