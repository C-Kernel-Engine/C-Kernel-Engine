"""Capra action interpretation and opt-in generated checkpoint replay."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from version.v8.scripts.certify_capra_navigation_v8 import parse_navigation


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
    assert result["cke"]["action"] == {"kind": "waypoint", "u": 427, "v": 403, "yaw_left_degrees": -15}

    processor = tmp_path / "processor"
    processor.mkdir()
    for asset in checkpoint.iterdir():
        if asset.is_file() and ".safetensors" not in asset.name:
            (processor / asset.name).symlink_to(asset.resolve())
    assert replay(processor, "--native-only")["cke"] == result["cke"]
