"""Check native RNNT event order, limits, and released acoustic replay."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_nemotron_asr_predictor import build_circuit
from version.v8.scripts.run_nemotron_rnnt_acoustic import Decoder


def test_greedy_symbol_limit_and_recovery(tmp_path):
    blank, vocab, width, acoustic = 4, 5, 7, 9
    _, _, parameters = build_circuit(width=width, vocab=vocab)
    predictor = {name: np.zeros(shape, dtype=np.float32) for name, (shape, _) in parameters.items()}
    joint = {
        "encoder_projector.weight": np.zeros((width, acoustic), dtype=np.float32),
        "encoder_projector.bias": np.zeros(width, dtype=np.float32),
        "joint.head.weight": np.zeros((vocab, width), dtype=np.float32),
        "joint.head.bias": np.array([0.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    decoder = Decoder(tmp_path, predictor, joint, blank=blank, max_symbols=2)
    frames = np.ones((3, acoustic), dtype=np.float32)
    expected = [blank, 1, 1, 1, 1, 1, 1]
    np.testing.assert_array_equal(decoder.decode(frames), expected)
    frames[-1, 0] = np.nan
    with pytest.raises(RuntimeError, match="rejected input"):
        decoder.decode(frames)
    frames[-1, 0] = 1
    np.testing.assert_array_equal(decoder.decode(frames), expected)


def test_released_acoustic_replay(tmp_path):
    test_data = os.environ.get("CK_NEMOTRON_RNNT_ACOUSTIC_REFERENCE")
    if not test_data:
        pytest.skip("set CK_NEMOTRON_RNNT_ACOUSTIC_REFERENCE to the released encoder capture")
    with Path(test_data).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "5f25aff399c21d84c4b0f59ef344098e746eed613b7456c1fd4d8d850986bf99"
        )
    with np.load(test_data, allow_pickle=False) as data:
        predictor = {name.removeprefix("decoder."): data[name]
                     for name in data.files if name.startswith("decoder.")}
        joint = {name: data[name] for name in data.files if name.startswith(("encoder_projector.", "joint."))}
        decoder = Decoder(tmp_path, predictor, joint)
        for key in ("lk6", "lk1", "lk1_silence", "lk6"):
            observed = decoder.decode(data[key + "_acoustic"])
            print(key, "native events", observed.tolist())
            np.testing.assert_array_equal(observed, data[key + "_events"])
