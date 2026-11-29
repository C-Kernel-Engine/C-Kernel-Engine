import os
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np
from version.v8.tts.prepare_qwen3_tts_speaker import read_reference, save_speaker


class SpeakerInputTest(unittest.TestCase):
    def test_decode_and_reject_bad_references(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "ref.wav")
            tone = np.resize(np.array([0, 32767, -32768], dtype="<i2"), 24000)
            cases = [
                ("mono", tone, 24000, 1, True),
                ("rate", tone, 48000, 1, False),
                ("stereo", tone, 24000, 2, False),
                ("constant", np.ones(24000), 24000, 1, False),
                ("empty", [], 24000, 1, False),
                ("short", tone[:12], 24000, 1, False),
                ("long", np.resize(tone, 30 * 24000 + 1), 24000, 1, False),
            ]
            for name, samples, rate, channels, valid in cases:
                with self.subTest(case=name):
                    with wave.open(str(path), "wb") as out:
                        out.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
                        out.writeframes(np.asarray(samples, dtype="<i2").tobytes())
                    if valid:
                        data, sr = read_reference(path)
                        self.assertEqual(sr, rate)
                        np.testing.assert_array_equal(data, tone.astype(np.float32) / 32768)
                        path.write_bytes(path.read_bytes()[:-1])
                    with self.assertRaises(ValueError):
                        read_reference(path)

    def test_invalid_embedding_preserves_previous_private_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "speaker.npy")
            vector = np.arange(1024, dtype="f4")
            save_speaker(path, vector)
            with self.assertRaises(ValueError):
                save_speaker(path, vector[:31])
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), vector)
            self.assertEqual(os.stat(path).st_mode & 0o077, 0)


    @unittest.skipUnless(all(os.getenv(key) for key in (
        "CKE_QWEN3_TTS_BASE_DIR", "CKE_QWEN3_TTS_REFERENCE_WAV", "CKE_QWEN3_TTS_EXPECTED_WAV_SHA256"
    )), "local reference, pinned weights and an accepted waveform digest required")
    def test_reference_reproduces_accepted_motor_sentence(self):
        import hashlib
        import subprocess
        import sys

        scripts = Path(__file__).resolve().parents[1] / "version/v8/tts"
        model = os.environ["CKE_QWEN3_TTS_BASE_DIR"]
        with tempfile.TemporaryDirectory() as temp:
            vector = Path(temp, "speaker.npy")
            audio = Path(temp, "motor.wav")
            subprocess.run([sys.executable, str(scripts / "prepare_qwen3_tts_speaker.py"),
                            "--model-dir", model, "--reference-wav",
                            os.environ["CKE_QWEN3_TTS_REFERENCE_WAV"], "--output", str(vector)], check=True)
            subprocess.run([sys.executable, str(scripts / "qwen3_tts_pinned_session.py"),
                            "--runtime-prompts", "--model-dir", model, "--speaker-vector", str(vector),
                            "--text", "Follow the current through the motor.", "--output", str(audio)],
                           check=True)
            self.assertEqual(hashlib.sha256(audio.read_bytes()).hexdigest(),
                             os.environ["CKE_QWEN3_TTS_EXPECTED_WAV_SHA256"])
