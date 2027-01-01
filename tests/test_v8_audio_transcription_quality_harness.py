import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "version" / "v8" / "scripts" / "compare_audio_transcription_quality_v8.py"
SPEC = importlib.util.spec_from_file_location("audio_quality", SCRIPT)
assert SPEC and SPEC.loader
quality = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(quality)


class AudioTranscriptionQualityHarnessTest(unittest.TestCase):
    def test_compares_generated_cohere_and_legacy_report_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.txt"
            reference.write_text("one two three\n", encoding="utf-8")
            cohere = root / "cohere.json"
            cohere.write_text(json.dumps({
                "schema": "cke.cohere_asr_v2.generated_waveform_e2e.v1",
                "status": "pass",
                "audio": {"sha256": "same-audio"},
                "transcript": "one two three",
                "timing": {"audio_seconds": 2.0, "wall_seconds": 1.0},
            }), encoding="utf-8")
            parakeet = root / "parakeet.json"
            parakeet.write_text(json.dumps({
                "schema": "cke.parakeet.long_audio",
                "status": "PASS",
                "input": {"sha256": "same-audio"},
                "transcript": "one two",
                "total_elapsed_seconds": 4.0,
                "real_time_factor": 2.0,
            }), encoding="utf-8")
            report = quality.compare(reference, [
                f"cohere={cohere}", f"parakeet={parakeet}",
            ], audio_sha256="same-audio")
            self.assertEqual(report["status"], "pass")
            with self.assertRaisesRegex(ValueError, "mismatched audio SHA-256"):
                quality.compare(reference, [f"cohere={cohere}"], audio_sha256="different")
            self.assertEqual(report["candidates"][0]["quality"]["word_error_rate"], 0)
            self.assertAlmostEqual(
                report["candidates"][1]["quality"]["word_error_rate"], 1 / 3
            )
            self.assertEqual(
                report["candidates"][0]["performance"]["real_time_factor"], 0.5
            )

    def test_rejects_empty_or_nonpassing_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.txt"
            reference.write_text("hello", encoding="utf-8")
            failed = root / "failed.json"
            failed.write_text(
                json.dumps({"status": "fail", "transcript": "hello"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not passing"):
                quality.compare(reference, [f"failed={failed}"])
            with self.assertRaisesRegex(ValueError, "at least one"):
                quality.compare(reference, [])

    def test_whisper_long_audio_requires_complete_successful_decode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "whisper.json"
            report = {
                "schema": "cke.whisper_e2e", "status": "ok",
                "decoder": {"stop": "segment_complete", "transcript_text": "one two"},
                "timing": {"parent_wall_seconds": 7.0},
                "segments": [{"end_seconds": 14.0}],
            }
            path.write_text(json.dumps(report), encoding="utf-8")
            row = quality.candidate_row("whisper", path, "one two")
            self.assertEqual(row["quality"]["word_errors"], 0)
            self.assertEqual(row["performance"]["wall_seconds"], 7.0)
            self.assertEqual(row["performance"]["real_time_factor"], 0.5)
            report["decoder"]["stop"] = "token_limit"
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not passing"):
                quality.candidate_row("whisper", path, "one two")


class CorpusQualityTest(unittest.TestCase):
    def test_character_policy(self):
        from version.v8.scripts.replay_speech_corpus_v8 import quality as score
        self.assertEqual(score("¡Hola, niño!", "hola nino"),
                         {"word_errors": 1, "words": 2, "char_errors": 1, "characters": 8})
        self.assertEqual(score("one two", "")["word_errors"], 2)
        with self.assertRaises(ValueError):
            score("...", "one")

    def test_stream_rejects_revised_tokens_and_frames(self):
        from unittest.mock import patch
        from io import BytesIO
        from version.v8.scripts import replay_speech_corpus_v8 as corpus
        health = {"service_instance_id": "local",
                  "http": {"pcm_sessions": 2, "pcm_media": "audio/pcm", "post": "/asr"}}
        partial = dict(id="clip", language="en", service_instance_id="local",
                       complete=False, chunk=0, token_ids=[12], frames=[5])
        for change in (dict(token_ids=[1]), dict(frames=[6]), dict(frames=[]),
                       dict(chunk=0), dict(complete=False), dict(service_instance_id="other")):
            final = dict(partial, complete=True, chunk=1)
            final.update(change)
            replies = [BytesIO(json.dumps(x).encode()) for x in (partial, final)]
            with self.subTest(change=change), patch.object(corpus, "urlopen", side_effect=replies):
                with self.assertRaises(ValueError):
                    corpus.recognize("http://localhost", health, "clip", "en", bytes(4), 3)

    def test_reject_changed_pcm_before_inference(self):
        from unittest.mock import patch
        from io import BytesIO
        from version.v8.scripts import replay_speech_corpus_v8 as corpus
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            path.write_text(json.dumps({"id": "one", "language": "en", "pcm": "clip.pcm",
                                         "reference": "hello", "sha256": "0"*64}))
            (path.parent / "clip.pcm").write_bytes(bytes(6))
            health = {"http": {"pcm": {"format": "s16le", "rate": 16000, "channels": 1},
                               "languages": ["en"], "max_bytes": 64, "max_frames": 32}}
            with patch.object(corpus, "urlopen", return_value=BytesIO(json.dumps(health).encode())) as get:
                with self.assertRaisesRegex(ValueError, "digest"):
                    corpus.replay(path, 8110)
                get.assert_called_once()


if __name__ == "__main__":
    unittest.main()
