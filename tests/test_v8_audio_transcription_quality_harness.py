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
                "transcript": "one two three",
                "timing": {"audio_seconds": 2.0, "wall_seconds": 1.0},
            }), encoding="utf-8")
            parakeet = root / "parakeet.json"
            parakeet.write_text(json.dumps({
                "schema": "cke.parakeet.long_audio",
                "status": "PASS",
                "transcript": "one two",
                "total_elapsed_seconds": 4.0,
                "real_time_factor": 2.0,
            }), encoding="utf-8")
            report = quality.compare(reference, [
                f"cohere={cohere}", f"parakeet={parakeet}",
            ])
            self.assertEqual(report["status"], "pass")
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


if __name__ == "__main__":
    unittest.main()
