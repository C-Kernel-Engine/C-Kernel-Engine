"""Run the provisioned release suite. Missing models, codecs or skipped cases fail."""
import os
import unittest
from tests.test_v8_compiled_worker import WorkerTests, RetirementTests, SEQUENCE_CASES, required_speech_releases

if __name__ == "__main__":
    os.environ["CK_TRACE_SPEECH"] = "1"
    required = ("CK_TZF3_ARCHIVE", "CK_WORKER_ASR_PAIR", "CK_WORKER_TTS_PACKAGE", "CK_WORKER_ASR_G711", "CK_WORKER_ASR_MP3")
    required += tuple(sorted(set(SEQUENCE_CASES.values())))
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise SystemExit("Missing speech fixtures: " + ", ".join(missing))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RetirementTests)
    workers = [WorkerTests("test_" + name) for name in ("window", "window_g711", "window_mp3", "asr", "tts", "g711", "mp3")]
    workers.extend(WorkerTests(name) for name in SEQUENCE_CASES)
    suite.addTests(workers)
    expected = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun != expected:
        raise SystemExit("Speech release certification incomplete")
    observed = {case.release_identity for case in workers}
    expected_releases = required_speech_releases()
    if observed != expected_releases or len(observed) != len(workers):
        raise SystemExit(f"Missing or unexpected speech releases: {sorted(expected_releases ^ observed)}")
    for circuit, adapter in sorted(observed):
        print(f"Certified {circuit} ({adapter or 'default'})")
