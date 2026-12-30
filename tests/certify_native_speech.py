"""Run the provisioned release suite. Missing models, codecs or skipped cases fail."""
import os
import unittest
from tests.test_v8_compiled_worker import WorkerTests, RetirementTests

if __name__ == "__main__":
    os.environ["CK_TRACE_SPEECH"] = "1"
    required = ("CK_WORKER_ASR_PAIR", "CK_WORKER_TTS_PACKAGE", "CK_WORKER_ASR_G711", "CK_WORKER_ASR_MP3")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise SystemExit("Missing speech fixtures: " + ", ".join(missing))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RetirementTests)
    suite.addTests(WorkerTests("test_" + name) for name in ("asr", "tts", "g711", "mp3"))
    expected = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun != expected:
        raise SystemExit("Speech release certification incomplete")
