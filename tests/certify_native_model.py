"""Run one provisioned native deployment gate. Missing fixtures and skips fail."""
import argparse
import os
import unittest


SUITES = {
    "embeddings": ("tests.test_v8_embedding_worker", ("CK_BERT_CHECKPOINT", "CK_EMBEDDING_RELEASE")),
    "text": ("tests.test_v8_native_text_release", ("CK_NATIVE_TEXT_BUNDLE", "CK_NATIVE_TEXT_CIRCUIT")),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=SUITES)
    module, required = SUITES[parser.parse_args().kind]
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        parser.error("missing release inputs " + ", ".join(missing))
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        "tests.test_v8_compiled_worker.RetirementTests", module])
    expected = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun != expected:
        raise SystemExit("Incomplete native model certification")
