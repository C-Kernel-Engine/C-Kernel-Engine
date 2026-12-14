"""Guards for controlled text changes and optional released DROID replay."""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.benchmark_cosmos_physics import compare, encode, experiment


def test_factorial_comparison():
    shared = np.zeros(1, dtype=np.float32)
    order = []

    def call(p, n):
        order.append((p, n))
        shared[0] = p + 2 * n
        return shared, 0.25

    report = compare(call, 2)
    assert [r["rms_change"] for r in report.values()] == [0, 1, 2, 3]
    assert order[4:] == order[:4][::-1]
    assert report["both"]["median_s"] == 0.25


def test_bad_runs_and_nondeterminism():
    with pytest.raises(ValueError):
        compare(None, 0)
    with pytest.raises(ValueError, match="nonfinite"):
        compare(lambda *_: (np.array([np.nan]), 0), 1)
    values = iter(range(8))
    with pytest.raises(AssertionError):
        compare(lambda *_: (np.array([next(values)]), 0), 2)


def test_reject_unmatched_or_identical_text():
    class Tokenizer:
        def token_to_id(self, text):
            return 0

        def encode(self, text, add_special_tokens):
            self.ids = list(text.encode())
            return self

    for pair in (("a", "aa"), ("a", "a")):
        with pytest.raises(ValueError, match="distinct"):
            encode(Tokenizer(), pair)


def test_checkpoint_conditioning(tmp_path):
    path = os.getenv("CK_COSMOS_PHYSICS_DIR")
    if not path:
        pytest.skip("set CK_COSMOS_PHYSICS_DIR for pinned tokenizer and DROID tensors")
    result = experiment(Path(path), tmp_path, 1, 2, "portable")
    assert len({v["sha256"] for v in result["results"].values()}) == 4
