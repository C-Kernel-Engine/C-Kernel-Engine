"""A missing measurement must never count as a model pass."""

import json
import pytest
from version.v8.scripts import bringup_checklist_v8 as checklist


def test_missing_evidence(tmp_path):
    assert checklist.xray(tmp_path, "gemma4", "pytorch", 1024)["status"] == "blocked"
    assert checklist.trace({}, tmp_path)["memory"] == "blocked"
    assert checklist.CONTEXTS == (1024, 2048, 4096, 8192, 10240, 32768, 65536)


@pytest.mark.parametrize("fault", ["model", "tokens", "backend", "length"])
def test_reject_unrelated_capture(tmp_path, fault):
    root = tmp_path / "pytorch" / "2"
    root.mkdir(parents=True)
    subject = {"run": {"model": "gemma4", "phase": "prefill"}, "backend": "cke"}
    oracle = {"run": dict(subject["run"]), "backend": "pytorch"}
    tokens = {"subject": [1, 2], "oracle": [1, 2]}
    if fault == "model":
        oracle["run"]["model"] = "gemma3"
    if fault == "tokens":
        tokens["subject"][0] = 9
    if fault == "backend":
        oracle["backend"] = "cke"
    if fault == "length":
        tokens = {"subject": [1], "oracle": [1]}
    for name, obj in [("profile", {}), ("subject", subject), ("oracle", oracle), ("tokens", tokens)]:
        (root / (name + ".json")).write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="mismatch"):
        checklist.xray(tmp_path, "gemma4", "pytorch", 2)
