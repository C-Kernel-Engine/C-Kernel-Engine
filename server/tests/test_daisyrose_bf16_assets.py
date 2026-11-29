"""Run pinned dense Qwen acceptance against a configured native endpoint."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(("profile", "variable"), [
    ("daisyrose", "CK_DAISYROSE_BF16_ACCEPTANCE"),
    ("arete", "CK_ARETE_BF16_ACCEPTANCE"),
])
def test_real_served_dense_qwen_bf16(tmp_path, profile, variable):
    configuration = os.environ.get(variable)
    if not configuration:
        pytest.skip(f"{variable} is not configured")
    options = json.loads(Path(configuration).read_text())
    required = {"bundle", "checkpoint", "endpoint", "session-library", "max-abs", "max-rmse"}
    if not required <= options.keys() or options.keys() - (
        required | {"model", "oracle-threads", "oracle-attention"}
    ):
        pytest.fail(f"invalid {profile} acceptance configuration")
    output = tmp_path / "evidence"
    command = [sys.executable, "-m", "server.daisyrose_bf16_acceptance",
               "--checkpoint-profile", profile, "--output-dir", str(output)]
    for key, value in options.items():
        command.extend((f"--{key}", str(value)))
    result = subprocess.run(command, check=False)
    report = json.loads((output / "summary.json").read_text())
    assert result.returncode == 0 and report["status"] == "pass", report
