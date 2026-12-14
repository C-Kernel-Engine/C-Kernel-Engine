"""Explicit checkpoint integration test. Run make test-v8-bienenelfe-tools."""
import json
import os
from pathlib import Path

import pytest

from .api import GreedySession, round_trip


def test_released_generated_c_tool_round_trip(tmp_path):
    location = os.environ.get("CK_BIENENELFE_CHECKPOINT")
    if not location:
        pytest.fail("Set CK_BIENENELFE_CHECKPOINT to the local Bienenelfe-Mini snapshot")
    root = Path(location)
    template = json.loads((root / "tokenizer_config.json").read_text())["chat_template"]
    session = GreedySession(root, tmp_path)
    result = round_trip(session, template)
    assert len(session.turns) == 2
    assert "<tool_call>" in session.turns[0] and "</tool_call>" in session.turns[0]
    assert "17.25" not in session.turns[0]
    assert "17.25" in result["answer"]
    assert "<tool_call>" not in session.turns[1]
