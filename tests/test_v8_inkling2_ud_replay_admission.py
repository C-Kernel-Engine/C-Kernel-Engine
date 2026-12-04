"""Asset-free rejection controls for the pinned low-bit replay entry."""

import sys

import pytest

from version.v8.scripts import replay_inkling2_text_loop_v8 as replay


def test_ud_replay_rejects_a_config_before_creating_artifacts(tmp_path, monkeypatch, capsys):
    invalid = tmp_path / "config.json"
    invalid.write_text("{}")
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        "replay", "--weight-format", "ud_q3_k_xl", "--gguf", str(tmp_path / "not-opened.gguf"),
        "--config", str(invalid), "--tokens-file", str(tmp_path / "not-opened.ids"), "--output", str(output),
    ])
    with pytest.raises(SystemExit) as error:
        replay.main()
    assert error.value.code == 2
    assert "requires the pinned publisher config" in capsys.readouterr().err
    assert not output.exists()


def test_ud_replay_rejects_incompatible_expert_override(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "replay", "--weight-format", "ud_q3_k_xl", "--q8-k-expert-hidden",
        "--gguf", str(tmp_path / "not-opened.gguf"), "--config", str(tmp_path / "not-opened.json"),
        "--tokens-file", str(tmp_path / "not-opened.ids"), "--output", str(tmp_path / "output"),
    ])
    with pytest.raises(SystemExit) as error:
        replay.main()
    assert error.value.code == 2
    assert "selects its own typed expert and activation providers" in capsys.readouterr().err
