"""Evidence classifications for the control-plane release probe."""
import json
import sys

import pytest

from version.v8.tools import asr_gate_v8 as gate


def test_discovery_and_preflight(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["asr-gate", str(tmp_path)])
    assert gate.main() == 2
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"
    payload = dict(schema="cke.native.worker.v1", circuit="example", target=gate.platform.machine(),
                   host_system_libraries=[], reports=["report.html"],
                   sha256={"inspection/circuit.json": "a", "report.html": "b"},
                   http=dict(schema="cke.asr.capabilities.v1", post="/asr", max_bytes=100, loopback=True))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    assert gate.main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "DISCOVERED"
    sys.argv.append("--run")
    assert gate.main() == 2
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"
    (tmp_path / "SHA256SUMS").write_text("untrusted")
    sys.argv.extend(["--trusted-sha256", "0"*64, "--phrase", "hello",
                     "--wav", str(manifest), "--mp3", str(manifest), "--g711", str(manifest)])
    assert gate.main() == 1
    error = json.loads(capsys.readouterr().out)
    assert error["status"] == "FAIL" and "digest mismatch" in error["error"]


def test_parity_rejects_partial_replies_and_state_drift():
    data = {"text": "A portrait", "token_ids": [1], "frames": [4]}
    cli = json.dumps(data) + "\n"
    reply = dict(data, complete=True)
    gate.compare(reply, cli, cli * 2, "portrait")
    for change in (dict(complete=False), dict(text="wrong"), dict(frames=[5]), dict(token_ids=[])):
        with pytest.raises(ValueError):
            gate.compare(dict(reply, **change), cli, cli * 2, "portrait")
    with pytest.raises(ValueError):
        gate.compare(reply, cli, cli, "portrait")
    with pytest.raises(ValueError):
        gate.compare(reply, cli, cli * 2, "other")
