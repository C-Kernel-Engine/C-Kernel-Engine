"""Native transaction tests with forced mismatches at every prefix."""
from pathlib import Path
import subprocess


def test_native_decode(tmp_path):
    root = Path(__file__).resolve().parents[1]
    exe = tmp_path / "decode"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Iinclude",
                    "src/runtime/checked_mtp_decode.c", "tests/test_mtp_decode.c", "-o", exe],
                   cwd=root, check=True)
    subprocess.run([exe], check=True)


def test_sweep_detects_disagreement(tmp_path, monkeypatch):
    import json
    import pytest
    from tests.sweep_mtp_pair import sweep
    (tmp_path/"SHA256SUMS").write_text("a decode\nb target.bin\nc draft.bin\n")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)

    def run(args, **kwargs):
        return json.dumps(dict(tokens=[int("--batch" in args)], proposed=0, accepted=0,
                               corrections=0, bonuses=0, profile=dict(target_rows=1, target_calls=1,
                               draft_rows=0, prefix_ns=1, target_ns=1, draft_ns=0)))
    monkeypatch.setattr(subprocess, "check_output", run)
    with pytest.raises(ValueError, match="token divergence"):
        list(sweep(tmp_path, [1, 2], [2], [1], 1, 2, 1))
    (tmp_path/"SHA256SUMS").write_text("a decode\n")
    with pytest.raises(ValueError, match="incomplete pair manifest"):
        list(sweep(tmp_path, [1, 2], [2], [1], 1, 2, 1))


def test_pair_manifest_publication(tmp_path, monkeypatch):
    import hashlib
    import pytest
    from version.v8.scripts.build_mtp_pair_v8 import publish_manifest

    digest = hashlib.file_digest
    def inspect(stream, algorithm):
        assert not (tmp_path/"SHA256SUMS").exists()
        return digest(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", inspect)
    for name in ("decode", "target.bin"):
        (tmp_path/name).write_bytes(name.encode())
    with pytest.raises(FileNotFoundError):
        publish_manifest(tmp_path)
    assert not (tmp_path/"SHA256SUMS").exists()
    (tmp_path/"draft.bin").write_bytes(b"draft")
    publish_manifest(tmp_path)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=tmp_path, check=True)
