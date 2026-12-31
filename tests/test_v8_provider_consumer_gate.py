"""Changed-provider coverage must distinguish registration from observed lowering."""
import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from scripts import check_provider_consumers as gate


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    gate.local_includes.cache_clear()
    maps = tmp_path / gate.MAPS
    maps.mkdir(parents=True)
    (tmp_path / "include").mkdir()
    (tmp_path / "include/packing.h").write_text("")
    (tmp_path / "kernel.c").write_text('#include "packing.h"\n')
    for name in ("covered",):
        (maps / f"{name}.json").write_text(json.dumps({"impl": {"sources": ["kernel.c"]}}))
    index = tmp_path / gate.INDEX
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({"tests/test_fixture.py::test_a": ["covered.json"]}))
    for args in (["init", "-q"], ["add", "."], ["-c", "user.email=test@local",
                 "-c", "user.name=test", "commit", "-qm", "base"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    yield tmp_path
    gate.local_includes.cache_clear()


def test_partial_coverage_and_new_map(checkout, monkeypatch, capsys):
    legacy = checkout / gate.MAPS / "legacy.json"
    legacy.write_text('{"impl":{"sources":["kernel.c"]}}')
    (checkout / "include/packing.h").write_text("/* changed packing */")
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    monkeypatch.setattr(sys, "argv", ["check", "--changed-since", "HEAD", "--staged", "--list"])
    with pytest.raises(SystemExit) as failure:
        gate.main()
    assert failure.value.code == 1
    output = capsys.readouterr().out
    assert "No registered generated consumer: version/v8/kernel_maps/legacy.json" in output
    (checkout / "include/packing.h").write_text("")
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    # Even a pre-existing uncovered map blocks a clean diff.
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@local",
                    "commit", "-qm", "legacy"], cwd=checkout, check=True)
    with pytest.raises(SystemExit) as failure:
        gate.main()
    assert failure.value.code == 1
    legacy.unlink()
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    assert gate.main() == 0

    (checkout / gate.MAPS / "new.json").write_text('{"impl":{"sources":["kernel.c"]}}')
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    with pytest.raises(SystemExit) as failure:
        gate.main()
    assert failure.value.code == 1


def test_loaded_maps_required_for_each_passing_consumer(checkout, monkeypatch):
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(sys, "argv", ["check", str(gate.MAPS / "covered.json")])
    node = "tests/test_fixture.py::test_a"
    for evidence, code in (({}, 1), ({node: {"other.json"}}, 1), ({node: {"covered.json"}}, 0)):
        with patch.object(gate, "observed_replays", return_value=evidence):
            assert gate.main() == code


@pytest.mark.parametrize("path", [
    "version/v8/dsl_compiler/circuits.py",
    "version/v8/dsl_compiler/providers.py",
    "version/v8/dsl_compiler/ir_lower_2.py",
    "version/v8/circuits/fixture.json",
    "version/v8/scripts/codegen_core_v8.py",
])
def test_stitching_changes_require_fresh_generated_replays(checkout, monkeypatch, path):
    source = checkout / path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("changed")
    monkeypatch.setattr(sys, "argv", ["check", str(source)])
    with patch.object(gate, "observed_replays", return_value={}) as replay:
        assert gate.main() == 1
    replay.assert_called_once_with(["tests/test_fixture.py::test_a"])


@pytest.mark.parametrize("providers", [["legacy.json"], ["missing.json"], ["covered.json", "covered.json"]])
def test_lost_or_invalid_consumer_fails_selection(checkout, monkeypatch, providers):
    (checkout / gate.INDEX).write_text(json.dumps({"tests/test_fixture.py::test_a": providers}))
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    monkeypatch.setattr(sys, "argv", ["check", "--changed-since", "HEAD", "--staged", "--list"])
    with pytest.raises(SystemExit) as failure:
        gate.main()
    assert failure.value.code != 0
