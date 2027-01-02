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
    (index.parent / "selection_replays.tsv").touch()
    (index.parent / "gradient_replays.tsv").touch()
    (index.parent / "reduction_replays.tsv").write_text("p\tbackward\ta::test_0\n")
    index.write_text(json.dumps({"tests/test_fixture.py::test_a": ["covered.json"]}))
    for args in (["init", "-q"], ["add", "."], ["-c", "user.email=test@local",
                 "-c", "user.name=test", "commit", "-qm", "base"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    yield tmp_path
    gate.local_includes.cache_clear()


@pytest.mark.parametrize("change", ["delete", "rename"])
def test_removed_header_selects_consumer(checkout, monkeypatch, change):
    header = checkout / "include/packing.h"
    if change == "rename":
        header.rename(header.with_name("replacement.h"))
    else:
        header.unlink()
    subprocess.run(["git", "add", "-A"], cwd=checkout, check=True)
    monkeypatch.setattr(sys, "argv", ["check", "--changed-since", "HEAD", "--staged"])
    with patch.object(gate, "observed_replays", return_value={}) as replay:
        assert gate.main() == 1
    replay.assert_called_once()
    assert replay.call_args.args[0] == ["tests/test_fixture.py::test_a"]


def test_kernel_prefix_does_not_exempt_provider(checkout, monkeypatch):
    source = checkout / "kernel.c"
    name = "kernel_projection.json"
    (checkout / gate.MAPS / "covered.json").rename(checkout / gate.MAPS / name)
    node = "tests/test_fixture.py::test_a"
    (checkout / gate.INDEX).write_text(json.dumps({node: [name]}))
    monkeypatch.setattr(sys, "argv", ["check", str(source)])
    with patch.object(gate, "observed_replays", return_value={}) as replay:
        assert gate.main() == 1
    replay.assert_called_once()
    assert replay.call_args.args[0] == [node]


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
    replay.assert_called_once_with(["tests/test_fixture.py::test_a"], 1)


@pytest.mark.parametrize("providers", [["legacy.json"], ["missing.json"], ["covered.json", "covered.json"]])
def test_lost_or_invalid_consumer_fails_selection(checkout, monkeypatch, providers):
    (checkout / gate.INDEX).write_text(json.dumps({"tests/test_fixture.py::test_a": providers}))
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    monkeypatch.setattr(sys, "argv", ["check", "--changed-since", "HEAD", "--staged", "--list"])
    with pytest.raises(SystemExit) as failure:
        gate.main()
    assert failure.value.code != 0


@pytest.mark.parametrize("count", [0, -1, 17])
def test_invalid_parallelism(monkeypatch, count):
    monkeypatch.setattr(sys, "argv", ["check", "--jobs", str(count), "--record", "a::b"])
    with pytest.raises(SystemExit) as failure:
        gate.main()
    assert failure.value.code == 2


def test_parallel_replays_and_build_barrier(checkout, monkeypatch):
    from threading import Barrier

    pair = Barrier(2, timeout=10)
    writer = sorted(gate.SHARED_BUILD)[0] + "::build"
    completed = []

    def run(cases, directory, stop):
        if cases[0] == writer:
            assert sorted(completed) == ["a::1", "a::2", "b::1"]
        elif cases[0] == "c::1":
            assert completed[-1] == writer
        else:
            pair.wait()
        completed.extend(cases)

    monkeypatch.setattr(gate, "replay_module", run)
    gate.observed_replays(["a::1", "b::1", "a::2", writer, "c::1"], 2)
    assert completed[-2:] == [writer, "c::1"]


def test_worker_failure_prevents_evidence_collection(checkout, monkeypatch):
    def fail(*args):
        raise subprocess.CalledProcessError(1, "pytest")

    monkeypatch.setattr(gate, "replay_module", fail)
    with patch.object(gate, "observed_maps") as collect:
        with pytest.raises(subprocess.CalledProcessError):
            gate.observed_replays(["a::1", "b::1"], 2)
        collect.assert_not_called()


def test_parallel_chunks_preserve_evidence_and_clean_up(checkout, monkeypatch):
    from pathlib import Path
    from uuid import uuid4

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    nodes = [f"a::test_{i}" for i in range(49)] + ["b::test_b"]
    calls = []

    def pytest_run(cmd, *, cwd, env, **kwargs):
        cases = cmd[cmd.index("--") + 1:]
        tmp = Path(env["TMPDIR"])
        assert tmp.is_dir()
        calls.append((tmp, len(cases)))
        run = Path(env["CK_LOWERED_CONSUMER_DIR"]) / f"run-{uuid4()}"
        run.mkdir()
        for i, node in enumerate(cases):
            record = {"revision": revision, "format": "cke.lowered-consumers.v1", "test": node,
                      "builds": [{"phase": "backward", "build": "fixture",
                                  "providers": {"p": {"map": "maps/covered.json", "calls": 1}}}]}
            (run / f"{i}.json").write_text(json.dumps(record))

    with patch.object(gate.subprocess, "check_output", return_value=revision):
        monkeypatch.setattr(gate.subprocess, "run", pytest_run)
        assert gate.observed_replays(nodes, 2) == {node: {"covered.json"} for node in nodes}
    assert sorted(n for _, n in calls) == [1, 1, 48]
    assert len({tmp for tmp, _ in calls}) == 3
    assert all(not tmp.exists() for tmp, _ in calls)


def test_sixteen_independent_modules_can_overlap(checkout, monkeypatch):
    from threading import Barrier

    started = Barrier(16, timeout=15)
    nodes = [f"module_{i}.py::test" for i in range(16)]
    finished = []

    def run(cases, directory, stop):
        started.wait()
        finished.extend(cases)

    monkeypatch.setattr(gate, "replay_module", run)
    gate.observed_replays(nodes, 16)
    assert sorted(finished) == sorted(nodes)


@pytest.mark.parametrize("options, workers", [([], 4), (["--jobs", "2"], 2)])
def test_ci_budget_and_explicit_override(monkeypatch, options, workers):
    node = "fixture.py::test_a"
    monkeypatch.setenv("CKE_REPLAY_JOBS", "4")
    monkeypatch.setattr(sys, "argv", ["check", *options, "--record", node])
    with patch.object(gate, "observed_replays", return_value={node: {"a.json"}}) as replay:
        assert gate.main() == 0
    replay.assert_called_once_with([node], workers)
