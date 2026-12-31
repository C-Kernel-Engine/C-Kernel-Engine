"""Check that nightly coverage counts functions once and uses matching evidence."""
from pathlib import Path

import pytest

from scripts.nightly_kernel_coverage import summarize


@pytest.fixture
def sample():
    identity = {"repository_commit": "abc", "github_run_id": "42"}
    source = "src/kernels/example.c"
    index = [dict(source=source, symbol="project", direct_maps=["a", "b"]),
             dict(source=source, symbol="helper", direct_maps=[], caller_chain=["project", "helper"],
                  root_maps=["a"], unbound_abi=dict(role="compute", target="portable"))]
    compiled = [dict(source=source, symbol="project", provider=name) for name in ("a", "b")]
    compiled.append(dict(source=source, symbol="helper", provider=None))
    audit = dict(registry_commit="abc", run=identity.copy(),
                 kernels=[dict(id="a", evidence="pass"), dict(id="b", evidence="unavailable")])
    return index, compiled, audit, identity, "abc"


def test_direct_aliases_and_indirect_paths(sample):
    data = summarize(*sample)
    assert data["providers"] == data["total"] == 2
    assert data["direct"] == data["passed"] == data["remaining"] == data["indirect"] == 1
    helper, project = data["files"][0]["entries"]
    assert helper["role"] == "compute" and not helper["maps"]
    assert project["maps"] == {"a": "pass", "b": "unavailable"}
    sample[2]["kernels"][0]["evidence"] = "fail"
    assert summarize(*sample)["passed"] == 0


@pytest.mark.parametrize("change", ["missing", "extra", "wrong_symbol", "duplicate", "stale", "other_run"])
def test_inconsistent_coverage_is_rejected(sample, change):
    index, compiled, audit, identity, _ = sample
    if change == "missing":
        compiled.pop()
    elif change == "extra":
        compiled.append(dict(source="src/kernels/new.c", symbol="new", provider=None))
    elif change == "wrong_symbol":
        compiled[0]["symbol"] = "helper"
    elif change == "duplicate":
        index.append(index[0])
    elif change == "stale":
        audit["registry_commit"] = "old"
    else:
        identity["github_run_id"] = "43"
    with pytest.raises(ValueError):
        summarize(*sample)


def test_published_report_and_required_workflow():
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/nightly.yml").read_text()
    assert workflow.index("scripts/nightly_kernel_coverage.py") < workflow.index("id: nightlyprep")
    assert 'test "${{ steps.kernel_sources.outcome }}" = success' in workflow
    for folder in ("docs/site", "docs/site/_pages"):
        page = (root / folder / "test-report.html").read_text()
        assert 'id="kernel-source-coverage"' in page
        assert "renderKernelSources(data.kernel_source_coverage)" in page
