"""Regression checks for the standards report and its identity-based gate."""

import json
import sys

from jsonschema import Draft202012Validator
import pytest

from scripts import coverage_standards as standards


def sample():
    return dict(maps=[dict(id="a", modes="inference", owned_abi=True, replay=True, interface=True, oracle="numpy",
                           reduction="outside inventory")],
                circuits=[dict(id="c", explicit=1, missing_edges=[], missing_reductions={},
                               components=[], providers=["a"], unreviewed=[], production=1, bringup=0)])


@pytest.mark.parametrize("field", ["modes", "interface", "owned_abi", "oracle", "replay"])
def test_no_map_exception_even_with_updated_baseline(field):
    report = sample()
    report["maps"][0][field] = False
    assert standards.check(report, list(standards.gaps(report)))


def test_identity_and_multiplicity():
    report = sample()
    report["maps"][0]["interface"] = False
    report["circuits"][0]["missing_edges"] = ["body.x", "body.x"]
    known = list(standards.gaps(report))
    errors = standards.check(report, known)
    assert "a: interface with ABI port owners required" in errors
    assert any("explicit circuit edges required" in e for e in errors)
    assert standards.check(report, known, strict=True)
    report["maps"][0]["id"] = "b"
    report["circuits"][0]["missing_edges"][1] = "body.y"
    errors = standards.check(report, known)
    assert len(errors) == 6
    assert any("map\tb\tinterface" in e for e in errors)
    assert any("body.y" in e for e in errors)


def test_strict_separates_explicit_none_from_unbound_and_bringup():
    report = sample()
    row = report["maps"][0]
    row["reduction"] = "no_reduction:copy/prefill/validated"
    assert not standards.check(report, [], True)
    row["reduction"] = "undeclared"
    assert standards.check(report, [], True)
    row["reduction"] = "outside inventory"
    report["circuits"][0]["bringup"] = 1
    assert standards.check(report, [], True)
    assert "| Declared reduction or explicit none in tracked families | 0 | 0 | 0 |" in standards.markdown(report, [])


def test_parameter_and_port_checks():
    schema = standards.V8 / "schemas/kernel_call_abi.schema.json"
    validator = Draft202012Validator(json.loads(schema.read_text()))
    doc = dict(id="probe", op="copy", _source_file="probe.json", operation_interface="copy.v1",
               inputs=[dict(name="x")], call_abi=dict(version=1, params=[dict(name="x")]))
    with pytest.raises(ValueError, match="probe.*source"):
        standards.map_row(doc, None, "outside inventory", validator)
    doc["call_abi"]["params"][0].update(source="activation:x", ports=["input:y"])
    with pytest.raises(ValueError, match="ports"):
        standards.map_row(doc, None, "outside inventory", validator)


def test_failed_scan_replaces_previous_report(tmp_path, monkeypatch):
    def broken(errors):
        raise ValueError("stale registry")
    monkeypatch.setattr(standards, "scan", broken)
    monkeypatch.setattr(sys, "argv", ["standards", "--out", str(tmp_path)])
    (tmp_path / "maps.csv").write_text("old")
    assert standards.main() == 1
    assert not (tmp_path / "maps.csv").exists()
    assert "stale registry" in (tmp_path / "summary.md").read_text()
    assert json.loads((tmp_path / "standards.json").read_text())["errors"]


def test_phase_does_not_supply_implicit_inference():
    doc = dict(id="prefill_only", op="attention", mode="prefill", _source_file="prefill.json")
    row = standards.map_row(doc, None, "outside inventory", None)
    assert "map\tprefill_only\tmodes" in list(standards.gaps(dict(maps=[row], circuits=[])))
    doc["modes"] = dict(inference=True, backward=False)
    assert standards.map_row(doc, None, "outside inventory", None)["modes"] == "inference"


def test_abi_gap_cannot_be_baselined():
    report = sample()
    report["maps"][0]["owned_abi"] = False
    errors = standards.check(report, list(standards.gaps(report)))
    assert any("map-owned call ABI required" in e for e in errors)


def test_missing_reduction_is_fatal_without_strict_mode():
    report = sample()
    report["maps"][0]["reduction"] = "undeclared"
    assert "missing reduction declaration" in standards.check(report, [])[0]


def test_logical_sites_are_bound_to_provider_and_direction(tmp_path):
    from version.v8.scripts.logical_reductions_v8 import declarations

    path = tmp_path / "sites.tsv"
    providers = {"a": {"op": "gemm", "impl": {"function": "multiply"}}}
    row = "a\tmultiply\tgemm\tdot:k\n"
    path.write_text(row)
    assert declarations(providers, set(), path)["a"] == ["logical_only:gemm/dot:k"]
    with pytest.raises(ValueError, match="duplicate"):
        declarations(providers, {"a"}, path)
    for bad in (row * 2, row.replace("multiply", "stale"), row.replace("dot:k", "dot:m"),
                row.replace("gemm", "gemv")):
        path.write_text(bad)
        with pytest.raises(ValueError):
            declarations(providers, set(), path)
    path.write_text(row.replace("multiply", "multiply_backward"))
    providers["a"]["impl"]["function"] += "_backward"
    with pytest.raises(ValueError):
        declarations(providers, set(), path)


def test_missing_mode_cannot_be_baselined():
    report = sample()
    report["maps"][0]["modes"] = ""
    assert standards.check(report, list(standards.gaps(report)))


def test_private_replay_mode_cannot_grant_public_execution():
    doc = dict(id="helper", op="helper", _source_file="helper.json", execution_mode="replay_only",
               impl={"linkage": "internal", "replay_phase": "prefill"})
    assert standards.map_row(doc, None, "outside inventory", None)["modes"] == "replay_only"
    for changes in ({"modes": {"inference": True}}, {"impl": {}}, {"execution_mode": None}):
        with pytest.raises(ValueError):
            standards.map_row(dict(doc, **changes), None, "outside inventory", None)


def test_replay_must_match_revision_case_phase_and_provider(tmp_path):
    from scripts.contract_replays import verify
    required = {("reduction", "a"): dict(provider="a", phase="backward", test="case")}
    build = dict(build="digest", phase="backward", providers={"a": {"calls": 1}})
    row = dict(test="case", revision="head", builds=[build])
    path = tmp_path / "results.json"
    assert verify(required, {"case"}, [row], "head", path)[0]["passed"]
    for invalid in ([], [dict(row, test="other")], [dict(row, revision="base")],
                    [dict(row, builds=[dict(build, phase="prefill")])],
                    [dict(row, builds=[dict(build, providers={"b": {"calls": 1}})])],
                    [dict(row, builds=[dict(build, providers={"a": {"calls": 0}})])]):
        with pytest.raises(ValueError, match="missing passing generated"):
            verify(required, {"case"}, invalid, "head", path)
        assert not json.loads(path.read_text())["results"][0]["passed"]


def test_logical_replay_does_not_certify_order():
    report = sample()
    report["maps"][0].update(reduction="logical_only:gemm/dot:k", reduction_replay="case")
    assert standards.check(report, [], strict=True)


def test_training_requires_linked_calls_in_one_certified_build():
    from scripts.contract_replays import verify_gradients
    edge = ("f", "vjp", "b")
    cases = {edge: "case"}
    providers = {"f": {"calls": 1}, "b": {"calls": 1}}
    build = dict(build="library", phase="training", providers=providers, gradient_edges=[edge])
    def check(*builds):
        records = [dict(test="case", revision="head", builds=builds)]
        return verify_gradients(cases, {"case"}, records, "head")
    assert check(build)[0]["build"] == "library"
    for invalid in (dict(gradient_edges=[]), dict(phase="prefill"), dict(build=""),
                    dict(gradient_edges=[("f", "other", "b")])):
        with pytest.raises(ValueError, match="connected native gradient"):
            check(dict(build, **invalid))
    with pytest.raises(ValueError, match="connected native gradient"):
        check(dict(build, providers={"f": {"calls": 1}}),
              dict(build, build="second", providers={"b": {"calls": 1}}))


def test_changed_arithmetic_and_new_gradient_debt_require_evidence():
    from scripts.contract_replays import check_changes
    edge = ("f", "vjp", "b")
    with pytest.raises(ValueError, match="lost training provider"):
        check_changes({edge: "case"}, {}, [], [], {})
    for before in ({}, {edge: "passed_case"}, {edge: "-"}):
        with pytest.raises(ValueError, match="new training pair"):
            check_changes(before, {edge: "-"}, [], [], {})
    old = ["c", "op", "prefill", "arithmetic", "provider", "bringup"]
    new = [*old[:-1], "production"]
    with pytest.raises(ValueError, match="changed numerical selection"):
        check_changes({}, {}, [old], [new], {})
    check_changes({}, {}, [old], [new], {("selection", *new[:3]): {}})


def test_retained_production_scopes_cannot_drop_replays():
    from scripts.contract_replays import check_changes
    row = ["c", "op", "decode", "arithmetic", "provider", "production"]
    with pytest.raises(ValueError, match="lost selection"):
        check_changes({}, {}, [row], [row], {}, old_requests=[row])
    with pytest.raises(ValueError, match="lost reduction"):
        check_changes({}, {}, [], [], {}, retained_reductions={"provider"})


def test_training_observation_needs_one_native_step_in_forward_reverse_order(tmp_path):
    from version.v8.scripts.lowered_consumers_v8 import training_observation
    library = tmp_path / "library"
    library.write_bytes(b"test identity")
    ir = dict(forward=[dict(op_id=1, kernel_id="f")],
              backward=[dict(op_id=7, forward_ref=1, op="reverse", kernel_id="b", grad_rule="rule")])
    def observe(events):
        return training_observation(ir, events, library, {"f": {}, "b": {}})[2]
    step = [(0, 1), (1, 7), (2, 0)]
    assert observe(step) == [("f", "rule", "b")]
    for events in (step[:-1], step + step, []):
        with pytest.raises(ValueError, match="completed training step"):
            observe(events)
    for events in (step[1:], [(0, 1), (2, 0)], [(1, 7), (0, 1), (2, 0)]):
        assert not observe(events)


def test_bringup_blocks_even_without_strict_mode():
    report = sample()
    report["circuits"][0]["bringup"] = 1
    assert any("bring-up" in error for error in standards.check(report, []))


def test_strict_includes_unselected_contracts():
    report = sample()
    report["numerical_contracts"] = {"selected": "validated", "pending": "observed"}
    assert not standards.check(report, [])
    assert any("pending" in e for e in standards.check(report, [], strict=True))
    assert "| Validated numerical execution contracts | 1 | 1 | 2 |" in standards.markdown(report, [])


def test_numerical_debt_cannot_move_between_providers():
    from scripts.check_provider_consumers import check_numerical_debt

    before = {"a": {"status": "observed"}, "b": {"status": "validated"}}
    after = {"b": before["a"], "a": before["b"]}
    with pytest.raises(ValueError, match="contracts=.*b"):
        check_numerical_debt(before, after, [], [])
    with pytest.raises(ValueError, match="logical sites=.*new"):
        check_numerical_debt(before, before, ["old"], ["new"])
    check_numerical_debt(before, {"b": before["b"]}, ["old"], [])
