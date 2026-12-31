"""Regression guards for the nightly provider comparison inventory."""

import json
import pytest

from scripts import audit_kernel_oracles as audit


def test_skip_duplicate_stale_and_wrong_target_cannot_prove_a_comparison():
    contract = {"python": "deltanet_backward", "cases": ["backward"]}
    case = dict(case_id="backward", evidence_kind="test_execution", status="pass")
    result = dict(
        status="pass",
        sub_tests=[case],
        execution_kind="python",
        execution_id="deltanet_backward",
        execution_args=["tests.test_deltanet"],
    )
    records = {("python", "deltanet_backward"): [result]}
    assert audit.evidence(contract, records) == "pass"
    for cases in (
        [],
        [case, case],
        [dict(case, status="not_tested")],
        [dict(case, case_id="forward")],
        [dict(case, evidence_kind="performance")],
    ):
        result["sub_tests"] = cases
        assert audit.evidence(contract, records) == "missing_case"
    result["sub_tests"] = [case]
    records["python", "deltanet_backward"].append(result)
    assert audit.evidence(contract, records) == "ambiguous"
    report = audit.audit(
        dict(run_identity={"repository_commit": "other"}, results=[result])
    )
    assert report["summary"]["evidence"]["stale"] > 0


def test_deltanet_and_existing_backward_routes():
    inventory = audit.audit({})
    for kernel in inventory["kernels"]:
        if kernel["id"].startswith("gated_deltanet_"):
            assert kernel["oracle"], kernel["id"]
            assert kernel["evidence"] == "not_run"
        if kernel["backward"]:
            assert kernel["oracle"], kernel["id"]
            assert kernel["route"] != "unresolved", kernel["id"]


def test_provider_error_and_timing_are_independent():
    row = dict(provider="gemv", max_abs=1e-6, atol=1e-5, median_ns=750)

    def parse(**updates):
        return audit.runner.provider_cases(json.dumps(dict(row, **updates)))[0]

    assert parse().c_time_us == 0.75
    assert parse(median_ns=None).status == "pass"
    assert parse(max_abs=1e-4).status == "fail"
    assert parse(max_abs=float("nan")).status == "fail"
    assert parse(error="native call failed").status == "fail"


def test_pytest_oracle_ids_are_emitted_by_the_registered_runner():
    # A plain script may exit successfully without reporting individual cases.
    for provider, contract in json.loads(audit.CONTRACTS.read_text()).items():
        if "python" not in contract:
            continue
        suite = audit.runner.TEST_SUITES[contract["python"]]
        for case in contract.get("cases", []):
            if ".py::" in case:
                assert suite.pytest, (provider, case)
                assert case.split("::", 1)[0] == suite.test_file.relative_to(audit.ROOT).as_posix(), (
                    provider, case, suite.test_file
                )


def test_every_provider_has_a_route_without_claiming_execution():
    inventory = audit.audit({})
    for kernel in inventory["kernels"]:
        assert not kernel["missing_files"], kernel["id"]
        assert kernel["files"], kernel["id"]
        assert kernel["route"] != "unresolved", kernel["id"]
    _, make, _ = audit.routes()
    assert "test-qwen3vl-bf16-kernel-oracles" in make["unittest/bf16/test_text_mrope_pytorch_bf16.py"]
    assert "test-numerical-contracts" in make["unittest/test_rmsnorm_llama_production.cpp"]
    circuits = inventory["declared_circuit_providers"]
    assert "qwen35" in circuits
    assert not set(circuits).intersection(inventory["circuits_without_direct_contracts"])
    for row in circuits.values():
        assert not row["unresolved"], row["unresolved"]
        assert sum(row["evidence"].values()) == len(row["providers"])
        assert "pass" not in row["evidence"]
        assert len(row["unreviewed"]) == row["evidence"].get("unreviewed", 0)


def test_backward_map_selection_includes_each_reviewed_comparison():
    for row in audit.audit({})["kernels"]:
        if not row["backward"]:
            continue
        path = str(audit.REGISTRY.parent / row["source"])
        suites, targets = audit.runner.select_kernel_map_tests([path])
        expected = audit.runner.select_reviewed_oracles({row["id"]: row["oracle"]})
        assert set(expected[0]) <= set(suites), row["id"]
        assert set(expected[1]) <= set(targets), row["id"]


def test_numerical_contracts_collect_the_softplus_gate():
    makefile = (audit.ROOT / "Makefile").read_text()
    recipe = makefile.split("\ntest-numerical-contracts:", 1)[1].split("\n\n", 1)[0]
    assert "-m pytest -q unittest/test_attn_gate_softplus_mul.py" in recipe
    assert audit.runner.TEST_SUITES["softplus_gate"].pytest


def test_all_maps_select_registered_executions():
    runner = audit.runner
    paths = [str(audit.REGISTRY.parent / row["source"]) for row in audit.audit({})["kernels"]]
    # Selection rejects each empty or unknown map, including in a mixed batch.
    suites, targets = runner.select_kernel_map_tests(paths + paths)
    assert len(suites) == len(set(suites))
    assert len(targets) == len(set(targets))
    assert runner.MAP_SUITE_KEYS <= set(suites)
    assert set(runner.MAP_MAKE.values()) <= {runner.MAKE_TARGETS[k]["target"] for k in targets}
    for key in runner.MAP_SUITE_KEYS:
        suite = runner.TEST_SUITES[key]
        assert suite.explicit_only
        assert suite.test_file.is_file()
        if not suite.pytest:
            assert "__main__" in suite.test_file.read_text(), key
    assert not any(key.startswith("map_") for key in runner._select_make_targets())


def test_composite_bindings_are_separate_from_direct_contracts():
    report = audit.audit({})
    parents = report["composite_circuit_providers"]
    direct = report["declared_circuit_providers"]
    assert set(report["circuits_without_direct_contracts"]) <= parents.keys()
    assert set(parents) | set(direct) == {
        p.stem for p in (audit.ROOT / "version/v8/circuits").glob("*.json")
    }
    for parent in parents.values():
        assert parent["components"]
        assert set(parent["bridge_evidence"].values()) == {"not_run"}
        assert sum(parent["evidence"].values()) == len(parent["providers"])
    cohere = parents["cohere_compass"]
    qwen = parents["qwen36vl"]
    assert set(cohere["bridge_providers"]) - set(qwen["bridge_providers"]) == {
        "ck_residual_add_token_major_bf16_storage"
    }
    assert set(parents["gemma4_speculative_pair"]["bridge_providers"]) == {
        "memcpy", "speculative_commit_one_i32", "speculative_verify_greedy_f32"
    }


def test_composite_rejects_invalid_links_and_cycles():
    root = audit.ROOT / "version/v8/circuits"
    maps = {k["id"]: k for k in json.loads(audit.REGISTRY.read_bytes())["kernels"]}
    cohere = json.loads((root / "cohere_compass.json").read_bytes())
    contract = cohere["stitch"][0]["required_contract"]
    prefix = contract["providers"]["prefix_insert"]
    original = prefix["operation_interface"]
    prefix["operation_interface"] = "invalid"
    with pytest.raises(ValueError, match="incompatible bridge"):
        audit.bridge_providers(cohere, maps)
    prefix["operation_interface"] = original
    injection = contract["prefill_schedule"]["deepstack_injection"]
    injection["contract_id"] = "wrong_order"
    with pytest.raises(ValueError, match="incompatible injection"):
        audit.bridge_providers(cohere, maps)
    del contract["prefill_schedule"]["deepstack_injection"]
    with pytest.raises(ValueError, match="missing deepstack"):
        audit.bridge_providers(cohere, maps)

    pair = json.loads((root / "gemma4_speculative_pair.json").read_bytes())
    pair["contract"]["committer"]["kernel"] = "speculative_verify_greedy_f32"
    with pytest.raises(ValueError, match="unmatched composite"):
        audit.bridge_providers(pair, maps)

    qwen = json.loads((root / "qwen36vl.json").read_bytes())
    for ref in qwen["components"].values():
        ref["circuit"] = "qwen36vl"
    with pytest.raises(ValueError, match="cycle"):
        audit.composite_inventory({"qwen36vl": qwen}, {}, maps, {})


def test_provider_coverage_scopes_and_current_evidence(tmp_path, monkeypatch):
    import csv
    from version.v8.scripts import ck_run_v8

    result = audit.audit({})
    # Exercise actual selectors once in test_all_maps_select_registered_executions.
    monkeypatch.setattr(audit.runner, "select_kernel_map_tests", lambda paths: (["suite"], []))
    render = audit.provider_coverage.render
    reviewed = set(render(result, tmp_path, audit.runner))
    assert reviewed == {k["id"] for k in result["kernels"] if k["oracle"]}
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["scopes"]["All maps"]["passed"] == 0
    assert summary["direct_complete"] == 0
    assert len((tmp_path / "gaps.csv").read_text().splitlines()) == len(result["kernels"]) + 1

    providers = set()
    for row in result["declared_circuit_providers"].values():
        providers.update(row["providers"])
    for row in result["composite_circuit_providers"].values():
        providers.update(row["bridge_providers"])
    assert set(render(result, tmp_path, audit.runner, "direct")) == providers
    first = next(k for k in result["kernels"] if k["oracle"])
    first["evidence"] = "pass"
    missing = render(result, tmp_path, audit.runner, "all")
    assert len(missing) == len(result["kernels"]) - 1
    with (tmp_path / "gaps.csv").open() as f:
        assert {row["map"] for row in csv.DictReader(f)} == set(missing)

    monkeypatch.setattr(ck_run_v8, "build_kernel_registry", lambda: {})
    with pytest.raises(ValueError, match="Stale kernel registry"):
        render(result, tmp_path, audit.runner)


def test_only_named_platform_skips_are_unavailable():
    contract = dict(python="v8_platform_oracles", cases=["attention"], requires="AMX")
    case = dict(case_id="attention", status="not_tested", evidence_kind="test_execution",
                metadata={"outcome": "SKIPPED"})
    result = dict(status="pass", sub_tests=[case])
    executions = {("python", "v8_platform_oracles"): [result]}
    assert audit.evidence(contract, executions) == "unavailable"
    assert audit.evidence(dict(contract, requires=None), executions) == "missing_case"
    result["status"] = "skip"
    assert audit.evidence(contract, executions) == "unavailable"
    result["status"] = "fail"
    assert audit.evidence(contract, executions) == "fail"
    result["status"] = "pass"
    result["sub_tests"] = [case, case]
    assert audit.evidence(contract, executions) == "missing_case"
    result["sub_tests"] = [dict(case, metadata={"outcome": "XFAIL"})]
    assert audit.evidence(contract, executions) == "missing_case"
    result["sub_tests"] = []
    assert audit.evidence(contract, executions) == "missing_case"


def test_open_pr_health_distinguishes_conflicts_pending_and_absent_checks():
    from scripts.coverage_prs import summarize

    pr = dict(mergeable="MERGEABLE", mergeStateStatus="CLEAN")
    assert summarize(pr)["flags"] == ["missing"]
    pr.update(mergeable="UNKNOWN", mergeStateStatus="UNKNOWN",
              statusCheckRollup=[dict(status="QUEUED"), dict(state="PENDING")])
    assert summarize(pr)["flags"] == ["unknown-merge", "pending"]
    pr.update(mergeable="CONFLICTING", mergeStateStatus="DIRTY",
              statusCheckRollup=[dict(conclusion="CANCELLED"), dict(state="ERROR"),
                                 dict(conclusion="SUCCESS"), dict(conclusion="SKIPPED")])
    assert summarize(pr)["flags"] == ["conflict", "failed", "excluded"]
    assert summarize(pr)["counts"] == dict(failed=2, passed=1, excluded=1)


def test_supplemental_platform_results_only_fill_explicit_skips(monkeypatch):
    monkeypatch.setattr(audit.runner, "_repository_commit", lambda: "head")
    contracts = json.loads(audit.CONTRACTS.read_text())
    platform = {key: c for key, c in contracts.items() if c.get("requires")}
    assert platform
    key = next(iter(platform))

    def report(status):
        cases = [dict(case_id=c["cases"][0], evidence_kind="test_execution",
                      metadata={"outcome": "SKIPPED"}, status=status) for c in platform.values()]
        row = dict(execution_kind="python", execution_id="v8_platform_oracles",
                   execution_args=[], status="pass", sub_tests=cases)
        return dict(run_identity={"repository_commit": "head"}, results=[row])

    extra = report("pass")
    primary = report("not_tested")

    def state():
        result = audit.audit(primary, [("other.json", extra)])
        assert key in result["platform_reports"][0]["passed"]
        return next(row["evidence"] for row in result["kernels"] if row["id"] == key)

    assert state() == "pass"
    primary["results"][0]["status"] = "fail"
    assert state() == "fail"
    primary["results"].clear()
    assert state() == "not_run"
    extra["results"][0]["sub_tests"].pop()
    with pytest.raises(ValueError, match="missing_case"):
        state()
    extra["results"].append(extra["results"][0])
    with pytest.raises(ValueError, match="one complete"):
        state()
    extra["run_identity"]["repository_commit"] = "old"
    with pytest.raises(ValueError, match="commits differ"):
        state()


def test_new_circuit_providers_require_independent_comparisons():
    """Fail at registration time even on hosts without the target CPU."""
    report = audit.audit({})
    missing = {name: row["unreviewed"]
               for group in ("declared_circuit_providers", "composite_circuit_providers")
               for name, row in report[group].items() if row["unreviewed"]}
    assert not missing, f"Register independent cases in kernel_oracles.json for {missing}"


@pytest.mark.parametrize("changes", [
    {"oracle": " "}, {"cases": []}, {"cases": [""]}, {"cases": ["case", "case"]},
    {"cases": None}, {"make": "also-routed"},
])
def test_comparison_requires_a_concrete_route_and_cases(changes):
    contract = dict(python="some_suite", oracle="numpy", cases=["case"])
    with pytest.raises(ValueError):
        audit.validate_registration("sample", {**contract, **changes})


def test_whole_target_is_explicit_and_native_only():
    route = dict(make="native", oracle="numpy")
    with pytest.raises(ValueError):
        audit.validate_registration("sample", route)
    audit.validate_registration("sample", dict(route, whole_target=True))
    with pytest.raises(ValueError):
        audit.validate_registration("sample", dict(route, whole_target=True, cases=["x"]))
