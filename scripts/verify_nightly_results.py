#!/usr/bin/env python3
"""Fail the CI verdict after nightly evidence has been published."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from collections import Counter


VALID_STATUSES = {"pass", "fail", "skip", "timeout"}
CAPABILITY_STATUSES = {"pass", "fail", "error", "timeout", "not_tested"}
ROOT = Path(__file__).resolve().parents[1]
CAPABILITY_MANIFEST = ROOT / "version" / "v8" / "testing" / "capability_cases.json"
CAPABILITY_SCHEMA = ROOT / "version" / "v8" / "schemas" / "capability_evidence_report.schema.json"


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _capability_event(event: object) -> str:
    value = str(event or "").lower()
    if value == "pull_request":
        return "pull_request"
    if value in {"push", "schedule", "workflow_dispatch"}:
        return "nightly"
    return ""


def _execution_key(record: dict) -> tuple[str, str, tuple[str, ...]]:
    args = record.get("args") or record.get("execution_args") or []
    if not isinstance(args, list):
        args = []
    return (
        str(record.get("kind") or record.get("execution_kind") or ""),
        str(record.get("target") or record.get("id") or record.get("execution_id") or ""),
        tuple(str(arg) for arg in args),
    )


def _result_capability_state(result: dict) -> tuple[str, bool]:
    status = str(result.get("status") or "").lower()
    if status in {"pass", "fail", "timeout"}:
        return status, True
    if status == "skip":
        return "not_tested", False
    return "error", False


def _verify_capability_evidence(payload: dict) -> list[str]:
    from jsonschema import Draft202012Validator
    report = payload.get("capability_evidence")
    if not isinstance(report, dict):
        return ["current-run capability evidence is missing"]

    errors: list[str] = []
    try:
        schema = json.loads(CAPABILITY_SCHEMA.read_text(encoding="utf-8"))
        manifest = json.loads(CAPABILITY_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot load capability contracts: {exc}"]
    schema_errors = sorted(
        Draft202012Validator(schema).iter_errors(report),
        key=lambda error: list(error.absolute_path),
    )
    errors.extend(
        "capability schema:"
        f"{'.'.join(str(item) for item in error.absolute_path) or '<root>'}: "
        f"{error.message}"
        for error in schema_errors
    )
    expected_cases = {case["id"]: case for case in manifest["cases"]}
    if report.get("schema") != "cke.v8.capability_evidence_report":
        errors.append("capability evidence has an invalid schema identity")
    if report.get("schema_version") != 1 or report.get("scope") != "current_run":
        errors.append("capability evidence is not a v1 current-run report")
    source = report.get("source")
    if not isinstance(source, dict):
        errors.append("capability evidence has no source provenance")
        source = {}
    else:
        if source.get("event") != payload.get("event", "local"):
            errors.append("capability evidence event does not match the nightly report")
        commit = _git_commit()
        if commit and source.get("repository_commit") != commit:
            errors.append("capability evidence does not describe the checked-out commit")
        manifest_hash = hashlib.sha256(CAPABILITY_MANIFEST.read_bytes()).hexdigest()
        if source.get("manifest_sha256") != manifest_hash:
            errors.append("capability evidence uses a stale capability manifest")

    report_errors = report.get("errors")
    if not isinstance(report_errors, list):
        errors.append("capability evidence errors field is malformed")
    else:
        errors.extend(f"capability evidence: {message}" for message in report_errors)

    cases = report.get("cases")
    summary = report.get("summary")
    if not isinstance(cases, list):
        errors.append("capability evidence has no case rows")
        cases = []
    if not isinstance(summary, dict):
        errors.append("capability evidence has no summary")
        summary = {}

    counts = {status: 0 for status in CAPABILITY_STATUSES}
    seen: set[str] = set()
    required_event = _capability_event(payload.get("event"))
    result_index: dict[tuple[str, str, tuple[str, ...]], dict] = {}
    for result in payload.get("results") or []:
        if not isinstance(result, dict):
            continue
        key = _execution_key(result)
        if not key[0] or not key[1]:
            continue
        if key in result_index:
            errors.append(
                "duplicate capability execution record: "
                + " ".join((key[0], key[1], *key[2]))
            )
        result_index[key] = result
    for index, row in enumerate(cases):
        if not isinstance(row, dict):
            errors.append(f"capability row {index} is not an object")
            continue
        case_id = str(row.get("id") or "").strip()
        status = str(row.get("status") or "").lower()
        if not case_id:
            errors.append(f"capability row {index} has no ID")
        elif case_id in seen:
            errors.append(f"duplicate capability row: {case_id}")
        seen.add(case_id)
        if status not in CAPABILITY_STATUSES:
            errors.append(f"{case_id or f'capability row {index}'} has invalid status {status!r}")
            continue
        counts[status] += 1
        expected_case = expected_cases.get(case_id)
        if expected_case is None:
            errors.append(f"unregistered capability row: {case_id}")
            events = []
        else:
            for field in (
                "family",
                "circuits",
                "evidence_level",
                "phases",
                "oracle",
                "artifact",
                "schedule",
            ):
                if row.get(field) != expected_case.get(field):
                    errors.append(f"{case_id}: evidence {field} differs from manifest")
            events = expected_case["schedule"]["events"]
            expected_key = _execution_key(expected_case["entrypoint"])
            selected = row.get("selected") is True
            executed = row.get("executed") is True
            execution = row.get("execution")
            if not selected:
                if executed or execution is not None or status != "not_tested":
                    errors.append(
                        f"{case_id}: unselected evidence must be not_tested without execution"
                    )
            elif not isinstance(execution, dict):
                errors.append(f"{case_id}: selected evidence has no execution record")
            else:
                actual_key = _execution_key(execution)
                if actual_key != expected_key:
                    errors.append(
                        f"{case_id}: execution identity differs from registered entrypoint"
                    )
                result = result_index.get(actual_key)
                if result is None:
                    errors.append(f"{case_id}: execution has no matching nightly result")
                else:
                    result_status, result_executed = _result_capability_state(result)
                    if status != result_status:
                        errors.append(
                            f"{case_id}: evidence status {status} contradicts "
                            f"nightly result {result_status}"
                        )
                    if executed != result_executed:
                        errors.append(
                            f"{case_id}: executed={executed} contradicts "
                            f"nightly result executed={result_executed}"
                        )
        if required_event and required_event in events and status != "pass":
            errors.append(
                f"required capability {case_id}: {status}"
                + (f" ({row.get('reason')})" if row.get("reason") else "")
            )

    expected = {
        "total": len(cases),
        "passed": counts["pass"],
        "failed": counts["fail"],
        "errors": counts["error"],
        "timeouts": counts["timeout"],
        "not_tested": counts["not_tested"],
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            errors.append(
                f"capability summary {key} mismatch: "
                f"reported={summary.get(key)!r} actual={value}"
            )
    missing = sorted(set(expected_cases) - seen)
    if missing:
        errors.append("capability evidence is missing cases: " + ", ".join(missing))
    return errors


def _parse_bool(value: str) -> bool:
    return value.strip().lower() == "true"


def execution_errors(payload: dict) -> list[str]:
    """Reconcile the planned invocations before merging or publishing a run."""
    selection = payload.get("selection", {})
    if not isinstance(selection, dict):
        return ["invalid execution selection"]
    rows = payload.get("results")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        return ["missing execution rows"]
    errors = []
    if selection.get("require_executed"):
        for row in rows:
            if not isinstance(row.get("sub_tests", []), list):
                errors.append(f"{row.get('name')}: invalid execution cases")
                continue
            if row.get("status") == "skip" or any(
                isinstance(case, dict) and case.get("status") == "not_tested"
                and case.get("evidence_kind") == "test_execution"
                for case in (row.get("sub_tests") or [])
            ):
                errors.append(f"{row.get('name')}: required oracle execution is missing")
    if "expected_executions" in selection or "mode" in selection:
        expected = selection.get("expected_executions")
        if not isinstance(expected, list) or not expected or not all(isinstance(r, dict) for r in expected):
            return errors + ["missing expected execution inventory"]
        planned = Counter(map(_execution_key, expected))
        actual = Counter(map(_execution_key, rows))
        for key, count in planned.items():
            if not key[0] or not key[1] or count != 1:
                errors.append(f"invalid or duplicate planned execution {key}")
        for key in planned - actual:
            errors.append(f"missing planned execution {key}")
        for key in actual - planned:
            errors.append(f"unexpected execution {key}")
    return errors


def invalid_measurement(maximum, tolerance):
    for value in (maximum, tolerance):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            return True
    return tolerance is not None and (maximum is None or maximum > tolerance)


def verify_report(
    path: Path,
    *,
    not_before_epoch: float = 0.0,
    fast_regression_required: bool = False,
) -> list[str]:
    errors: list[str] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [f"missing nightly report: {path}"]
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read nightly report {path}: {exc}"]

    if not isinstance(payload, dict):
        return ["nightly report root must be an object"]
    try:
        timestamp = datetime.fromisoformat(str(payload["timestamp"]).replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        if timestamp.timestamp() + 1 < not_before_epoch:
            errors.append("nightly report predates this workflow execution")
    except (KeyError, TypeError, ValueError):
        errors.append("nightly report has no valid timestamp")

    results = payload.get("results")
    summary = payload.get("summary")
    if not isinstance(results, list) or not results:
        errors.append("nightly report has no result rows")
        results = []
    if not isinstance(summary, dict):
        errors.append("nightly report has no summary object")
        summary = {}

    errors.extend(execution_errors(payload))
    subcounts = Counter()
    counts = {status: 0 for status in VALID_STATUSES}
    seen_names: set[str] = set()
    for index, row in enumerate(results):
        if not isinstance(row, dict):
            errors.append(f"result row {index} is not an object")
            continue
        name = str(row.get("name") or "").strip()
        status = str(row.get("status") or "").lower()
        if not name:
            errors.append(f"result row {index} has no name")
        elif name in seen_names:
            errors.append(f"duplicate result row: {name}")
        seen_names.add(name)
        if status not in VALID_STATUSES:
            errors.append(f"{name or f'row {index}'} has invalid status {status!r}")
            continue
        counts[status] += 1
        if status in {"fail", "timeout"}:
            errors.append(f"{name}: {status}")
        seen_subtest_ids: set[str] = set()
        if not isinstance(row.get("sub_tests", []), list):
            errors.append(f"{name}: invalid subtest list")
            continue
        for subtest_index, subtest in enumerate(row.get("sub_tests", [])):
            if not isinstance(subtest, dict):
                errors.append(f"{name}: subtest {subtest_index} is not an object")
                continue
            subtest_name = str(subtest.get("name") or "<unnamed>")
            subtest_status = str(subtest.get("status") or "").lower()
            case_id = str(subtest.get("case_id") or "").strip()
            if case_id:
                if case_id in seen_subtest_ids:
                    errors.append(f"{name}: duplicate subtest case ID {case_id}")
                seen_subtest_ids.add(case_id)
            subcounts[subtest_status] += 1
            if subtest_status == "pass" and invalid_measurement(subtest.get("max_diff"), subtest.get("tolerance")):
                errors.append(f"{name}: invalid passing measurement {subtest_name}")
            if subtest_status not in {"pass", "fail", "not_tested"}:
                errors.append(f"{name}: subtest {subtest_name} has invalid status {subtest_status!r}")
            elif subtest_status == "fail":
                metadata = subtest.get("metadata")
                diagnostic = (isinstance(metadata, dict) and
                              metadata.get("gate") == "diagnostic" and
                              metadata.get("blocking") is False)
                maximum, tolerance = subtest.get("max_diff"), subtest.get("tolerance")
                measured_failure = (type(maximum) in (int, float) and
                                    type(tolerance) in (int, float) and
                                    math.isfinite(maximum) and math.isfinite(tolerance) and
                                    maximum > tolerance >= 0)
                if not (diagnostic and case_id and
                        str(metadata.get("reason") or "").strip() and measured_failure):
                    errors.append(f"{name}: failed subtest {subtest_name}")
            evidence_kind = str(subtest.get("evidence_kind") or "numerical")
            uncertified_kinds = {
                "performance",
                "numerical_measurement",
                "numerical_measurement_and_performance",
            }
            if evidence_kind in uncertified_kinds and subtest_status != "not_tested":
                errors.append(
                    f"{name}: uncertified subtest {subtest_name} claims numerical {subtest_status}"
                )

    expected = {
        "total": len(results),
        "passed": counts["pass"],
        "failed": counts["fail"],
        "skipped": counts["skip"],
        "timeout": counts["timeout"],
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            errors.append(
                f"summary {key} mismatch: reported={summary.get(key)!r} actual={value}"
            )

    if not counts["pass"]:
        errors.append("no passing nightly execution")
    if any(key.startswith("sub_tests_") for key in summary):
        for field, actual in (("total", sum(subcounts.values())), ("passed", subcounts["pass"]),
                              ("failed", subcounts["fail"]), ("not_tested", subcounts["not_tested"])):
            if summary.get("sub_tests_" + field) != actual:
                errors.append(f"subtest summary mismatch for {field}")

    if fast_regression_required:
        regression = payload.get("regression_fast")
        if not isinstance(regression, dict):
            errors.append("required fast regression payload is missing")
        else:
            status = str(regression.get("status") or "").lower()
            if status != "pass":
                errors.append(f"required fast regression payload status: {status or '<missing>'}")
            if not regression.get("summary_path"):
                errors.append("required fast regression summary path is missing")
            if not isinstance(regression.get("family_rows"), list) or not regression["family_rows"]:
                errors.append("required fast regression has no family rows")
            else:
                family_ids = set()
                for row in regression["family_rows"]:
                    family = row.get("family_id") if isinstance(row, dict) else None
                    if not isinstance(family, str) or not family.strip() or family in family_ids:
                        errors.append(f"invalid or duplicate regression family {family}")
                        continue
                    family_ids.add(family)
                    if row.get("status") != "PASS" or any(
                            str(row.get(field)).lower() in {"fail", "error", "timeout"}
                            for field in ("build_status", "smoke_status", "contract_status",
                                          "coherence_status", "visualizer_status", "first_token_status")):
                        errors.append(f"required fast regression family did not pass: {family}")
    errors.extend(_verify_capability_evidence(payload))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--not-before-epoch", type=float, default=0.0)
    parser.add_argument("--runner-outcome", default="success")
    parser.add_argument("--fast-regression-required", type=_parse_bool, default=False)
    parser.add_argument("--fast-regression-outcome", default="skipped")
    args = parser.parse_args()

    errors = verify_report(
        args.report,
        not_before_epoch=args.not_before_epoch,
        fast_regression_required=args.fast_regression_required,
    )
    if args.runner_outcome != "success":
        errors.append(f"nightly runner process outcome: {args.runner_outcome}")
    if args.fast_regression_required and args.fast_regression_outcome != "success":
        errors.append(
            f"required fast regression outcome: {args.fast_regression_outcome}"
        )

    if errors:
        print("Nightly required verdict: FAIL")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Nightly required verdict: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
