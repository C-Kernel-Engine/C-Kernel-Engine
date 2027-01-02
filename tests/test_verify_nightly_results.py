from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_nightly_results.py"
MANIFEST = ROOT / "version" / "v8" / "testing" / "capability_cases.json"
EVIDENCE_SCRIPT = ROOT / "scripts" / "capability_evidence.py"


def _evidence(event: str = "local", results: list[dict] | None = None) -> dict:
    spec = importlib.util.spec_from_file_location(
        "capability_evidence_verdict_test", EVIDENCE_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {EVIDENCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest_bytes = MANIFEST.read_bytes()
    return module.build_report(
        json.loads(manifest_bytes),
        results or [],
        root=ROOT,
        manifest_bytes=manifest_bytes,
        event=event,
    )


def _load_verifier():
    spec = importlib.util.spec_from_file_location("verify_nightly_results_test", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NightlyVerdictTests(unittest.TestCase):
    def test_forecast_detects_sibling_conflicts_and_skips_blocked_children(self):
        import subprocess
        from scripts.pr_queue_summary import forecast

        with tempfile.TemporaryDirectory() as folder:
            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Test", "-c", "user.email=test@localhost", *args],
                    cwd=folder, text=True,
                ).strip()

            def publish(branch, value):
                Path(folder, "ledger").write_text(value + "\n")
                git("add", "ledger")
                git("commit", "-qm", value)
                sha = git("rev-parse", "HEAD")
                git("update-ref", "refs/remotes/origin/" + branch, sha)
                return sha

            git("init", "-qb", "main")
            base = publish("main", "base")
            git("switch", "-qc", "first")
            first = publish("first", "first")
            git("switch", "-qc", "second", base)
            second = publish("second", "second")
            git("update-ref", "refs/remotes/origin/redundant", first)
            rows = [
                dict(number=1, baseRefName="main", headRefName="first", headRefOid=first),
                dict(number=2, baseRefName="main", headRefName="second", headRefOid=second),
                dict(number=3, baseRefName="second", headRefName="child", headRefOid=second),
                dict(number=4, baseRefName="main", headRefName="redundant", headRefOid=first),
                dict(number=5, baseRefName="main", headRefName="missing", headRefOid=base),
            ]
            refs = git("show-ref")
            forecast({"pull_requests": rows[::-1]}, folder)
            self.assertEqual([r["forecast"] for r in rows], [
                "applies", "conflict", "base unavailable", "no changes", "head unavailable"])
            self.assertEqual(rows[1]["conflict_paths"], ["ledger"])
            self.assertEqual(git("show-ref"), refs)
            self.assertEqual(git("status", "--porcelain"), "")

    def test_full_nightly_is_scheduled_or_manual(self):
        from scripts.coverage_prs import summarize
        from scripts.pr_queue_summary import render

        workflow = (ROOT / ".github/workflows/nightly.yml").read_text()
        trigger = workflow.split("  pull_request:", 1)[1].split("  workflow_dispatch:", 1)[0]
        self.assertIn("edited", next(line for line in trigger.splitlines() if "types:" in line))
        job = workflow.split("  build-and-test:", 1)[1].split("    name:", 1)[0]
        self.assertIn("always() && !cancelled() &&", job)
        self.assertIn("(github.event_name == 'schedule' || github.event_name == 'workflow_dispatch')", job)
        pr = dict(number=1, url="https://github.com/org/repo/pull/1", headRefOid="abcd1234",
                  headRefName="child",
                  mergeable="MERGEABLE", mergeStateStatus="CLEAN", baseRefName="parent",
                  statusCheckRollup=[dict(name="Integrated provider inventories", conclusion="SUCCESS")])

        def table():
            return render(dict(at="now", pull_requests=[summarize(pr)]))

        self.assertIn("off PR path", table())
        pr["baseRefName"] = "main"
        self.assertIn("off PR path", table())
        verdict = dict(workflowName="Nightly Tests", name="Required nightly verdict")
        pr["statusCheckRollup"].extend([dict(verdict, conclusion="SUCCESS"),
                                       dict(verdict, status="QUEUED")])
        self.assertIn("passed ×1, pending ×1", table())
        pr["statusCheckRollup"][-1]["conclusion"] = "FAILURE"
        self.assertIn("failed ×1", table())

    def _write(
        self,
        root: Path,
        results: list[dict],
        summary: dict | None = None,
        regression_fast: dict | None = None,
        capability_evidence: dict | None = None,
    ) -> Path:
        counts = {
            "total": len(results),
            "passed": sum(row["status"] == "pass" for row in results),
            "failed": sum(row["status"] == "fail" for row in results),
            "skipped": sum(row["status"] == "skip" for row in results),
            "timeout": sum(row["status"] == "timeout" for row in results),
        }
        path = root / "latest.json"
        payload = {
            "timestamp": "2026-09-06T12:00:00+00:00",
            "event": "local",
            "summary": summary or counts,
            "results": results,
            "capability_evidence": capability_evidence or _evidence(),
        }
        if regression_fast is not None:
            payload["regression_fast"] = regression_fast
        path.write_text(
            json.dumps(payload),
            encoding="utf-8",
        )
        return path

    def test_failed_family_cannot_hide_behind_green_summary(self):
        verifier = _load_verifier()
        with tempfile.TemporaryDirectory() as tmp:
            good = {"family_id": "good", "status": "PASS"}
            for bad in (good, {"family_id": "bad", "status": "FAIL"},
                        {"family_id": "bad", "status": "PASS", "contract_status": "FAIL"}):
                path = self._write(Path(tmp), [{"name": "tests", "status": "pass"}],
                    regression_fast={"status": "pass", "summary_path": "summary.json",
                                     "family_rows": [good, bad]})
                errors = verifier.verify_report(path, fast_regression_required=True)
                self.assertTrue(any("family" in e for e in errors), errors)

    def test_green_summary_cannot_hide_missing_or_invalid_evidence(self):
        verifier = _load_verifier()
        with tempfile.TemporaryDirectory() as tmp:
            for subtests, message in [
                ([dict(name="Q4", status="pass", max_diff=0.01, tolerance=0.001)], "invalid passing"),
                ([dict(name="Q4", status="pass", max_diff=True, tolerance=1)], "invalid passing"),
                ([dict(name="Q4", status="pass", max_diff=float("nan"))], "invalid passing"),
                ([dict(name="A", status="not_tested", evidence_kind="test_execution")], "required oracle"),
                ([], "missing planned"),
            ]:
                row = dict(name="A", status="pass", execution_kind="python", execution_id="case",
                           execution_args=["test_A"], sub_tests=subtests)
                path = self._write(Path(tmp), [row])
                payload = json.loads(path.read_text())
                payload["selection"] = dict(require_executed=True, expected_executions=[
                    dict(kind="python", id="case", args=["test_A" if subtests else "test_B"])])
                path.write_text(json.dumps(payload))
                errors = verifier.verify_report(path)
                self.assertTrue(any(message in error for error in errors), errors)

    def test_skip_only_and_inflated_case_counts_are_rejected(self):
        verifier = _load_verifier()
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), [{"name": "optional", "status": "skip"}])
            self.assertIn("no passing nightly execution", verifier.verify_report(path))
            path = self._write(Path(tmp), [{"name": "suite", "status": "pass"}])
            data = json.loads(path.read_text())
            data["summary"]["sub_tests_passed"] = 8
            path.write_text(json.dumps(data))
            self.assertIn("subtest summary mismatch for passed", verifier.verify_report(path))

    def test_clean_report_passes(self) -> None:
        verifier = _load_verifier()
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), [{"name": "contracts", "status": "pass"}])
            self.assertEqual(verifier.verify_report(path), [])

    def test_collects_failures_timeouts_and_failed_subtests(self) -> None:
        verifier = _load_verifier()
        rows = [
            {"name": "lowering", "status": "fail"},
            {"name": "audio", "status": "timeout"},
            {
                "name": "provider matrix",
                "status": "pass",
                "sub_tests": [{"name": "nvfp4", "status": "fail"}],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            errors = verifier.verify_report(self._write(Path(tmp), rows))
        self.assertTrue(any("lowering: fail" in error for error in errors))
        self.assertTrue(any("audio: timeout" in error for error in errors))
        self.assertTrue(any("failed subtest nvfp4" in error for error in errors))

    def test_measured_nonblocking_diagnostic_keeps_failed_status(self) -> None:
        verifier = _load_verifier()
        case = {
            "case_id": "audio.phase-known-mismatch",
            "name": "raw phase through source convolution",
            "status": "fail",
            "max_diff": 0.1601,
            "tolerance": 5e-5,
            "metadata": {
                "gate": "diagnostic",
                "blocking": False,
                "reason": "The connected source graph is still under development",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), [{"name": "audio", "status": "pass",
                                           "sub_tests": [case]}])
            self.assertEqual(verifier.verify_report(path), [])
            case["metadata"]["reason"] = ""
            errors = verifier.verify_report(self._write(Path(tmp), [
                {"name": "audio", "status": "pass", "sub_tests": [case]}]))
            self.assertTrue(any("failed subtest raw phase" in error for error in errors))

    def test_rejects_duplicate_cases_and_performance_only_numerical_pass(self) -> None:
        verifier = _load_verifier()
        rows = [
            {
                "name": "kernel report",
                "status": "pass",
                "sub_tests": [
                    {
                        "case_id": "gemm.shape-1.avx2",
                        "name": "AVX2",
                        "status": "pass",
                        "evidence_kind": "performance",
                    },
                    {
                        "case_id": "gemm.shape-1.avx2",
                        "name": "AVX2 duplicate",
                        "status": "not_tested",
                        "evidence_kind": "performance",
                    },
                    {
                        "case_id": "vision.measurement",
                        "name": "vision measurement",
                        "status": "pass",
                        "evidence_kind": "numerical_measurement",
                    },
                ],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            errors = verifier.verify_report(self._write(Path(tmp), rows))
        self.assertTrue(any("duplicate subtest case ID" in error for error in errors))
        self.assertTrue(any("uncertified subtest AVX2 claims" in error for error in errors))
        self.assertTrue(
            any("uncertified subtest vision measurement claims" in error for error in errors)
        )

    def test_rejects_stale_and_inconsistent_report(self) -> None:
        verifier = _load_verifier()
        rows = [{"name": "contracts", "status": "pass"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), rows, {"total": 99})
            errors = verifier.verify_report(path, not_before_epoch=2_000_000_000)
        self.assertTrue(any("predates" in error for error in errors))
        self.assertTrue(any("summary total mismatch" in error for error in errors))

    def test_required_fast_regression_needs_current_summary_evidence(self) -> None:
        verifier = _load_verifier()
        rows = [{"name": "contracts", "status": "pass"}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = verifier.verify_report(
                self._write(root, rows), fast_regression_required=True
            )
            failed = verifier.verify_report(
                self._write(
                    root,
                    rows,
                    regression_fast={
                        "status": "fail",
                        "summary_path": "",
                        "family_rows": [],
                    },
                ),
                fast_regression_required=True,
            )
            bad_ir = verifier.verify_report(
                self._write(root, rows, regression_fast={
                    "status": "pass", "summary_path": "run/summary.json",
                    "family_rows": [{"family_id": "qwen38", "status": "PASS",
                                     "visualizer_status": "FAIL"}],
                }), fast_regression_required=True,
            )
            self.assertTrue(any("family did not pass" in error for error in bad_ir))
            passed = verifier.verify_report(
                self._write(
                    root,
                    rows,
                    regression_fast={
                        "status": "pass",
                        "summary_path": "build/regression-reports/run/summary.json",
                        "family_rows": [{"family_id": "qwen38", "status": "PASS"}],
                    },
                ),
                fast_regression_required=True,
            )
        self.assertTrue(any("payload is missing" in error for error in missing))
        self.assertTrue(any("payload status: fail" in error for error in failed))
        self.assertTrue(any("summary path is missing" in error for error in failed))
        self.assertTrue(any("no family rows" in error for error in failed))
        self.assertEqual(passed, [])

    def test_required_capability_must_execute_and_pass_on_pull_request(self) -> None:
        verifier = _load_verifier()
        evidence = _evidence("pull_request")
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), [{"name": "contracts", "status": "pass"}], capability_evidence=evidence)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["event"] = "pull_request"
            path.write_text(json.dumps(payload), encoding="utf-8")
            errors = verifier.verify_report(path)
        self.assertTrue(any("required capability qwen38-dense" in error for error in errors))

    def test_all_registered_pull_request_capabilities_can_satisfy_verdict(self) -> None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        targets = {
            case["entrypoint"]["target"]
            for case in manifest["cases"]
            if "pull_request" in case["schedule"]["events"]
        }
        executions = [
            {
                "name": target,
                "status": "pass",
                "duration_sec": 1.0,
                "execution_kind": "make",
                "execution_id": target,
            }
            for target in targets
        ]
        evidence = _evidence("pull_request", executions)
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                Path(tmp),
                executions,
                capability_evidence=evidence,
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["event"] = "pull_request"
            path.write_text(json.dumps(payload), encoding="utf-8")
            errors = _load_verifier().verify_report(path)
        self.assertEqual(errors, [])

    def test_capability_summary_mismatch_and_report_errors_fail_verdict(self) -> None:
        verifier = _load_verifier()
        evidence = _evidence()
        evidence["summary"]["total"] = 9
        evidence["errors"] = ["manifest could not be loaded"]
        with tempfile.TemporaryDirectory() as tmp:
            errors = verifier.verify_report(
                self._write(
                    Path(tmp),
                    [{"name": "contracts", "status": "pass"}],
                    capability_evidence=evidence,
                )
            )
        self.assertTrue(any("manifest could not be loaded" in error for error in errors))
        self.assertTrue(any("capability summary total mismatch" in error for error in errors))

    def test_capability_pass_requires_matching_executed_result(self) -> None:
        evidence = _evidence()
        row = evidence["cases"][0]
        row.update({"status": "pass", "selected": False, "executed": False, "execution": None})
        evidence["summary"]["passed"] += 1
        evidence["summary"]["not_tested"] -= 1

        with tempfile.TemporaryDirectory() as tmp:
            errors = _load_verifier().verify_report(
                self._write(
                    Path(tmp),
                    [{"name": "contracts", "status": "pass"}],
                    capability_evidence=evidence,
                )
            )

        self.assertTrue(any("unselected evidence must be not_tested" in error for error in errors))

    def test_capability_execution_must_match_registered_arguments(self) -> None:
        result = {
            "name": "Laguna long context",
            "status": "pass",
            "duration_sec": 1.0,
            "error_msg": "",
            "execution_kind": "make",
            "execution_id": "certify-v8-long-context",
            "execution_args": ["--models", "laguna_s_2_1"],
        }
        evidence = _evidence("local", [result])
        row = next(item for item in evidence["cases"] if item["id"] == "laguna-s.long-context")
        row["execution"]["args"] = ["--models", "qwen38_27b"]

        with tempfile.TemporaryDirectory() as tmp:
            errors = _load_verifier().verify_report(
                self._write(Path(tmp), [result], capability_evidence=evidence)
            )

        self.assertTrue(any("execution identity differs" in error for error in errors))
        self.assertTrue(any("no matching nightly result" in error for error in errors))

    def test_workflow_collects_evidence_before_required_verdict(self) -> None:
        workflow = (ROOT / ".github" / "workflows" / "nightly.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("name: Required nightly verdict", workflow)
        nightly_start = workflow.index("- name: Run Nightly Test Suite")
        upload_start = workflow.index("- name: Upload test results")
        verdict_start = workflow.index("- name: Enforce nightly required verdict")
        nightly_block = workflow[nightly_start:workflow.index("- name: Attach Nightly Summaries")]
        self.assertIn("continue-on-error: true", nightly_block)
        self.assertIn("set -o pipefail", nightly_block)
        self.assertNotIn("--no-fail", nightly_block)
        attach_block = workflow[
            workflow.index("- name: Attach Nightly Summaries"):upload_start
        ]
        self.assertIn("elif requested:", attach_block)
        self.assertLess(nightly_start, upload_start)
        self.assertLess(upload_start, verdict_start)


if __name__ == "__main__":
    unittest.main()
