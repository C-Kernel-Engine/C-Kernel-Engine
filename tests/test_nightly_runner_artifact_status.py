#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/nightly_runner.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("nightly_runner_artifact_test", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NightlyArtifactStatusTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "browser report requires Node")
    def test_failure_export_distinguishes_unexecuted_cases(self):
        suite = {"name": "attention", "status": "fail", "sub_tests": [
            {"name": "correct", "status": "pass"}, {"name": "capture", "status": "not_tested"},
            {"name": "reduction", "status": "fail"}]}
        data = {"run_identity": {"repository_commit": "abc123"}, "results": [suite]}
        for folder in ("docs/site/_pages", "docs/site"):
            html = (ROOT / folder / "test-report.html").read_text()
            function = html[html.index("function buildFailureReport()"):html.index("function copyFailedTests()")]
            program = ("const window={__ckReportData:" + json.dumps(data) + "}, location={href:'local'};\n"
                       + function + "console.log(buildFailureReport().text)")
            text = subprocess.check_output(["node", "-e", program], text=True)
            self.assertIn("1/3 sub-tests passed. 1 not tested.", text)
            self.assertNotIn("✗ capture", text)
            self.assertIn("✗ reduction", text)
            self.assertIn("abc123", text)

    @unittest.skipUnless(shutil.which("node"), "browser report requires Node")
    def test_report_explains_timeouts_and_exports_rerun_targets(self):
        data = {
            "summary": {"passed": 621, "failed": 0, "timeout": 2, "skipped": 50, "total": 673},
            "results": [
                {"name": target, "status": "timeout", "error_msg": "Timed out after 900s",
                 "execution_kind": "make", "execution_id": target, "execution_args": []}
                for target in ("v8-kernel-map-contracts", "test-architecture-contracts")
            ] + [{"name": "absent", "status": "skip"}],
        }
        for folder in ("docs/site/_pages", "docs/site"):
            html = (ROOT / folder / "test-report.html").read_text()
            functions = html[html.index("function buildFailureReport()"):html.index("function copyFailedTests()")]
            program = """
const data = JSON.parse(process.argv[1]);
const window = {__ckReportData: data}, location = {href: 'local'};
const nodes = {}, document = {
  createElement: () => ({}),
  getElementById: id => nodes[id] ||= {
    replaceChildren() { this.childElementCount = 0; },
    appendChild() { this.childElementCount++; }
  }
};
const capabilityEvidenceIntegrity = () => ({complete:true}), countRequiredCapabilityFailures = () => 0;
""" + functions + """
renderSuiteStatus(data);
const report = buildFailureReport();
if (suiteRerunCommand({execution_kind:'make', execution_id:'bad;cmd'})) throw Error('unsafe target');
console.log(JSON.stringify([nodes, report]));
"""
            nodes, report = json.loads(subprocess.check_output(["node", "-e", program, json.dumps(data)]))
            self.assertEqual(nodes["overall-status"]["textContent"], "2 TIMED OUT")
            self.assertEqual(nodes["timeout-count"]["textContent"], 2)
            self.assertEqual(nodes["skipped-count"]["textContent"], 50)
            self.assertEqual(nodes["suite-problems"]["childElementCount"], 2)
            self.assertEqual(report["count"], 2)
            self.assertIn("0 failed / 2 timed out / 50 skipped / 673 total", report["text"])
            self.assertEqual(report["text"].count("Timed out after 900s"), 2)
            self.assertIn("make v8-kernel-map-contracts", report["text"])
            self.assertIn("make test-architecture-contracts", report["text"])
            self.assertNotIn("absent", report["text"])

    def test_pytest_registry_preserves_case_verdicts_and_rejects_noop_success(self) -> None:
        runner = _load_runner()
        suite = runner.TestSuite("Scoped pytest", "inference", SCRIPT, pytest=True)
        for output, returncode, expected in (
            ("model.py::test_real SKIPPED (assets) [100%]\n", 0, "skip"),
            ("model.py::test_contract PASSED [ 50%]\nmodel.py::test_real SKIPPED [100%]\n", 0, "pass"),
            ("model.py::test_contract FAILED [100%]\n", 1, "fail"),
            ("", 0, "fail"),
        ):
            with self.subTest(expected=expected, output=output):
                completed = subprocess.CompletedProcess([], returncode, stdout=output, stderr="")
                with mock.patch.object(runner.subprocess, "run", return_value=completed) as run:
                    result = runner.run_python_test(suite)
                self.assertEqual(run.call_args.args[0][2:4], ["-m", "pytest"])
                self.assertEqual(result.status, expected)

    def test_local_prepare_records_build_failure_and_physical_affinity_jobs(self) -> None:
        runner = _load_runner()
        completed = subprocess.CompletedProcess(
            ["make", "-j8"], 2, stdout="compiler output", stderr="compile failed"
        )
        with mock.patch.object(runner.os, "sched_getaffinity", return_value=set(range(8))):
            with mock.patch.object(runner.subprocess, "run", return_value=completed) as run:
                result = runner.prepare_local_build()
        self.assertEqual(result.status, "fail")
        self.assertEqual(result.execution_args, ["-j8"])
        self.assertEqual(result.error_msg, "make exited 2")
        run.assert_called_once_with(
            ["make", "-j8"],
            cwd=runner.ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=1800,
        )

    def test_json_report_records_the_runner_python(self) -> None:
        runner = _load_runner()
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "nightly.json"
            selection = {
                "mode": "quick",
                "expected_executions": [{"kind": "python", "id": "fixture", "args": []}],
            }
            with mock.patch.object(
                runner, "capture_runner_hardware", return_value={"available": False}
            ):
                with mock.patch.dict(
                    runner.os.environ, {"CK_IDLE_NIGHTLY_ATTEMPT": "attempt-1"}
                ):
                    with mock.patch.object(runner, "_repository_commit", return_value="a" * 40):
                        runner.save_json_report(
                            [], report, datetime(2026, 8, 26, 1, 2, 3), selection=selection
                        )
            payload = json.loads(report.read_text(encoding="utf-8"))

        self.assertEqual(payload["runner_python"]["executable"], sys.executable)
        self.assertTrue(payload["runner_python"]["version"])
        self.assertEqual(payload["run_identity"]["attempt_id"], "attempt-1")
        self.assertEqual(payload["run_identity"]["repository_commit"], "a" * 40)
        self.assertEqual(payload["selection"], selection)

    def test_json_report_maps_existing_results_to_current_capability_evidence(self) -> None:
        runner = _load_runner()
        results = [
            runner.TestResult(
                "Cohere/Laguna contracts",
                "inference",
                "pass",
                1.0,
                execution_kind="make",
                execution_id="test-v8-cohere-laguna-contracts",
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "nightly.json"
            with mock.patch.object(
                runner, "capture_runner_hardware", return_value={"available": False}
            ):
                runner.save_json_report(results, report, datetime(2026, 8, 26, 1, 2, 3))
            payload = json.loads(report.read_text(encoding="utf-8"))

        rows = {row["id"]: row for row in payload["capability_evidence"]["cases"]}
        self.assertEqual(rows["cohere2.compiler-circuit"]["status"], "pass")
        self.assertEqual(rows["laguna.compiler-circuit"]["status"], "pass")
        self.assertEqual(rows["qwen38-dense.storage-lowering"]["status"], "not_tested")

    def test_makefile_reuses_primary_checkout_venv_from_linked_worktree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "primary"
            shared_python = primary / ".venv" / "bin" / "python"
            shared_python.parent.mkdir(parents=True)
            shared_python.touch()
            command = [
                "make",
                "--no-print-directory",
                f"CK_LOCAL_VENV_PYTHON={primary / 'missing-python'}",
                f"CK_GIT_COMMON_DIR={primary / '.git'}",
                '--eval=print-python: ; @printf "%s\\n" "$(PYTHON)"',
                "print-python",
            ]
            # Scrub PYTHON from the inherited environment: the nightly runner
            # exports PYTHON=<its interpreter>, and the Makefile's `PYTHON ?=`
            # would then yield to it instead of resolving the primary
            # checkout's venv — which is exactly what this test verifies.
            env = {k: v for k, v in os.environ.items() if k != "PYTHON"}
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.splitlines()[-1], str(shared_python))

    def test_gelu_report_preserves_measured_error_and_tolerance(self):
        runner = _load_runner()
        # Exercise the producer and the nightly parser together. Both rounding
        # the 0.15 limit down and rounding a near-boundary error can flip a gate.
        report = subprocess.check_output(
            [sys.executable, "-c", """
# Reporting alone needs neither tensor operations nor a Torch installation.
import sys, types
sys.modules["torch"] = types.SimpleNamespace(Tensor=object)
from test_utils import TestReport, TestResult
report = TestReport("GELU Backward", shape="N=4096")
report.add_result(TestResult("Fast (sigmoid)", True, 0.115, 0.15))
report.add_result(TestResult("OverLimit", True, 0.15000001, 0.15))
report.print_report()
"""], cwd=ROOT / "unittest", text=True)
        cases = runner.parse_sub_tests(report)
        self.assertEqual(len(cases), 2)
        self.assertEqual((cases[0].max_diff, cases[0].tolerance), (0.115, 0.15))
        self.assertFalse(runner.blocking_case(cases[:1]))
        self.assertIn("OverLimit", runner.blocking_case(cases))

    def test_dashboard_reuses_only_successful_same_run_map_gate(self):
        runner = _load_runner()
        dashboard = runner.MAKE_TARGETS["v8_architecture_contracts"]
        gate = runner.MAKE_TARGETS["v8_kernel_map_contracts"]
        self.assertEqual(gate["timeout_sec"], dashboard["timeout_sec"])
        self.assertGreater(gate["timeout_sec"], 900)
        for status in ("pass", "timeout", "skip", "fail", None):
            prior = [] if status is None else [mock.Mock(
                execution_kind="make", execution_id=gate["target"], execution_args=[], status=status)]
            completed = subprocess.CompletedProcess([], 0, stdout="", stderr="")
            with mock.patch.object(runner.subprocess, "run", return_value=completed) as run:
                runner.run_make_target(dashboard, prior_results=prior)
            flags = ["-o", gate["target"]] if status == "pass" else []
            self.assertEqual(run.call_args.args[0], ["make", *flags, dashboard["target"]])
            self.assertEqual(run.call_args.kwargs["timeout"], dashboard["timeout_sec"])

    def test_map_timeout_preserves_bounded_public_progress_only(self):
        runner = _load_runner()
        gate = runner.MAKE_TARGETS["v8_kernel_map_contracts"]
        error = subprocess.TimeoutExpired("make", gate["timeout_sec"], output=b"x" * 50000 + b"last test", stderr=b"detail")
        with mock.patch.object(runner.subprocess, "run", side_effect=error):
            result = runner.run_make_target(gate)
            private = runner.run_make_target(dict(gate, redact_output=True))
        self.assertEqual(result.status, "timeout")
        self.assertLessEqual(len(result.stdout), runner.FAIL_STDOUT_CHARS)
        self.assertTrue(result.stdout.endswith("last test"))
        self.assertEqual(result.stderr, "detail")
        self.assertFalse(private.stdout or private.stderr)

    def test_make_target_inherits_the_runner_python(self) -> None:
        runner = _load_runner()
        target = {
            "name": "interpreter contract",
            "category": "inference",
            "target": "fake-target",
            "timeout_sec": 10,
            "env": {"PYTHON": "/tmp/wrong-python", "CK_TEST_FLAG": "1"},
        }
        completed = subprocess.CompletedProcess(
            ["make", "fake-target"], 0, stdout="", stderr=""
        )
        with mock.patch.object(runner.subprocess, "run", return_value=completed) as run:
            result = runner.run_make_target(target)

        self.assertEqual(result.status, "pass")
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["PYTHON"], sys.executable)
        self.assertEqual(env["CK_TEST_FLAG"], "1")
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], str(ROOT))

    def test_xeon_cache_refuses_nonempty_unmarked_directory(self) -> None:
        runner = _load_runner()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir()
            retained = cache / "private-weight.gguf"
            retained.write_text("do not delete", encoding="utf-8")
            with self.assertRaises(ValueError):
                runner._prune_xeon_sweep_cache(cache)
            self.assertTrue(retained.exists())

    def test_xeon_cache_prunes_only_sentinel_marked_children(self) -> None:
        runner = _load_runner()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = runner._prepare_xeon_sweep_cache(root / "managed")
            disposable = cache / "downloaded-model" / "weights.bump"
            disposable.parent.mkdir()
            disposable.write_text("temporary", encoding="utf-8")
            private = root / "private-corpus" / "image01.png"
            private.parent.mkdir()
            private.write_text("private", encoding="utf-8")

            runner._prune_xeon_sweep_cache(cache)

            self.assertFalse(disposable.exists())
            self.assertTrue(private.exists())
            self.assertTrue((cache / runner.XEON_SWEEP_CACHE_SENTINEL).exists())

    def test_private_corpus_output_is_redacted_from_nightly_result(self) -> None:
        runner = _load_runner()
        private_path = "/confidential/corpus/customer-01.png"
        target = {
            "name": "private corpus",
            "category": "parity",
            "target": "fake-private",
            "timeout_sec": 10,
            "redact_output": True,
        }
        completed = subprocess.CompletedProcess(
            ["make", "fake-private"],
            1,
            stdout=f"processing {private_path}\n",
            stderr=f"failure for {private_path}\n",
        )
        with mock.patch.object(runner.subprocess, "run", return_value=completed):
            result = runner.run_make_target(target)
        serialized = f"{result.stdout}\n{result.stderr}\n{result.error_msg}"
        self.assertNotIn(private_path, serialized)
        self.assertIn("Private corpus lane failed", result.error_msg)

    def test_local_model_path_avoids_remote_download_disk_reservation(self) -> None:
        runner = _load_runner()
        target = {
            "sweep_storage": {
                "required_gb": 45,
                "model_env": "V8_QWEN36_MODEL",
            }
        }
        with mock.patch.dict(
            runner.os.environ,
            {"V8_QWEN36_MODEL": "/local/runtime"},
            clear=False,
        ):
            self.assertEqual(runner._sweep_required_bytes(target), 1 << 30)
        with mock.patch.dict(
            runner.os.environ,
            {"V8_QWEN36_MODEL": "hf://repo/model.gguf"},
            clear=False,
        ):
            self.assertEqual(runner._sweep_required_bytes(target), 45 * (1 << 30))

    def test_xeon_e2e_profile_registers_real_artifact_lanes(self) -> None:
        runner = _load_runner()
        profile = runner.NIGHTLY_PROFILES["xeon-e2e"]
        expected = {
            "v8_qwen36_highmem",
            "v8_qwen3vl_vision_smoke",
            "qwen3vl_private_corpus_parity",
            "qwen36vl_private_corpus_parity",
            "qwen3vl_bf16_private_corpus_parity",
            "gemma4_private_corpus_parity",
            "v8_glm4_highmem",
            "v8_kimi_highmem",
            "v8_gemma4_highmem",
            "v8_xeon_decoder_family_sweep",
        }
        self.assertTrue(expected.issubset(profile))
        self.assertTrue(all(key in runner.MAKE_TARGETS for key in profile))
        qwen36vl = runner.MAKE_TARGETS["qwen36vl_private_corpus_parity"]
        self.assertEqual(
            qwen36vl["target"], "test-qwen36vl-private-corpus-parity-auto"
        )
        self.assertTrue(qwen36vl["redact_output"])
        self.assertEqual(qwen36vl["timeout_sec"], 21600)
        gemma4 = runner.MAKE_TARGETS["gemma4_private_corpus_parity"]
        self.assertEqual(
            gemma4["target"], "test-gemma4-private-corpus-parity-auto"
        )
        self.assertTrue(gemma4["redact_output"])
        self.assertEqual(gemma4["timeout_sec"], 21600)
        sweep = runner.MAKE_TARGETS["v8_xeon_decoder_family_sweep"]
        self.assertEqual(sweep["profile_only"], "xeon-e2e")

    def test_demo_readiness_profile_covers_models_and_private_ocr(self) -> None:
        runner = _load_runner()
        profile = runner.NIGHTLY_PROFILES["demo-readiness"]
        expected = {
            "v8_regression_fast",
            "v8_audio_contracts",
            "v8_cohere_laguna_contracts",
            "v8_qwen3vl_vision_smoke",
            "v8_gemma4_vision_smoke",
            "qwen3vl_private_corpus_parity",
            "qwen36vl_private_corpus_parity",
            "gemma4_private_corpus_parity",
            "v8_gemma4_highmem",
            "v8_nemotron9_highmem",
            "v8_glm4_highmem",
            "v8_kimi_highmem",
            "v8_qwen36_highmem",
        }
        self.assertTrue(expected.issubset(profile))
        self.assertTrue(all(key in runner.MAKE_TARGETS for key in profile))
        self.assertIn(
            "v8_instella_moe_circuit_contracts",
            runner.NIGHTLY_PROFILE_TESTS["demo-readiness"],
        )
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        runbook = (ROOT / "docs" / "site" / "_pages" / "v8-runbook.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("nightly-demo-readiness:", makefile)
        self.assertIn("--profile demo-readiness", makefile)
        self.assertIn("make nightly-demo-readiness", runbook)

    def test_markdown_report_preserves_fail_and_skip_reasons(self) -> None:
        runner = _load_runner()
        results = [
            runner.TestResult("decoder", "inference", "pass", 1.25),
            runner.TestResult("private OCR", "parity", "skip", 0.1, error_msg="not configured"),
            runner.TestResult("vision", "inference", "fail", 2.0, error_msg="hash mismatch"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "nested" / "report.md"
            runner.save_markdown_report(results, report, datetime(2026, 8, 25, 1, 2, 3))
            text = report.read_text(encoding="utf-8")
        self.assertIn("**Overall:** FAIL", text)
        self.assertIn("| SKIP | private OCR | parity | 0.1s | not configured |", text)
        self.assertIn("| FAIL | vision | inference | 2.0s | hash mismatch |", text)

    def test_profile_only_sweep_is_not_part_of_default_or_category_nightly(self) -> None:
        runner = _load_runner()
        default_targets = runner._select_make_targets()
        inference_targets = runner._select_make_targets(category="inference")
        self.assertNotIn("v8_xeon_decoder_family_sweep", default_targets)
        self.assertNotIn("v8_xeon_decoder_family_sweep", inference_targets)
        self.assertIn(
            "v8_xeon_decoder_family_sweep",
            runner.NIGHTLY_PROFILES["xeon-e2e"],
        )
        self.assertIn("v8_gemma4_highmem", default_targets)
        self.assertIn("v8_gemma4_highmem", inference_targets)
        self.assertEqual(
            runner.NIGHTLY_PROFILES["gemma4-e2e"],
            ["gemma4_private_corpus_parity", "v8_gemma4_highmem"],
        )
        gemma4 = runner.MAKE_TARGETS["v8_gemma4_highmem"]
        self.assertEqual(gemma4["status_artifact"], "build/v8_gemma4_certification/summary.json")

    def test_make_target_explicit_skip_is_not_reported_as_pass(self) -> None:
        runner = _load_runner()
        target = {
            "name": "private artifact gate",
            "category": "parity",
            "target": "fake-private-gate",
            "timeout_sec": 10,
        }
        completed = subprocess.CompletedProcess(
            ["make", "fake-private-gate"],
            0,
            stdout="SKIP: private corpus is not configured\n",
            stderr="",
        )
        with mock.patch.object(runner.subprocess, "run", return_value=completed):
            result = runner.run_make_target(target)
        self.assertEqual(result.status, "skip")
        self.assertEqual(result.error_msg, "SKIP: private corpus is not configured")

    def test_fresh_artifact_status_overrides_zero_exit(self) -> None:
        runner = _load_runner()
        target = {
            "name": "artifact gate",
            "category": "bf16",
            "target": "fake-gate",
            "timeout_sec": 10,
            "status_artifact": "build/fake/summary.json",
        }
        completed = subprocess.CompletedProcess(["make", "fake-gate"], 0, stdout="", stderr="")
        for artifact_status in ("pass", "skip", "fail"):
            with self.subTest(status=artifact_status):
                with mock.patch.object(runner.subprocess, "run", return_value=completed):
                    with mock.patch.object(
                        runner,
                        "_load_json_if_fresh",
                        return_value={"status": artifact_status},
                    ):
                        result = runner.run_make_target(target)
                self.assertEqual(result.status, artifact_status)

    def test_passing_artifact_cannot_mask_nonzero_process_exit(self) -> None:
        runner = _load_runner()
        target = {
            "name": "artifact gate",
            "category": "bf16",
            "target": "fake-gate",
            "timeout_sec": 10,
            "status_artifact": "build/fake/summary.json",
        }
        completed = subprocess.CompletedProcess(
            ["make", "fake-gate"], 1, stdout="", stderr="lowering failed"
        )
        with mock.patch.object(runner.subprocess, "run", return_value=completed):
            with mock.patch.object(
                runner, "_load_json_if_fresh", return_value={"status": "pass"}
            ):
                result = runner.run_make_target(target)
        self.assertEqual(result.status, "fail")

    def test_missing_required_status_artifact_fails(self) -> None:
        runner = _load_runner()
        target = {
            "name": "artifact gate",
            "category": "bf16",
            "target": "fake-gate",
            "timeout_sec": 10,
            "status_artifact": "build/fake/summary.json",
        }
        completed = subprocess.CompletedProcess(
            ["make", "fake-gate"], 0, stdout="", stderr=""
        )
        with mock.patch.object(runner.subprocess, "run", return_value=completed):
            with mock.patch.object(runner, "_load_json_if_fresh", return_value=None):
                result = runner.run_make_target(target)
        self.assertEqual(result.status, "fail")
        self.assertIn("Missing or stale required status artifact", result.error_msg)

    def test_malformed_required_status_artifact_fails(self) -> None:
        runner = _load_runner()
        target = {
            "name": "artifact gate",
            "category": "bf16",
            "target": "fake-gate",
            "timeout_sec": 10,
            "status_artifact": "build/fake/summary.json",
        }
        completed = subprocess.CompletedProcess(
            ["make", "fake-gate"], 0, stdout="", stderr=""
        )
        with mock.patch.object(runner.subprocess, "run", return_value=completed):
            with mock.patch.object(
                runner, "_load_json_if_fresh", return_value={"status": "unknown"}
            ):
                result = runner.run_make_target(target)
        self.assertEqual(result.status, "fail")
        self.assertIn("invalid status", result.error_msg)

    def test_methodical_qwen3vl_stage_lines_are_visible_subtests(self) -> None:
        runner = _load_runner()
        names = [
            "qwen3vl_checkpoint_coverage",
            "qwen3vl_circuit_codegen",
            "qwen3vl_frontend_mrope",
            "qwen3vl_attention_contract",
            "qwen3vl_q8_projection_matrix",
            "qwen3vl_eos_contract",
        ]
        output = "\n".join(
            f"{name} max_diff=0 tol=0 [PASS]" for name in names
        )
        parsed = runner.parse_sub_tests(output)
        self.assertEqual([row.name for row in parsed], names)
        self.assertTrue(all(row.status == "pass" for row in parsed))

    def test_repeated_kernel_labels_preserve_each_shape_and_verdict(self) -> None:
        runner = _load_runner()
        output = """
  TEST: GEMM small
  Shape: M=1, N=32, K=64
  Naive (parallel)  max_diff=2.0e-03  tol=1e-04  [FAIL]
  Naive (parallel)  10.0  5.0  2.00x
  TEST: GEMM large
  Shape: M=32, N=128, K=256
  Naive (parallel)  max_diff=0.0e+00  tol=1e-04  [PASS]
  Naive (parallel)  40.0  20.0  2.00x
"""
        parsed = runner.parse_sub_tests(output)
        self.assertEqual(len(parsed), 2)
        self.assertEqual([row.name for row in parsed], ["Naive (parallel)"] * 2)
        self.assertEqual([row.status for row in parsed], ["fail", "pass"])
        self.assertEqual(
            [row.configuration for row in parsed],
            ["M=1, N=32, K=64", "M=32, N=128, K=256"],
        )
        self.assertEqual(len({row.case_id for row in parsed}), 2)
        self.assertTrue(all(row.evidence_kind == "numerical_and_performance" for row in parsed))

    def test_timing_does_not_cross_identical_report_boundaries(self) -> None:
        runner = _load_runner()
        output = """
  TEST: GEMM
  Shape: M=1
  Kernel  max_diff=2.0e-03  tol=1e-04  [FAIL]
  TEST: GEMM
  Shape: M=1
  Kernel  max_diff=0.0e+00  tol=1e-04  [PASS]
  Kernel  10.0  5.0  2.00x
"""
        parsed = runner.parse_sub_tests(output)
        self.assertEqual(len(parsed), 2)
        self.assertEqual([row.status for row in parsed], ["fail", "pass"])
        self.assertIsNone(parsed[0].c_time_us)
        self.assertEqual(parsed[0].evidence_kind, "numerical")
        self.assertEqual(parsed[1].c_time_us, 5.0)
        self.assertEqual(parsed[1].evidence_kind, "numerical_and_performance")

    def test_vision_difference_without_verdict_is_not_certified(self) -> None:
        runner = _load_runner()
        parsed = runner.parse_sub_tests(
            "--- Testing vision_x ---\nMax diff: 100.0\n"
        )
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].status, "not_tested")
        self.assertEqual(parsed[0].evidence_kind, "numerical_measurement")
        self.assertEqual(parsed[0].max_diff, 100.0)
        self.assertIsNone(parsed[0].tolerance)

    def test_timing_only_subtest_is_not_numerically_certified(self) -> None:
        runner = _load_runner()
        parsed = runner.parse_sub_tests("FastKernel  10.0  5.0  2.00x\n")
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].status, "not_tested")
        self.assertEqual(parsed[0].evidence_kind, "performance")
        self.assertIsNone(parsed[0].max_diff)
        self.assertIsNone(parsed[0].tolerance)

        result = runner.TestResult(
            "Performance fixture", "kernels", "pass", 0.1, sub_tests=parsed
        )
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "nightly.json"
            with mock.patch.object(
                runner, "capture_runner_hardware", return_value={"available": False}
            ):
                runner.save_json_report(
                    [result], report, datetime(2026, 9, 13, 1, 2, 3)
                )
            payload = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(payload["summary"]["sub_tests_passed"], 0)
        self.assertEqual(payload["summary"]["sub_tests_not_tested"], 1)

    def test_phase_status_prevents_q8_pass_from_masking_bf16_skip(self) -> None:
        runner = _load_runner()
        target = {
            "name": "BF16 artifact gate",
            "category": "bf16",
            "target": "fake-gate",
            "timeout_sec": 10,
            "status_artifact": "build/fake/summary.json",
            "status_phase": "bf16_pytorch",
        }
        artifact = {
            "status": "pass",
            "phases": {
                "q8_mmproj_llamacpp": {"status": "pass"},
                "bf16_pytorch": {
                    "status": "skip",
                    "reason": "missing BF16 checkpoint",
                },
            },
        }
        completed = subprocess.CompletedProcess(
            ["make", "fake-gate"], 0, stdout="", stderr=""
        )
        with mock.patch.object(runner.subprocess, "run", return_value=completed):
            with mock.patch.object(
                runner, "_load_json_if_fresh", return_value=artifact
            ):
                result = runner.run_make_target(target)
        self.assertEqual(result.status, "skip")
        self.assertEqual(result.error_msg, "missing BF16 checkpoint")

    def test_nightly_vision_target_reports_the_q8_artifact_phase(self) -> None:
        runner = _load_runner()
        target = runner.MAKE_TARGETS["v8_vision_encoder_accuracy"]
        self.assertEqual(target["category"], "parity")
        self.assertEqual(target["status_phase"], "q8_mmproj_llamacpp")

    def test_scheduled_vision_gate_matches_prepared_artifact_and_runner_size(self) -> None:
        workflow = (ROOT / ".github" / "workflows" / "nightly.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn('echo "V8_VISION_ENCODER_MODE=q4"', workflow)
        self.assertIn("vision_threads=$(nproc)", workflow)
        self.assertIn('echo "V8_VISION_ENCODER_THREADS=${vision_threads}"', workflow)
        self.assertIn("build/vision_encoder_accuracy/**", workflow)


if __name__ == "__main__":
    unittest.main()


def test_capability_selection_fails_if_suites_pass_without_named_children(tmp_path):
    runner = _load_runner()
    path = tmp_path / "components.json"
    def empty_success(suite, **kwargs):
        return runner.TestResult(name=suite.name, category=suite.category,
                                 status="pass", duration_sec=0.1)

    with mock.patch.object(sys, "argv", ["nightly_runner.py", "--capability-components",
                                         "--json", str(path)]), \
            mock.patch.object(runner, "run_python_test", side_effect=empty_success):
        assert runner.main() == 1
    report = json.loads(path.read_text())
    assert report["summary"]["passed"] == 12
    assert report["capability_evidence"]["summary"]["passed"] == 0
