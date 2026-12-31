"""Failure isolation and shared kernel-map/nightly selection regressions."""
import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nightly_runner as nightly
import tests.test_v8_audio_adaptive_layer_norm_oracle as adaln


class KernelOracleReportingTest(unittest.TestCase):
    def test_zero_exit_cannot_hide_a_failed_case(self):
        suite = nightly.TEST_SUITES["tts_adaptive_layer_norm_live"]
        for text in ("projection  max_diff=nan  tol=0.01  [PASS]",
                     "projection  max_diff=0.4  tol=0.01  [PASS]",
                     "projection  max_diff=0.4  tol=0.01  [FAIL]"):
            completed = types.SimpleNamespace(returncode=0, stdout=text + "\n",
                                              stderr="Ran 1 test in 0.1s\nOK\n")
            with mock.patch.object(nightly.subprocess, "run", return_value=completed):
                self.assertEqual(nightly.run_python_test(suite).status, "fail")
                target = dict(name="probe", target="probe", timeout_sec=5, category="kernels")
                self.assertEqual(nightly.run_make_target(target).status, "fail")

    def test_performance_requires_one_native_metric(self):
        target = nightly.BENCH_TARGETS["bench_gemm"]
        for text, expected in [("PyTorch: 200 GFLOPS\nCK Native: 14.25 GFLOPS", 14.25),
                               ("PyTorch: 200 GFLOPS", None), ("CK Native: 0 GFLOPS", None),
                               ("CK Native: 1 GFLOPS\nCK Native: 2 GFLOPS", None)]:
            completed = types.SimpleNamespace(returncode=0, stdout=text, stderr="")
            with mock.patch.object(nightly.subprocess, "run", return_value=completed):
                result = nightly.run_make_target(target)
            self.assertEqual(result.status, "fail" if expected is None else "pass")
            self.assertEqual(result.perf_metric, expected)

    def test_baseline_keeps_unrelated_results_and_rejects_invalid_runs(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                nightly, "BASELINE_FILE", Path(tmp) / "baseline.json") as path:
            path.write_text('{"other": {"perf": 10}}')
            case = nightly.TestResult("selected", "bench", "pass", 1., perf_metric=3.5)
            nightly.save_baseline([case])
            self.assertEqual(nightly.load_baseline()["other"], {"perf": 10})
            previous = path.read_bytes()
            for status, value in [("fail", 5.), ("pass", float("inf")), ("pass", None)]:
                case.status, case.perf_metric = status, value
                with self.assertRaises(ValueError):
                    nightly.save_baseline([case])
                self.assertEqual(path.read_bytes(), previous)

    def test_merge_rejects_empty_or_truncated_requested_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary, extra = root / "main.json", root / "nightly-report.json"
            identity = {"repository_commit": "same"}
            for rows in ([], [dict(name="first", status="pass", duration_sec=1.,
                                  execution_kind="python", execution_id="first")]):
                primary.write_text(json.dumps(dict(run_identity=identity, summary={}, results=[])))
                extra.write_text(json.dumps(dict(run_identity=identity, results=rows,
                    selection=dict(expected_executions=[dict(kind="python", id="second")]))))
                self.assertEqual(nightly.merge_environment_reports(primary, root, 1), 1)

    def test_registered_multicase_diagnostics_preserve_named_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "noisy_cases.py"
            probe.write_text(
                "import os, unittest\n"
                "class Probe(unittest.TestCase):\n"
                "    def test_first(self): os.write(2, b'native warning')\n"
                "    def test_second(self): os.write(2, b'reduction gap\\n')\n"
                "    def test_skipped(self): self.skipTest('missing fixture')\n"
                "    def test_failed(self): self.fail('real failure')\n"
            )
            suite = nightly.TestSuite("noisy", "inference", probe,
                unittest_targets=tuple("noisy_cases.Probe.test_" + name
                                       for name in ("first", "second", "skipped")))
            with mock.patch.dict(os.environ, PYTHONPATH=tmp):
                result = nightly.run_python_test(suite)
                self.assertEqual(result.status, "pass", result.error_msg)
                self.assertEqual([(row.case_id, row.status) for row in result.sub_tests], [
                    ("noisy_cases.Probe.test_first", "pass"),
                    ("noisy_cases.Probe.test_second", "pass"),
                    ("noisy_cases.Probe.test_skipped", "not_tested"),
                ])
                suite.unittest_targets = ("noisy_cases.Probe",)
                failed = nightly.run_python_test(suite)
                self.assertEqual(failed.status, "fail")
                self.assertIn(("noisy_cases.Probe.test_failed", "fail"),
                              [(row.case_id, row.status) for row in failed.sub_tests])

    def test_single_unittest_with_interleaved_native_output(self):
        trace = ("test_rows (suite.Model.test_rows) ... [transformers] loading model\n"
                 "ok\n\n-----\nRan 1 test in 1.2s\n\nOK\n")
        self.assertEqual([case.case_id for case in nightly.parse_unittest_cases(trace)],
                         ["suite.Model.test_rows"])
        self.assertFalse(nightly.parse_unittest_cases(trace.replace("Ran 1 test", "Ran 2 tests")))
        self.assertFalse(nightly.parse_unittest_cases(trace.replace("OK\n", "OK (skipped=1)\n")))

    def test_hosted_gap_requires_exact_registered_invocation_and_local_case_pass(self):
        key = "tts_kokoro_whisper_roundtrip"
        args = list(nightly.TEST_SUITES[key].unittest_targets)
        case = dict(case_id=args[-1], status="not_tested", evidence_kind="test_execution")
        row = dict(execution_kind="python", execution_id=key, execution_args=args,
                   status="pass", sub_tests=[case])
        report = dict(run_identity=dict(github_run_id="42", repository_commit="a" * 40),
                      results=[row, dict(row, execution_args=["unknown"])])
        gaps, unselected = nightly.github_coverage_gaps(report)
        self.assertEqual(gaps[key]["case_ids"], [args[-1]])
        self.assertEqual(len(unselected), 1)
        result = nightly.TestResult("audio", "inference", "pass", 0)
        result.sub_tests.append(nightly.SubTestResult("other", "pass", case_id=args[0],
                                                    evidence_kind="test_execution"))
        nightly.check_replayed_cases(result, gaps[key]["case_ids"])
        self.assertEqual(result.status, "skip")
        self.assertIn(args[-1], result.error_msg)
        row["sub_tests"] = []
        self.assertFalse(nightly.github_coverage_gaps(report)[0])
        row["status"] = "skip"
        self.assertIn(key, nightly.github_coverage_gaps(report)[0])

    def test_waveform_execution_pass_keeps_numerical_failure_in_report(self):
        record = {"case_id": "kokoro.waveform.exact-bucket-short-diagnostic-v1",
                  "name": "Kokoro 8-ID connected waveform", "status": "fail",
                  "max_diff": 0.010312862694263458, "tolerance": 1e-5,
                  "gate": "diagnostic", "blocking": False,
                  "oracle": "pinned-PyTorch-2.8-full-model-waveform"}
        completed = types.SimpleNamespace(returncode=0,
            stdout="CKE_NUMERICAL_CASE " + json.dumps(record) + "\n",
            stderr="test_loaded_exact_buckets_short_long_short (tests.example.Case) ... ok\n"
                   "Ran 1 test in 0.01s\n\nOK\n")
        with mock.patch.object(nightly.subprocess, "run", return_value=completed):
            result = nightly.run_python_test(
                nightly.TEST_SUITES["tts_kokoro_waveform_two_lengths_asset"])
        self.assertEqual(result.status, "pass")
        numerical = [case for case in result.sub_tests if case.case_id == record["case_id"]]
        self.assertEqual(len(numerical), 1)
        self.assertEqual(numerical[0].status, "fail")
        self.assertEqual(numerical[0].metadata["blocking"], False)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "nightly.json"
            with mock.patch.object(nightly, "capture_runner_hardware", return_value={}):
                nightly.save_json_report([result], path, datetime.now(timezone.utc))
            saved = json.loads(path.read_text())
        self.assertEqual(saved["summary"]["passed"], 1)
        self.assertEqual(saved["summary"]["sub_tests_failed"], 1)
        self.assertEqual(saved["results"][0]["status"], "pass")
        self.assertEqual(next(case for case in saved["results"][0]["sub_tests"]
            if case["case_id"] == record["case_id"])["status"], "fail")

    def test_reference_drift_does_not_hide_native_comparison(self):
        fixture = json.loads(adaln.FIXTURE.read_text())
        case = fixture["cases"][1]
        fake_torch = types.SimpleNamespace(__version__="synthetic-independent-reference")
        comparisons = [(case, case["output"], (1e-3, (0, 1., 0.999)))]
        suite = unittest.TestSuite([
            adaln.AdaptiveLayerNormOracleTest("test_fixture_vs_live_oracle"),
            adaln.AdaptiveLayerNormOracleTest("test_live_torch_oracle"),
        ])
        stream = io.StringIO()
        with mock.patch.object(adaln.AdaptiveLayerNormOracleTest, "capture_live_cases",
                               return_value=(fake_torch, fixture, comparisons)), contextlib.redirect_stdout(stream):
            result = unittest.TestResult()
            suite.run(result)
        self.assertEqual(result.testsRun, 2)
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(result.errors, [])
        cases = nightly.parse_sub_tests(stream.getvalue())
        self.assertEqual([case.status for case in cases], ["fail", "pass"])
        self.assertNotEqual(cases[0].case_id, cases[1].case_id)
        self.assertEqual(cases[1].metadata["provider"], "audio_adaptive_layer_norm_f32")
        self.assertEqual(cases[1].metadata["execution_settings"]["dispatch_identity"], "NOT_VERIFIED")

    def test_map_selects_existing_registration_without_duplicates(self):
        path = "version/v8/kernel_maps/audio_adaptive_layer_norm_f32.json"
        selected, targets = nightly.select_kernel_map_tests([path, path])
        self.assertEqual(targets, [])
        self.assertEqual(selected, ["tts_kokoro_generated_duration",
                                    "tts_adaptive_layer_norm_oracle", "tts_adaptive_layer_norm_live",
                                    "tts_kokoro_generated_waveform", "tts_kokoro_generated_decoder_encode",
                                    "tts_kokoro_generated_text_embedding"])
        self.assertNotIn("tts_live_torch_oracles", nightly.TEST_SUITES)
        targets = [target for key in selected for target in nightly.TEST_SUITES[key].unittest_targets]
        self.assertEqual(len(targets), len(set(targets)))
        self.assertEqual(len(targets), 10)

    def test_reviewed_selection_runs_each_route_once(self):
        selected = nightly.select_reviewed_oracles({
            "first": {"python": "gelu"},
            "second": {"python": "gelu"},
            "third": {"make": "test-provider-matrix"},
            "fourth": {"make": "test-provider-matrix"},
        })
        self.assertEqual(selected, (["gelu"], ["provider_matrix"]))
        for invalid in ({}, {"a": {}}, {"a": {"python": "missing"}},
                        {"a": {"make": "missing"}},
                        {"a": {"make": "test-provider-matrix", "python": "gelu"}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                nightly.select_reviewed_oracles(invalid)

    def test_reviewed_selection_rejects_incomplete_modes(self):
        for args in ([], ["--json", "x", "--no-fail"], ["--json", "x", "--quick"],
                     ["--json", "x", "--ci"], ["--json", "x", "--tests", "gelu"]):
            with self.subTest(args=args), mock.patch.object(
                sys, "argv", ["runner", "--reviewed-oracles", *args]
            ), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                nightly.main()
            self.assertEqual(exc.exception.code, 2)

    def test_reviewed_selection_requires_audit_after_successful_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "run.json"
            passed = nightly.TestResult("GELU", "kernels", "pass", 0.1)
            with mock.patch.object(sys, "argv", ["runner", "--reviewed-oracles", "--json", str(report)]), \
                 mock.patch.object(nightly, "select_reviewed_oracles", return_value=(["gelu"], [])), \
                 mock.patch.object(nightly, "run_python_test", return_value=passed), \
                 mock.patch.object(nightly, "save_json_report") as save, \
                 mock.patch.object(nightly.subprocess, "run", return_value=types.SimpleNamespace(returncode=2)) as audit, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(nightly.main(), 1)
            self.assertEqual(save.call_args.kwargs["selection"]["mode"], "reviewed-oracles")
            command = audit.call_args.args[0]
            self.assertIn("--require-reviewed", command)
            self.assertIn(str(report.resolve()), command)
            self.assertIn(str(report.resolve().with_suffix(".audit.json")), command)

    def test_selected_neighbor_cannot_mask_an_empty_map(self):
        with mock.patch.object(nightly.ROOT.__class__, "read_text", side_effect=[
            json.dumps({"tests": {"unit": ["unittest/test_swiglu.py::case"]}}),
            json.dumps({"tests": {"unit": []}}),
        ]):
            with self.assertRaisesRegex(ValueError, "empty.json: no executable"):
                nightly.select_kernel_map_tests(["valid.json", "empty.json"])

    def test_native_files_use_only_registered_make_targets(self):
        path = "version/v8/kernel_maps/ssm_conv1d_forward_llama_production.json"
        _, targets = nightly.select_kernel_map_tests([path, path])
        self.assertEqual([nightly.MAKE_TARGETS[key]["target"] for key in targets],
                         ["test-ssm-conv-llama-production"])

    def test_unregistered_map_test_fails_selection(self):
        with mock.patch.object(nightly.ROOT.__class__, "read_text", return_value=json.dumps({
                "tests": {"unit": ["tests/no_nightly_registration.py"]}})):
            with self.assertRaisesRegex(ValueError, "missing nightly registration"):
                nightly.select_kernel_map_tests(["version/v8/kernel_maps/audio_adaptive_layer_norm_f32.json"])

    def test_bf16_script_skips_cannot_pass_or_hide_failures(self):
        suite = nightly.TEST_SUITES["bf16_rmsnorm_pytorch_storage"]
        for message in ("SKIP: MKL unavailable", "attention [SKIP: AVX-512 unavailable]",
                        "parity: SKIP (AMX-BF16 unavailable)"):
            with self.subTest(message=message):
                for code, expected in [(0, "skip"), (1, "fail")]:
                    result = types.SimpleNamespace(returncode=code, stdout=message, stderr="")
                    with mock.patch.object(nightly.subprocess, "run", return_value=result):
                        self.assertEqual(nightly.run_python_test(suite).status, expected)
        result = types.SimpleNamespace(
            returncode=0, stdout="bad max_diff=1 tol=0 [FAIL]\nSKIP: other case", stderr=""
        )
        with mock.patch.object(nightly.subprocess, "run", return_value=result):
            self.assertEqual(nightly.run_python_test(suite).status, "fail")

    def test_named_optional_bf16_case_keeps_its_own_status(self):
        suite = nightly.TEST_SUITES["bf16_gemm_storage"]
        for prefix, status in [("", "skip"), ("native max_diff=0 tol=0 [PASS]\n", "pass")]:
            output = prefix + "amx_16x32x32 [SKIP] AMX unavailable"
            completed = types.SimpleNamespace(returncode=0, stdout=output, stderr="")
            with mock.patch.object(nightly.subprocess, "run", return_value=completed):
                result = nightly.run_python_test(suite)
            self.assertEqual(result.status, status)
            self.assertEqual(result.sub_tests[-1].case_id, "amx_16x32x32")
            self.assertEqual(result.sub_tests[-1].status, "not_tested")

    def test_missing_oracle_is_skip_not_pass(self):
        completed = types.SimpleNamespace(returncode=0, stdout="", stderr="Ran 2 tests in 0.01s\n\nOK (skipped=2)\n")
        with mock.patch.object(nightly.subprocess, "run", return_value=completed):
            result = nightly.run_python_test(nightly.TEST_SUITES["tts_adaptive_layer_norm_live"])
        self.assertEqual(result.status, "skip")
        self.assertIn("all selected", result.error_msg)

    def test_historical_settings_require_an_available_mkl_backend(self):
        torch = types.SimpleNamespace(backends=types.SimpleNamespace(
            mkl=types.SimpleNamespace(is_available=lambda: False)))
        with mock.patch.dict(os.environ, {"CKE_EXPECTED_MKL_CBWR": "AVX2", "MKL_CBWR": "AVX2"}), \
                mock.patch.dict(os.environ, {"CKE_EXPECTED_TORCH_VERSION": ""}):
            with self.assertRaisesRegex(unittest.SkipTest, "MKL reference environment is unavailable"):
                adaln.AdaptiveLayerNormOracleTest().assert_pinned_torch(torch)

    def test_environment_merge_preserves_failures_and_provenance(self):
        identity = {"repository_commit": "commit", "github_run_id": "run", "github_run_attempt": "1"}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            primary = root / "primary.json"
            extra = root / "oracle" / "nightly-report-native.json"
            extra.parent.mkdir()
            primary.write_text(json.dumps({"run_identity": identity, "summary": {},
                "results": [{"name": "primary failure", "status": "fail", "duration_sec": 1., "sub_tests": []}]}))
            extra.write_text(json.dumps({"run_identity": identity, "oracle_environment": {
                "lane": "native-dispatch", "torch_version_requested": "2.12.1"},
                "runner_hardware": {"cpu": {"model_name": "independent CPU"}},
                "results": [{"name": "native oracle", "status": "pass", "duration_sec": 2.,
                    "execution_id": "tts_adaptive_layer_norm_live", "execution_kind": "python",
                    "execution_args": [], "sub_tests": []}]}))
            self.assertEqual(nightly.merge_environment_reports(primary, extra.parent, 2), 1)
            report = json.loads(primary.read_text())
            self.assertEqual(report["summary"]["failed"], 2)  # primary + missing environment
            self.assertEqual(report["summary"]["passed"], 1)
            self.assertEqual(report["results"][1]["oracle_report_source"]["runner_hardware"]["cpu"]["model_name"], "independent CPU")
            self.assertIn("native-dispatch", report["results"][1]["name"])

    def test_stale_environment_is_not_attached_as_current(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            primary, extra = root / "primary.json", root / "nightly-report-stale.json"
            primary.write_text(json.dumps({"run_identity": {"repository_commit": "new"},
                                           "summary": {}, "results": []}))
            extra.write_text(json.dumps({"run_identity": {"repository_commit": "old"},
                                         "results": [{"status": "pass"}]}))
            self.assertEqual(nightly.merge_environment_reports(primary, root, 1), 1)
            report = json.loads(primary.read_text())
            self.assertEqual(report["summary"]["passed"], 0)
            self.assertIn("mismatched repository_commit", report["results"][0]["error_msg"])

    def test_required_environment_skip_survives_merge_as_missing_evidence(self):
        for status, cases in (("skip", []), ("pass", [{"status": "not_tested",
                              "evidence_kind": "test_execution"}])):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                primary, extra = root / "primary.json", root / "nightly-report-required.json"
                identity = {"repository_commit": "same"}
                primary.write_text(json.dumps({"run_identity": identity, "summary": {}, "results": []}))
                extra.write_text(json.dumps({"run_identity": identity,
                    "selection": {"require_executed": True},
                    "results": [{"name": "oracle", "status": status,
                                 "duration_sec": 0., "sub_tests": cases}]}))
                self.assertEqual(nightly.merge_environment_reports(primary, root, 1), 1)
                report = json.loads(primary.read_text())
                self.assertEqual(report["results"][0]["status"], status)
                self.assertEqual(report["summary"]["failed"], 1)
                self.assertIn("required oracle execution is missing", report["results"][-1]["error_msg"])

    def test_unittest_dependency_status_keeps_case_identity_and_reason(self):
        cases = nightly.parse_unittest_cases("test_fixture (tests.oracle.Case.test_fixture) ... ok\n"
            "test_live (tests.oracle.Case.test_live) ... skipped 'PyTorch unavailable'\n")
        self.assertEqual([case.status for case in cases], ["pass", "not_tested"])
        self.assertEqual(cases[1].case_id, "tests.oracle.Case.test_live")
        self.assertIn("PyTorch unavailable", cases[1].metadata["outcome"])

    def test_class_setup_dependency_skip_is_not_zero_test_pass(self):
        completed = types.SimpleNamespace(returncode=0, stdout="", stderr=
            "setUpClass (tests.oracle.LiveCase) ... skipped 'PyTorch unavailable'\n"
            "Ran 0 tests in 0.01s\n\nOK (skipped=1)\n")
        with mock.patch.object(nightly.subprocess, "run", return_value=completed):
            result = nightly.run_python_test(nightly.TEST_SUITES["tts_duration_logits_live"])
        self.assertEqual(result.status, "skip")
        self.assertIn("PyTorch unavailable", result.error_msg)
        self.assertEqual(result.sub_tests[0].status, "not_tested")

    def test_zero_case_registration_is_not_pass(self):
        completed = types.SimpleNamespace(returncode=0, stdout="", stderr="Ran 0 tests in 0.01s\n\nOK\n")
        with mock.patch.object(nightly.subprocess, "run", return_value=completed):
            result = nightly.run_python_test(nightly.TEST_SUITES["tts_duration_logits_live"])
        self.assertEqual(result.status, "fail")
        self.assertIn("zero cases", result.error_msg)

    def test_timeout_preserves_completed_cases_and_failure_status(self):
        suite = nightly.TEST_SUITES["tts_kokoro_generated_encoder"]
        record = {"case_id": "encoder.partial", "name": "completed-boundary",
                  "status": "pass", "max_diff": 1e-6, "tolerance": 3e-5}
        stdout = "CKE_NUMERICAL_CASE " + json.dumps(record) + "\n"
        stderr = "test_finished (tests.oracle.Case.test_finished) ... ok\n"
        for binary in (False, True):
            with self.subTest(binary=binary):
                expired = nightly.subprocess.TimeoutExpired("native-oracle", suite.timeout_sec,
                    output=stdout.encode() if binary else stdout,
                    stderr=stderr.encode() if binary else stderr)
                with mock.patch.object(nightly.subprocess, "run", side_effect=expired) as run:
                    result = nightly.run_python_test(suite)
                self.assertEqual(run.call_args.args[0][1], "-u")
                self.assertEqual(result.status, "timeout")
                self.assertEqual(result.duration_sec, 300)
                self.assertIn("300s", result.error_msg)
                self.assertIn("encoder.partial", result.stdout)
                self.assertIn("test_finished", result.stderr)
                self.assertEqual(len(result.sub_tests), 2)
                self.assertTrue(all(case.status == "pass" for case in result.sub_tests))

    def test_timeout_without_output_remains_timeout(self):
        suite = nightly.TEST_SUITES["tts_duration_logits_live"]
        with mock.patch.object(nightly.subprocess, "run",
                side_effect=nightly.subprocess.TimeoutExpired("empty", suite.timeout_sec)):
            result = nightly.run_python_test(suite)
        self.assertEqual(result.status, "timeout")
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.sub_tests, [])

    def test_timeout_with_invalid_partial_metrics_retains_diagnostic(self):
        suite = nightly.TEST_SUITES["tts_duration_logits_live"]
        output = 'CKE_NUMERICAL_CASE ' + json.dumps({"case_id": "invalid-partial",
            "name": "invalid", "status": "pass", "max_diff": float("nan"), "tolerance": 1e-5})
        with mock.patch.object(nightly.subprocess, "run",
                side_effect=nightly.subprocess.TimeoutExpired("invalid", suite.timeout_sec, output=output)):
            result = nightly.run_python_test(suite)
        self.assertEqual(result.status, "timeout")
        self.assertIn("partial-output parsing failed", result.error_msg)
        self.assertIn("invalid-partial", result.stdout)
        self.assertEqual(result.sub_tests, [])

    def test_nonfinite_metrics_cannot_report_pass(self):
        for maximum in (float("nan"), float("inf"), 2e-5):
            with self.subTest(maximum=maximum):
                record = {"case_id": "adversarial", "name": "native-vs-live",
                          "status": "pass", "max_diff": maximum, "tolerance": 1e-5}
                with self.assertRaises(ValueError):
                    nightly.parse_sub_tests("CKE_NUMERICAL_CASE " + json.dumps(record))


if __name__ == "__main__":
    unittest.main()
