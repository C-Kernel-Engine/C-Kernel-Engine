"""Exercise Make wrapper verdicts without model weights or compiled oracles."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from scripts import nightly_runner, test_kernels_vs_llamacpp


ROOT = Path(__file__).resolve().parents[1]


class MakeDiagnosticVerdicts(unittest.TestCase):
    def test_full_wrapper_counts_cases_and_propagates_failure(self):
        for build_status, kernel_status, passed in ((0, 0, 11), (0, 1, 10), (1, 0, None)):
            with self.subTest(build_status=build_status, kernel_status=kernel_status):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    (root / "scripts").mkdir()
                    script = root / "scripts" / "run_all_tests.sh"
                    shutil.copyfile(ROOT / "scripts" / script.name, script)
                    self._command(root / "make", f'if [ "$1" = all ]; then exit {build_status}; fi\nexit {kernel_status}')
                    self._command(root / "python3", "exit 0")
                    result = self._run_shell(script, "full")
                self.assertEqual(result.returncode, int(bool(build_status or kernel_status)), result.stdout)
                if passed is None:
                    self.assertIn("Library build failed", result.stdout)
                    self.assertNotIn("Kernel Unit Tests", result.stdout)
                else:
                    self.assertIn("Full Test Summary", result.stdout)
                    self.assertIn(f"Passed: {passed}", result.stdout)
                    self.assertIn(f"Failed: {kernel_status}", result.stdout)

    def test_single_kernel_propagates_summary_verdict(self):
        cli = test_kernels_vs_llamacpp
        for passed in (True, False):
            with self.subTest(passed=passed):
                tester = mock.Mock()
                tester.print_summary.return_value = passed
                with mock.patch.object(cli, "load_libraries", return_value=(object(), object())), \
                     mock.patch.object(cli, "KernelTester", return_value=tester), \
                     mock.patch.object(sys, "argv", ["parity", "--kernel", "dequant_q4k"]):
                    with self.assertRaises(SystemExit) as exit_status:
                        cli.main()
                self.assertEqual(exit_status.exception.code, int(not passed))
                tester.test_dequant_q4k.assert_called_once_with()

    def test_make_preserves_skip_and_failure_with_ansi(self):
        target = {"name": "parity", "category": "parity", "target": "fixture", "timeout_sec": 10}
        for output, returncode, status in (
            ("[SKIP] optional helper", 0, "skip"),
            ("\x1b[33mSKIP: oracle unavailable\x1b[0m", 0, "skip"),
            ("[SKIP] optional helper", 2, "fail"),
            ("Skipped: 0", 0, "pass"),
        ):
            with self.subTest(output=output, returncode=returncode):
                completed = subprocess.CompletedProcess([], returncode, stdout="", stderr=output)
                with mock.patch.object(nightly_runner.subprocess, "run", return_value=completed):
                    result = nightly_runner.run_make_target(target)
                self.assertEqual(result.status, status)
                if status == "skip":
                    self.assertNotIn("\x1b", result.error_msg)

    def test_required_parity_rejects_stale_or_unloadable_libraries(self):
        for failing_step in ("cke build", "oracle refresh", "oracle load"):
            with self.subTest(failing_step=failing_step):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    for folder in ("build", "llama.cpp", "scripts"):
                        (root / folder).mkdir()
                    (root / "build/libck_parity.so").touch()
                    (root / "llama.cpp/libggml_kernel_test.so").touch()
                    (root / "scripts/test_kernels_vs_llamacpp.py").touch()
                    script = root / "scripts/run_parity_smoketest.sh"
                    shutil.copyfile(ROOT / "scripts" / script.name, script)
                    self._command(root / "make", f"exit {int(failing_step == 'cke build')}")
                    self._command(root / "probe", 'printf "loader skip=%s\\n" "$CK_SKIP_IF_MISSING"\n'
                                                  'exit "$((1 - CK_SKIP_IF_MISSING))"')
                    if failing_step == "oracle refresh":
                        (root / "patches").mkdir()
                        (root / "patches/test-kernel-parity.cpp").touch()
                        (root / "llama.cpp/build/bin").mkdir(parents=True)
                        (root / "llama.cpp/build/bin/libggml.so").touch()
                        self._command(root / "compiler", "exit 1")
                    result = self._run_shell(
                        script, "--skip-build", "--kernels", "--require-kernel-parity",
                        CK_SKIP_IF_MISSING="1", LLAMA_CPP_DIR=str(root / "llama.cpp"),
                        PYTHON_BIN=str(root / "probe"), PARITY_HELPER_CXX=str(root / "compiler"),
                    )
                self.assertNotEqual(result.returncode, 0, result.stdout)
                if failing_step == "oracle load":
                    self.assertIn("loader skip=0", result.stdout)
                else:
                    self.assertNotIn("loader skip=", result.stdout)

    @staticmethod
    def _command(path, body):
        path.write_text("#!/bin/sh\n" + body + "\n", encoding="ascii")
        path.chmod(0o755)

    @staticmethod
    def _run_shell(script, *args, **env):
        path = script.parent.parent
        return subprocess.run(
            ["bash", str(script), *args], cwd=path,
            env={**os.environ, **env, "PATH": f"{path}{os.pathsep}{os.environ['PATH']}"},
            capture_output=True, text=True, timeout=20,
        )


if __name__ == "__main__":
    unittest.main()
