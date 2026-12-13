#!/usr/bin/env python3
"""
ck_test_runner.py - Convenience wrapper for running C-Kernel-Engine tests

This script provides quick access to common test workflows without remembering
individual command lines.

USAGE:
    python ck_test_runner.py --quick          # Quick sanity check
    python ck_test_runner.py --parity         # Full parity check
    python ck_test_runner.py --memory         # Memory validation
    python ck_test_runner.py --trace 25       # Trace token 25
    python ck_test_runner.py --divergence     # Find divergence
    python ck_test_runner.py --all            # Run everything

For full documentation, see TEST_README.py

NOTE:
    This is a local convenience harness for exploratory debugging.
    The release pipeline uses root-level validators/gates:
      - make v8-validate-contracts
      - make v8-validate-matrix-smoke
      - make v8-gate
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

# Test directory
TEST_DIR = Path(__file__).parent
ROOT_DIR = TEST_DIR.parents[2]

REQUIRED_MODEL_ARTIFACTS = ("libmodel.so", "weights.bump", "layout_decode.json")
PREFERRED_MODEL_DIR_NAMES = (
    "Qwen--Qwen2-0.5B-Instruct-GGUF",
    "Qwen--Qwen3-0.6B-GGUF",
    "unsloth--gemma-3-270m-it-GGUF",
)


def _is_valid_model_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return all((path / name).exists() for name in REQUIRED_MODEL_ARTIFACTS)


def _candidate_model_dirs() -> list[Path]:
    out: list[Path] = []

    env_model = os.environ.get("CK_V8_TEST_MODEL")
    if env_model:
        out.append(Path(env_model).expanduser())

    cache_bases = [
        ROOT_DIR / ".ck_cache",
        Path.home() / ".cache" / "ck-engine-v8" / "models",
    ]
    for base in cache_bases:
        for name in PREFERRED_MODEL_DIR_NAMES:
            out.append(base / name)
        if base.exists():
            try:
                out.extend(sorted([p for p in base.iterdir() if p.is_dir()]))
            except Exception:
                pass

    # Preserve first-seen order while deduplicating.
    dedup: list[Path] = []
    seen: set[str] = set()
    for p in out:
        key = str(p.resolve()) if p.exists() else str(p)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(p)
    return dedup


def resolve_model_path(explicit: Optional[Path]) -> Optional[Path]:
    if explicit is not None:
        return explicit
    for candidate in _candidate_model_dirs():
        if _is_valid_model_dir(candidate):
            return candidate
    return None


class TestRunner:
    def __init__(self, model_path: Path, verbose: bool = False):
        self.model_path = model_path
        self.verbose = verbose

    def _layout_path(self) -> Path:
        return self.model_path / "layout_decode.json"

    def _ir_path(self) -> Path:
        return self.model_path / "lowered_decode_call.json"

    def run_script(self, script: str, args: Optional[list[str]] = None, model_flag: Optional[str] = None) -> int:
        """Run a test script."""
        script_path = TEST_DIR / script
        if not script_path.exists():
            print(f"ERROR: {script} not found")
            return 1

        cmd = [sys.executable, str(script_path)]
        if model_flag:
            cmd.extend([model_flag, str(self.model_path)])
        if args:
            cmd.extend(args)

        if self.verbose:
            print(f"Running: {' '.join(cmd)}")

        result = subprocess.run(cmd)
        return result.returncode

    def quick_sanity(self) -> int:
        """Quick sanity check - just run embedding and logits."""
        print("\n" + "=" * 70)
        print("QUICK SANITY CHECK")
        print("=" * 70)

        if self.parity_check() != 0:
            return 1

        # Test memory planner
        print("\n[2/2] Validating memory layout...")
        planner_args = [f"--layout={self._layout_path()}"]
        if self._ir_path().exists():
            planner_args.append(f"--ir={self._ir_path()}")
        result = self.run_script("test_memory_planner.py", planner_args)
        if result != 0:
            print("MEMORY VALIDATION FAILED")
            return 1

        print("\n" + "=" * 70)
        print("QUICK SANITY CHECK: PASSED")
        print("=" * 70)
        return 0

    def parity_check(self, token: int = 25, stop_on_fail: bool = True) -> int:
        """Full layer-by-layer parity check."""
        print("\n" + "=" * 70)
        print(f"NUMERICAL PARITY CHECK (token={token})")
        print("=" * 70)

        return self.run_script("test_layer_by_layer.py", ["--token", str(token)], model_flag="--model")

    def memory_validation(self) -> int:
        """Comprehensive memory validation."""
        print("\n" + "=" * 70)
        print("MEMORY VALIDATION")
        print("=" * 70)

        # Quick memory check
        print("\n[1/3] Quick memory layout check...")
        planner_args = [f"--layout={self._layout_path()}"]
        if self._ir_path().exists():
            planner_args.append(f"--ir={self._ir_path()}")
        result = self.run_script("test_memory_planner.py", planner_args)
        if result != 0:
            print("Quick memory check failed")
            return 1

        if self.parity_check() != 0:
            return 1

        # Advanced validation
        print("\n[3/3] Advanced memory validation...")
        if not self._ir_path().exists():
            print(f"Advanced validation skipped: missing {self._ir_path().name}")
            result = 0
        else:
            advanced_args = [
                f"--layout={self._layout_path()}",
                f"--ir={self._ir_path()}",
            ]
            c_file = self.model_path / "model_v8.c"
            if c_file.exists():
                advanced_args.append(f"--code={c_file}")
            result = self.run_script("advanced_memory_validator.py", advanced_args)
        if result != 0:
            print("Advanced validation failed")
            return 1

        print("MEMORY VALIDATION: PASSED")
        print("=" * 70)
        return 0

    def trace_token(self, token: int) -> int:
        """Trace execution for a specific token."""
        print("\n" + "=" * 70)
        print(f"TRACE TOKEN {token}")
        print("=" * 70)

        return self.run_script("comprehensive_debug.py", [
            "--model", str(self.model_path), "--verbose",
            f"--token={token}"
        ])

    def find_divergence(self, token: int = 25) -> int:
        """Find divergence in v8."""
        print("\n" + "=" * 70)
        print(f"FIND DIVERGENCE (token={token})")
        print("=" * 70)
        print("\nThis requires a cached v8 model directory.")

        return self.run_script("trace_divergence.py", [f"--token={token}"], model_flag="--model")

    def debug_nan(self, token: int = 25) -> int:
        """Debug NaN issues."""
        print("\n" + "=" * 70)
        print(f"DEBUG NaN (token={token})")
        print("=" * 70)

        return self.run_script("test_numerical_parity.py", ["--diagnose", "--tokens", str(token)], model_flag="--model")

    def run_all(self) -> int:
        """Run all tests."""
        print("\n" + "=" * 70)
        print("RUNNING ALL TESTS")
        print("=" * 70)

        tests = [
            ("Quick Sanity", lambda: self.quick_sanity()),
            ("Memory Validation", lambda: self.memory_validation()),
            ("Parity Check", lambda: self.parity_check(stop_on_fail=False)),
        ]

        results = []
        for name, func in tests:
            print(f"\n{'='*70}")
            print(f"TEST: {name}")
            print(f"{'='*70}")
            try:
                result = func()
                results.append((name, result))
            except Exception as e:
                print(f"ERROR in {name}: {e}")
                results.append((name, 1))

        # Summary
        print("\n" + "=" * 70)
        print("TEST SUMMARY")
        print("=" * 70)
        passed = 0
        failed = 0
        for name, result in results:
            status = "PASS" if result == 0 else "FAIL"
            print(f"  {name}: {status}")
            if result == 0:
                passed += 1
            else:
                failed += 1

        print(f"\nTotal: {passed} passed, {failed} failed")
        return 1 if failed > 0 else 0


def main():
    parser = argparse.ArgumentParser(
        description="C-Kernel-Engine Test Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python ck_test_runner.py --quick              # Quick sanity check
    python ck_test_runner.py --parity --token 25  # Parity check token 25
    python ck_test_runner.py --memory             # Memory validation
    python ck_test_runner.py --trace 25           # Trace token 25
    python ck_test_runner.py --divergence         # Find divergence
    python ck_test_runner.py --nan 25             # Debug NaN at token 25
    python ck_test_runner.py --all                # Run all tests
        """
    )

    parser.add_argument("--model", type=Path, default=None,
                        help="Model cache path (default: auto-resolve from .ck_cache then ~/.cache)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose output")

    # Test options
    parser.add_argument("--quick", action="store_true",
                        help="Quick sanity check (embedding, offsets, memory)")
    parser.add_argument("--parity", action="store_true",
                        help="Full layer-by-layer parity check")
    parser.add_argument("--memory", action="store_true",
                        help="Comprehensive memory validation")
    parser.add_argument("--trace", type=int, metavar="TOKEN",
                        help="Trace execution for specific token")
    parser.add_argument("--divergence", action="store_true",
                        help="Find v8 divergence point")
    parser.add_argument("--nan", type=int, metavar="TOKEN",
                        help="Debug NaN for specific token")
    parser.add_argument("--all", action="store_true",
                        help="Run all tests")

    parser.add_argument("--token", type=int, default=25)
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)

    # Check model path
    if model_path is None:
        print("ERROR: No valid v8 model cache directory found")
        print("Please run the pipeline to generate model files first:")
        print(f"  cd {TEST_DIR.parents[2]}")
        print("  python version/v8/scripts/ck_run_v8.py run \"hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf\" --force-compile")
        print("Optional override:")
        print("  CK_V8_TEST_MODEL=/path/to/model_dir python version/v8/test/ck_test_runner.py --quick")
        return 1

    runner = TestRunner(model_path, args.verbose)

    # Run selected test(s)
    if args.quick:
        return runner.quick_sanity()
    elif args.parity:
        return runner.parity_check(args.token)
    elif args.memory:
        return runner.memory_validation()
    elif args.trace is not None:
        return runner.trace_token(args.trace)
    elif args.divergence:
        return runner.find_divergence(args.token)
    elif args.nan is not None:
        return runner.debug_nan(args.nan)
    elif args.all:
        return runner.run_all()
    else:
        # Default: quick sanity check
        print("No test specified, running quick sanity check...")
        return runner.quick_sanity()


if __name__ == "__main__":
    sys.exit(main())
