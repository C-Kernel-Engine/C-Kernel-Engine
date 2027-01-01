#!/usr/bin/env python3
"""
C-Kernel-Engine Nightly Test Runner

Runs all tests without stopping on failure, captures results,
tracks performance regressions, and generates summary reports.

Usage:
    python3 scripts/nightly_runner.py                    # Run all tests
    python3 scripts/nightly_runner.py --quick            # Quick subset only
    python3 scripts/nightly_runner.py --json report.json # Output JSON report
    python3 scripts/nightly_runner.py --save-baseline    # Save current perf as baseline
    python3 scripts/nightly_runner.py --category quant   # Run specific category
    python3 scripts/nightly_runner.py --profile demo-readiness --json report.json --markdown report.md

Categories:
    - kernels:  Core kernel tests (gemm, relu, softmax, etc.)
    - bf16:     BF16 precision tests
    - quant:    Quantization tests (Q4_K, Q6_K, etc.)
    - inference: Inference/runtime contract tests
    - training: Training/backward pass tests
    - parity:   PyTorch parity tests
    - archive:  Historical/manual compatibility checks
    - bench:    Benchmarks
    - all:      Everything (default)
"""

import argparse
import ast
import math
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from capability_evidence import build_report as build_capability_evidence_report
from kernel_map_tests import MAP_MAKE, MAP_PYTEST, MAP_SCRIPTS
from verify_nightly_results import execution_errors, invalid_measurement

UNITTEST_DIR = ROOT / "unittest"
BF16_DIR = UNITTEST_DIR / "bf16"
BASELINE_FILE = ROOT / ".test_baseline.json"
XEON_SWEEP_CACHE_SENTINEL = ".ck-xeon-e2e-managed-cache.json"

# Keep pass logs compact, but preserve substantially more context for failures.
PASS_STDOUT_CHARS = 5000
PASS_STDERR_CHARS = 2000
FAIL_STDOUT_CHARS = 40000
FAIL_STDERR_CHARS = 12000

LSCPU_ISA_FLAGS = (
    "avx",
    "avx2",
    "fma",
    "avx_vnni",
    "avx512f",
    "avx512_vnni",
    "avx512_bf16",
    "amx_tile",
    "amx_int8",
    "amx_bf16",
)


def _parse_lscpu_output(output: str) -> dict[str, str]:
    """Parse lscpu's label/value output while retaining the raw capture."""
    fields = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        label, value = line.split(":", 1)
        label = label.strip()
        value = value.strip()
        if label and value:
            fields[label] = value
    return fields


def _parse_proc_cpuinfo(output: str) -> dict[str, str]:
    """Extract one CPU identity from procfs without publishing host serials."""
    records = [record for record in output.strip().split("\n\n") if record.strip()]
    first = _parse_lscpu_output(records[0]) if records else {}
    logical_cpus = sum(
        1 for line in output.splitlines() if line.lower().startswith("processor") and ":" in line
    )
    return {
        "Architecture": platform.machine(),
        "Vendor ID": first.get("vendor_id", first.get("CPU implementer", first.get("Hardware", ""))),
        "Model name": first.get("model name", first.get("Processor", first.get("Hardware", ""))),
        "CPU family": first.get("cpu family", ""),
        "Model": first.get("model", ""),
        "Stepping": first.get("stepping", ""),
        "CPU(s)": str(logical_cpus) if logical_cpus else "",
        "Flags": first.get("flags", first.get("Features", "")),
    }


def _parse_meminfo(output: str) -> dict[str, str]:
    return _parse_lscpu_output(output)


def _redact_proc_cpuinfo(output: str) -> str:
    redacted = []
    for line in output.splitlines():
        label = line.split(":", 1)[0].strip().lower() if ":" in line else ""
        if label in {"serial", "machine", "system serial number"}:
            redacted.append(f"{line.split(':', 1)[0]}: <redacted>")
        else:
            redacted.append(line)
    return "\n".join(redacted).strip()


def _read_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _runner_environment(overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Keep nested Make/Python processes on the runner's proven interpreter."""
    env = {**os.environ, **(overrides or {})}
    env["PYTHON"] = sys.executable
    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(ROOT), pythonpath) if part
    )
    return env


def _capture_command(command: list[str]) -> tuple[str, str]:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return "", str(exc)
    if completed.returncode != 0:
        return "", completed.stderr.strip() or f"{' '.join(command)} exited {completed.returncode}"
    return completed.stdout.strip(), ""


def _read_os_release() -> dict[str, str]:
    fields = {}
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if "=" not in line or line.startswith("#"):
                continue
            key, value = line.split("=", 1)
            fields[key] = value.strip().strip('"')
    except OSError:
        pass
    return fields


def capture_runner_hardware() -> dict:
    """Capture the exact CPU and CI image associated with one report."""
    captured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    raw_lscpu, lscpu_error = _capture_command(["lscpu"])
    raw_cpuinfo = _redact_proc_cpuinfo(_read_text("/proc/cpuinfo"))
    raw_free_h, free_error = _capture_command(["free", "-h"])
    raw_meminfo = _read_text("/proc/meminfo")

    cpu_source = "lscpu" if raw_lscpu else "/proc/cpuinfo"
    fields = _parse_lscpu_output(raw_lscpu) if raw_lscpu else _parse_proc_cpuinfo(raw_cpuinfo)
    if not fields.get("Model name") and not fields.get("Vendor ID"):
        return {
            "schema": 1,
            "captured_at": captured_at,
            "available": False,
            "error": lscpu_error or "neither lscpu nor /proc/cpuinfo exposed a CPU identity",
            "raw_free_h": raw_free_h,
            "raw_meminfo": raw_meminfo,
        }

    flags = set(fields.get("Flags", fields.get("Features", "")).split())
    meminfo = _parse_meminfo(raw_meminfo)
    os_release = _read_os_release()
    return {
        "schema": 1,
        "captured_at": captured_at,
        "available": True,
        "provider": "github-actions" if os.environ.get("GITHUB_ACTIONS") == "true" else "local",
        "cpu_source": cpu_source,
        "runner": {
            "name": os.environ.get("RUNNER_NAME", ""),
            "os": os.environ.get("RUNNER_OS", platform.system()),
            "arch": os.environ.get("RUNNER_ARCH", platform.machine()),
            "image_os": os.environ.get("ImageOS", os_release.get("ID", "")),
            "image_version": os.environ.get("ImageVersion", os_release.get("VERSION_ID", "")),
            "kernel": platform.release(),
            "workflow": os.environ.get("GITHUB_WORKFLOW", ""),
            "run_id": os.environ.get("GITHUB_RUN_ID", ""),
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
        },
        "cpu": {
            "architecture": fields.get("Architecture", ""),
            "vendor_id": fields.get("Vendor ID", ""),
            "model_name": fields.get("Model name", ""),
            "family": fields.get("CPU family", ""),
            "model": fields.get("Model", ""),
            "stepping": fields.get("Stepping", ""),
            "logical_cpus": fields.get("CPU(s)", ""),
            "online_cpus": fields.get("On-line CPU(s) list", ""),
            "sockets": fields.get("Socket(s)", ""),
            "cores_per_socket": fields.get("Core(s) per socket", ""),
            "threads_per_core": fields.get("Thread(s) per core", ""),
            "numa_nodes": fields.get("NUMA node(s)", ""),
            "max_mhz": fields.get("CPU max MHz", ""),
            "min_mhz": fields.get("CPU min MHz", ""),
            "virtualization": fields.get("Virtualization", ""),
        },
        "isa": {flag: flag in flags for flag in LSCPU_ISA_FLAGS},
        "memory": {
            "total": meminfo.get("MemTotal", ""),
            "available": meminfo.get("MemAvailable", ""),
            "free": meminfo.get("MemFree", ""),
            "swap_total": meminfo.get("SwapTotal", ""),
            "swap_free": meminfo.get("SwapFree", ""),
        },
        "lscpu_fields": fields,
        "raw_lscpu": raw_lscpu,
        "raw_cpuinfo": raw_cpuinfo if not raw_lscpu else "",
        "raw_free_h": raw_free_h,
        "raw_meminfo": raw_meminfo,
        "capture_warnings": [warning for warning in (lscpu_error, free_error) if warning],
    }


def _trim_output(text: str, limit: int, keep_head_tail: bool = False) -> str:
    if not text or len(text) <= limit:
        return text
    if not keep_head_tail:
        return text[-limit:]
    marker = "\n... [truncated] ...\n"
    head = max(0, int(limit * 0.4))
    tail = max(0, limit - head - len(marker))
    return text[:head] + marker + text[-tail:]


def _prepare_xeon_sweep_cache(path: Path) -> Path:
    """Create or validate a cache that this runner is allowed to prune."""
    root = path.expanduser().resolve()
    forbidden = {Path("/").resolve(), Path.home().resolve(), ROOT.resolve()}
    forbidden.update(ROOT.resolve().parents)
    if root in forbidden:
        raise ValueError(f"refusing broad Xeon sweep cache path: {root}")
    root.mkdir(parents=True, exist_ok=True)
    sentinel = root / XEON_SWEEP_CACHE_SENTINEL
    if sentinel.exists():
        try:
            payload = json.loads(sentinel.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"invalid Xeon sweep cache sentinel: {sentinel}") from exc
        if payload.get("owner") != "ck-nightly-xeon-e2e":
            raise ValueError(f"unrecognized Xeon sweep cache sentinel: {sentinel}")
        return root
    if any(root.iterdir()):
        raise ValueError(
            f"refusing non-empty unmarked Xeon sweep cache: {root}; "
            f"use an empty directory or one containing {XEON_SWEEP_CACHE_SENTINEL}"
        )
    sentinel.write_text(
        json.dumps({"owner": "ck-nightly-xeon-e2e", "schema": 1}, indent=2) + "\n",
        encoding="utf-8",
    )
    return root


def _prune_xeon_sweep_cache(path: Path) -> int:
    """Delete only children of a validated sweep-owned cache."""
    root = _prepare_xeon_sweep_cache(path)
    sentinel = root / XEON_SWEEP_CACHE_SENTINEL
    free_before = shutil.disk_usage(root).free
    for child in root.iterdir():
        if child == sentinel:
            continue
        if child.is_symlink() or child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)
        else:
            raise ValueError(f"unsupported sweep cache entry: {child}")
    return max(0, shutil.disk_usage(root).free - free_before)


def _sweep_required_bytes(target_info: dict) -> int:
    storage = target_info.get("sweep_storage") or {}
    model_env = str(storage.get("model_env") or "")
    configured_model = os.environ.get(model_env, "").strip() if model_env else ""
    if storage.get("skip_when_model_unset") and not configured_model:
        return 0
    if configured_model and not configured_model.startswith(("hf://", "http://", "https://")):
        return 1 << 30
    return int(float(storage.get("required_gb", 0)) * (1 << 30))


def parse_sub_tests(stdout: str) -> list:
    """
    Parse test output to extract individual sub-test results.

    Looks for patterns like:
      test_name  max_diff=1.23e-05  tol=1e-05  [PASS]
      kernel_name  max_diff=0.00e+00  tol=1e-06  [PASS]

    And performance lines like:
      kernel_name  123.4            45.6             2.71x
    """
    events = []

    report_headers = list(
        re.finditer(r'^\s*TEST:\s*(.+?)\s*$', stdout, re.MULTILINE)
    )

    def report_context(position: int) -> tuple[str, str, int]:
        selected = None
        selected_index = -1
        for index, header in enumerate(report_headers):
            if header.start() > position:
                break
            selected = header
            selected_index = index
        if selected is None:
            return "", "", selected_index
        next_start = (
            report_headers[selected_index + 1].start()
            if selected_index + 1 < len(report_headers)
            else len(stdout)
        )
        shape_match = re.search(
            r'^\s*Shape:\s*(.+?)\s*$',
            stdout[selected.end():next_start],
            re.MULTILINE,
        )
        return (
            selected.group(1).strip(),
            shape_match.group(1).strip() if shape_match else "",
            selected_index,
        )

    # Pattern for accuracy results: name  max_diff=X  tol=Y  [PASS/FAIL]
    # Handles ANSI color codes like [92mPASS[0m
    accuracy_pattern = re.compile(
        r'^\s*(\S+(?:\s+\([^)]+\))?)\s+'  # test name (may include parentheses)
        r'max_diff=(\S+)\s+'  # max_diff value
        r'tol=(\S+)\s+'  # tolerance value
        r'\[(?:\x1b\[\d+m)?(PASS|FAIL)(?:\x1b\[\d+m)?\]',  # status with optional ANSI
        re.MULTILINE
    )

    # Pattern for tabular accuracy results (comprehensive GEMV tests):
    # name     MxK     max_diff    mean_diff    tol    [PASS/FAIL]
    # Example: Q4_K_tiny     1x256     1.14e-05     1.14e-05      1e-03  [PASS]
    tabular_accuracy_pattern = re.compile(
        r'^\s*(\S+)\s+'  # test name
        r'(\d+x\d+)\s+'  # dimensions MxK
        r'(\d+\.?\d*e?[+-]?\d*)\s+'  # max_diff
        r'(\d+\.?\d*e?[+-]?\d*)\s+'  # mean_diff
        r'(\d+\.?\d*e?[+-]?\d*)\s+'  # tolerance
        r'\[?(?:\x1b\[\d+m)?(PASS|FAIL)(?:\x1b\[\d+m)?\]?',  # status
        re.MULTILINE
    )

    # Pattern for "Test N: name" followed by "[PASS] max_diff = X" format
    # Example:
    #   Test 1: Q4_K Dequantization
    #     [PASS] max_diff = 0.00e+00
    test_n_pattern = re.compile(
        r'Test\s+\d+:\s+(.+?)[\n\r]+\s*'  # "Test N: name" line
        r'\[(?:\x1b\[\d+m)?(PASS|FAIL)(?:\x1b\[\d+m)?\]\s+'  # [PASS/FAIL]
        r'max_diff\s*=\s*(\d+\.?\d*e?[+-]?\d*)',  # max_diff = X
        re.MULTILINE
    )

    # Pattern for performance results: name  pytorch_time  c_time  speedup
    perf_pattern = re.compile(
        r'^\s*(\S+(?:\s+\([^)]+\))?)\s+'  # test name
        r'(\d+\.?\d*)\s+'  # pytorch time (us)
        r'(\d+\.?\d*)\s+'  # c kernel time (us)
        r'(?:\x1b\[\d+m)?(\d+\.?\d*)x',  # speedup with optional ANSI
        re.MULTILINE
    )

    # Collect matches first, then join accuracy and timing by report context and
    # occurrence. A display label alone is not a stable test-case identity.
    for match in accuracy_pattern.finditer(stdout):
        events.append(
            (
                match.start(),
                "accuracy",
                match.group(1).strip(),
                "",
                {
                    "max_diff": float(match.group(2)),
                    "tolerance": float(match.group(3)),
                    "status": match.group(4).lower(),
                },
            )
        )

    # Also extract from tabular format (comprehensive GEMV tests)
    for match in tabular_accuracy_pattern.finditer(stdout):
        events.append(
            (
                match.start(),
                "accuracy",
                match.group(1).strip(),
                match.group(2),
                {
                    "max_diff": float(match.group(3)),
                    "tolerance": float(match.group(5)),
                    "status": match.group(6).lower(),
                },
            )
        )

    # Extract from "Test N: name" format (Q4_K/Q6_K kernel tests)
    for match in test_n_pattern.finditer(stdout):
        events.append(
            (
                match.start(),
                "accuracy",
                match.group(1).strip(),
                "",
                {
                    "max_diff": float(match.group(3)),
                    "tolerance": None,
                    "status": match.group(2).lower(),
                },
            )
        )

    # Extract unittest/test_vision.py style blocks:
    #   --- Testing position_embeddings_add_tiled_2d (...) ---
    #   PyTorch time: 0.601 ms
    #   C Kernel time: 0.869 ms
    #   Max diff: 0.00e+00
    vision_block_pattern = re.compile(
        r'^--- Testing\s+(.+?)\s+---\s*(.*?)(?=^--- Testing|\Z)',
        re.MULTILINE | re.DOTALL,
    )
    for block_match in vision_block_pattern.finditer(stdout):
        block_name = block_match.group(1).strip()
        block = block_match.group(2)
        max_diff_matches = list(
            re.finditer(r'^\s*(?:(Q|K)\s+)?[Mm]ax diff:\s*(\d+\.?\d*e?[+-]?\d*)', block, re.MULTILINE)
        )
        if not max_diff_matches:
            continue

        pytorch_time_ms = None
        c_time_ms = None
        pytorch_time_match = re.search(r'PyTorch time:\s*(\d+\.?\d*)\s*ms', block)
        c_time_match = re.search(r'C Kernel time:\s*(\d+\.?\d*)\s*ms', block)
        if pytorch_time_match:
            pytorch_time_ms = float(pytorch_time_match.group(1))
        if c_time_match:
            c_time_ms = float(c_time_match.group(1))

        for diff_match in max_diff_matches:
            suffix = diff_match.group(1)
            name = f"{block_name} {suffix}" if suffix else block_name
            payload = {
                "max_diff": float(diff_match.group(2)),
                "tolerance": None,
                "status": "not_tested",
            }
            if c_time_ms is not None:
                payload.update(
                    pytorch_time_us=(
                        pytorch_time_ms * 1000.0 if pytorch_time_ms is not None else None
                    ),
                    c_time_us=c_time_ms * 1000.0,
                    speedup=(
                        pytorch_time_ms / c_time_ms
                        if pytorch_time_ms is not None and c_time_ms > 0
                        else None
                    ),
                )
            events.append(
                (block_match.start() + diff_match.start(), "measurement", name, "", payload)
            )

    # Extract performance results
    for match in perf_pattern.finditer(stdout):
        events.append(
            (
                match.start(),
                "performance",
                match.group(1).strip(),
                "",
                {
                    "pytorch_time_us": float(match.group(2)),
                    "c_time_us": float(match.group(3)),
                    "speedup": float(match.group(4)),
                },
            )
        )

    records: dict[str, dict] = {}
    occurrence_counts: dict[str, int] = {}
    unmatched_accuracy: dict[tuple[int, str], list[str]] = {}

    def identity(
        position: int, name: str, explicit_config: str
    ) -> tuple[str, str, tuple[int, str]]:
        report_name, report_shape, report_index = report_context(position)
        configuration = explicit_config or report_shape
        parts = [part for part in (report_name, configuration, name) if part]
        base_id = " :: ".join(parts)
        return base_id, configuration, (report_index, base_id)

    for position, kind, name, explicit_config, payload in sorted(events, key=lambda row: row[0]):
        base_id, configuration, match_id = identity(position, name, explicit_config)
        if kind == "performance" and unmatched_accuracy.get(match_id):
            case_id = unmatched_accuracy[match_id].pop(0)
            records[case_id].update(payload)
            records[case_id]["evidence_kind"] = "numerical_and_performance"
            continue

        occurrence = occurrence_counts.get(base_id, 0) + 1
        occurrence_counts[base_id] = occurrence
        case_id = base_id if occurrence == 1 else f"{base_id} :: occurrence {occurrence}"
        if kind == "performance":
            status = "not_tested"
            evidence_kind = "performance"
        elif kind == "measurement":
            status = "not_tested"
            evidence_kind = (
                "numerical_measurement_and_performance"
                if payload.get("c_time_us") is not None
                else "numerical_measurement"
            )
        else:
            status = payload["status"]
            evidence_kind = "numerical"

        record = {
            "case_id": case_id,
            "name": name,
            "configuration": configuration,
            "status": status,
            "evidence_kind": evidence_kind,
            "max_diff": None,
            "tolerance": None,
            "c_time_us": None,
            "pytorch_time_us": None,
            "speedup": None,
            **payload,
        }
        records[case_id] = record
        if kind == "accuracy":
            unmatched_accuracy.setdefault(match_id, []).append(case_id)

    structured = []
    for line in stdout.splitlines():
        if not line.startswith("CKE_NUMERICAL_CASE "):
            continue
        payload = json.loads(line.split(" ", 1)[1])
        status = payload["status"]
        maximum, tolerance = payload.get("max_diff"), payload.get("tolerance")
        if status not in {"pass", "fail", "not_tested"}:
            raise ValueError("invalid numerical case status")
        if status == "pass" and (tolerance is None or invalid_measurement(maximum, tolerance)):
            raise ValueError("PASS numerical case has invalid metrics")
        structured.append(SubTestResult(
            name=payload["name"], case_id=payload["case_id"], status=status,
            max_diff=maximum, tolerance=tolerance,
            configuration=payload.get("configuration", ""),
            metadata={k: v for k, v in payload.items() if k not in
                      {"name", "case_id", "status", "max_diff", "tolerance", "configuration"}},
        ))
    return [SubTestResult(**record) for record in records.values()] + structured


@dataclass
class SubTestResult:
    """Individual test within a test file (e.g., per-kernel result)."""
    name: str
    status: str  # "pass", "fail", "not_tested"
    max_diff: Optional[float] = None
    tolerance: Optional[float] = None
    c_time_us: Optional[float] = None
    pytorch_time_us: Optional[float] = None
    speedup: Optional[float] = None
    case_id: str = ""
    configuration: str = ""
    evidence_kind: str = "numerical"
    metadata: dict = field(default_factory=dict)


@dataclass
class TestResult:
    name: str
    category: str
    status: str  # "pass", "fail", "skip", "timeout"
    duration_sec: float
    stdout: str = ""
    stderr: str = ""
    error_msg: str = ""
    perf_metric: Optional[float] = None  # GFLOPS, samples/sec, etc.
    perf_unit: str = ""
    baseline_perf: Optional[float] = None
    perf_delta_pct: Optional[float] = None
    sub_tests: list = field(default_factory=list)  # List of SubTestResult
    execution_kind: str = ""
    execution_id: str = ""
    execution_args: list[str] = field(default_factory=list)


@dataclass
class TestSuite:
    name: str
    category: str
    test_file: Path
    timeout_sec: int = 120
    perf_pattern: Optional[str] = None  # Regex to extract perf metric
    ci_skip: bool = False  # Skip in CI mode (tests requiring full shared library)
    unittest_targets: tuple[str, ...] = ()
    explicit_only: bool = False
    pytest: bool = False
    perf_unit: str = "unit"


def prepare_local_build() -> TestResult:
    """Build inside a clean local worktree and retain preparation evidence."""
    allowed_cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    started = time.time()
    command = ["make", f"-j{allowed_cpus}"]
    try:
        prepared = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=1800,
        )
        status = "pass" if prepared.returncode == 0 else "fail"
        error = "" if prepared.returncode == 0 else f"make exited {prepared.returncode}"
        stdout = prepared.stdout
        stderr = prepared.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        status = "fail"
        error = f"{type(exc).__name__}: {exc}"
        stdout = ""
        stderr = ""
    return TestResult(
        name="Local engine build preparation",
        category="inference",
        status=status,
        duration_sec=time.time() - started,
        stdout=_trim_output(stdout, FAIL_STDOUT_CHARS, keep_head_tail=True),
        stderr=_trim_output(stderr, FAIL_STDERR_CHARS, keep_head_tail=True),
        error_msg=error,
        execution_kind="command",
        execution_id="make",
        execution_args=[f"-j{allowed_cpus}"],
    )


# Tests to skip in CI mode (use --ci flag)
# Currently empty - SmolLM-135M is downloaded in CI workflow
CI_SKIP_TESTS = set()

# Define all test suites
TEST_SUITES = {
    "v8_qk_normalization": TestSuite(
        "Query and Key Normalization", "kernels", UNITTEST_DIR / "test_qk_norm.py",
    ),
    "v8_qk_backward_blocks": TestSuite(
        "QK Scale Gradient Block Boundaries", "training",
        ROOT / "tests" / "test_v8_qk_backward_blocks.py", pytest=True,
    ),
    "v8_f16_gemm_contract": TestSuite(
        "F16 GEMM llama.cpp Contract", "kernels",
        ROOT / "unittest" / "test_f16_gemm_llama_contract.py",
    ),
    "v8_speculative_topk": TestSuite(
        "Speculative Greedy Verification and Commit", "kernels",
        ROOT / "unittest" / "test_topk.py",
    ),
    "v8_kv_storage_bf16": TestSuite(
        "BF16 KV Cache Storage", "kernels",
        ROOT / "unittest" / "bf16" / "test_kv_cache_storage_bf16.py",
    ),
    "v8_moe_softmax_topk": TestSuite(
        "MoE Softmax Router", "kernels",
        ROOT / "unittest" / "test_moe_softmax_topk_router.py", pytest=True,
    ),
    "v8_shared_moe_q8": TestSuite(
        "Q8 Shared Expert Workspace", "kernels",
        ROOT / "unittest" / "test_moe_swiglu_shared_q8_0.py", pytest=True,
    ),
    "v8_multimodal_bridge_kernels": TestSuite(
        "Multimodal Position and Prefix Kernels", "kernels",
        ROOT / "unittest" / "test_multimodal_bridge_kernels.py", pytest=True,
    ),
    "v8_split_qkv_packed": TestSuite(
        "Packed QKV Head Layout", "kernels",
        ROOT / "unittest" / "test_split_qkv_packed_head_major.py", pytest=True,
    ),
    "v8_q5_1_prefill_m4": TestSuite(
        "Q5_1 Prefill Tile and Tails", "kernels",
        ROOT / "unittest" / "test_q5_1_q8_1_prefill_m4.py", pytest=True,
    ),
    "v8_attention_llama_regular": TestSuite(
        "Gemma Regular Attention", "kernels",
        ROOT / "unittest" / "test_attention_llama_regular.py", pytest=True,
    ),
    "v8_granite_docling_encoder": TestSuite(
        "Granite Docling Online Attention", "kernels",
        ROOT / "tests" / "test_v8_granite_docling_encoder.py", pytest=True,
    ),
    "v8_cohere_asr_v2_attention": TestSuite(
        "Cohere ASR Cross Attention", "kernels",
        ROOT / "tests" / "test_v8_cohere_asr_v2_attention.py", pytest=True,
    ),
    "v8_cross_backward": TestSuite(
        "Noncausal attention VJP vs ordered reference", "training",
        ROOT / "tests" / "test_v8_attention_cross_backward.py", pytest=True,
    ),
    "bf16_gemm_storage": TestSuite(
        "BF16 GEMM dispatch and workspace vs PyTorch", "bf16",
        BF16_DIR / "test_gemm_storage_contract_bf16.py",
    ),
    "bf16_gelu_erf_storage": TestSuite(
        "BF16 gelu erf storage", "bf16",
        BF16_DIR / "test_gelu_erf_storage_bf16.py",
    ),
    "bf16_gelu_pytorch_tanh_storage": TestSuite(
        "BF16 gelu pytorch tanh storage", "bf16",
        BF16_DIR / "test_gelu_pytorch_tanh_storage_bf16.py",
    ),
    "bf16_layernorm_storage_contract": TestSuite(
        "BF16 layernorm storage contract", "bf16",
        BF16_DIR / "test_layernorm_storage_contract_bf16.py",
    ),
    "bf16_patch_projection_native": TestSuite(
        "BF16 patch projection native", "bf16",
        BF16_DIR / "test_patch_projection_native_bf16.py",
    ),
    "bf16_qk_norm_pytorch_storage": TestSuite(
        "BF16 qk norm pytorch storage", "bf16",
        BF16_DIR / "test_qk_norm_pytorch_storage_bf16.py",
    ),
    "bf16_rmsnorm_pytorch_storage": TestSuite(
        "BF16 rmsnorm pytorch storage", "bf16",
        BF16_DIR / "test_rmsnorm_pytorch_storage_bf16.py",
    ),
    "bf16_swiglu_pytorch_storage": TestSuite(
        "BF16 swiglu pytorch storage", "bf16",
        BF16_DIR / "test_swiglu_pytorch_storage_bf16.py",
    ),
    "bf16_text_mrope_pytorch": TestSuite(
        "BF16 text mrope pytorch", "bf16",
        BF16_DIR / "test_text_mrope_pytorch_bf16.py",
    ),
    "bf16_vision_position_fp32_interp": TestSuite(
        "BF16 vision position fp32 interp", "bf16",
        BF16_DIR / "test_vision_position_fp32_interp_bf16.py",
    ),
    "bf16_residual_storage": TestSuite(
        "BF16 residual storage and aliases vs PyTorch", "bf16",
        BF16_DIR / "test_residual_storage_contract_bf16.py",
    ),
    "softplus_gate": TestSuite(
        "Softplus head gate broadcast", "kernels",
        UNITTEST_DIR / "test_attn_gate_softplus_mul.py", pytest=True,
    ),
    "gemm_batch_int8": TestSuite(
        "INT8 batch GEMM vs NumPy", "kernels", UNITTEST_DIR / "test_gemm_batch_int8.py",
        timeout_sec=300,
    ),
    "v8_gemm_backward": TestSuite(
        "GEMM backward shape sweep", "training",
        ROOT / "tests" / "check_gemm_backward_parity_v8.py", pytest=False,
    ),
    "v8_indexed_rows": TestSuite(
        "Indexed rows training", "training",
        ROOT / "tests" / "test_v8_indexed_rows_training.py", pytest=True,
    ),
    "moe_swiglu_expert": TestSuite(
        "SwiGLU expert gradients", "training",
        ROOT / "unittest" / "test_moe_swiglu_expert.py", pytest=True,
    ),
    "projection_train_kernel": TestSuite(
        "BF16 projection kernel gradients", "training",
        ROOT / "tests" / "test_projection_bf16_train_kernel.py", pytest=True,
    ),
    "v8_clef_mixed": TestSuite(
        "Mixed CLEF training", "training",
        ROOT / "tests" / "test_v8_clef_mixed_training.py", pytest=True,
    ),
    "v8_provider_gradients": TestSuite(
        "Provider Gradients vs PyTorch", "training",
        ROOT / "tests" / "test_v8_provider_gradients.py", pytest=True,
    ),
    "v8_hyper_training": TestSuite(
        "Hyper-Connection Training vs PyTorch", "training",
        ROOT / "tests" / "test_v8_hyper_training.py", pytest=True,
    ),
    "v8_packed_adjoint": TestSuite(
        "Generated Packed Projection and LoRA Training", "training",
        ROOT / "tests" / "test_v8_packed_lora_training.py", pytest=True,
    ),
    "v8_platform_oracles": TestSuite(
        "Hardware-specific BF16 comparisons", "bf16",
        ROOT / "tests/test_v8_platform_oracles.py", pytest=True, timeout_sec=420,
    ),
    "v8_gate_providers": TestSuite(
        "Recurrent Gates and Activation Providers vs PyTorch", "kernels",
        ROOT / "tests/test_v8_gate_providers.py", pytest=True,
    ),
    "v8_circuit_providers": TestSuite(
        "Circuit Provider Numerical Comparisons", "kernels",
        ROOT / "tests" / "test_v8_circuit_providers.py", pytest=True,
    ),
    "v8_fusion_leaf_replay": TestSuite(
        "Fusion kernel replay", "kernels",
        ROOT / "tests" / "test_v8_fusion_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_lifecycle_leaf_replay": TestSuite(
        "Lifecycle kernel replay", "kernels",
        ROOT / "tests" / "test_v8_lifecycle_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_bfserve_leaf_replay": TestSuite(
        "Bfserve kernel replay", "kernels",
        ROOT / "tests" / "test_v8_bfserve_leaf_replay.py", timeout_sec=1200, pytest=True,
    ),
    "v8_capacity_leaf_replay": TestSuite(
        "Capacity kernel replay", "kernels",
        ROOT / "tests" / "test_v8_capacity_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_panel_leaf_replay": TestSuite(
        "Panel kernel replay", "kernels",
        ROOT / "tests" / "test_v8_panel_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_spr_leaf_replay": TestSuite(
        "Spr kernel replay", "kernels",
        ROOT / "tests" / "test_v8_spr_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_neon_leaf_replay": TestSuite(
        "AArch64 NEON kernel replay", "kernels",
        ROOT / "tests" / "test_v8_neon_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_ggml_leaf_replay": TestSuite(
        "GGML oracle replay", "kernels",
        ROOT / "tests" / "test_v8_ggml_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_hooks_leaf_replay": TestSuite(
        "Hooks kernel replay", "kernels",
        ROOT / "tests" / "test_v8_hooks_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_layers_leaf_replay": TestSuite(
        "Layers kernel replay", "kernels",
        ROOT / "tests" / "test_v8_layers_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_records_leaf_replay": TestSuite(
        "Records kernel replay", "kernels",
        ROOT / "tests" / "test_v8_records_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_window_leaf_replay": TestSuite(
        "Window kernel replay", "kernels",
        ROOT / "tests" / "test_v8_window_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_tiles_leaf_replay": TestSuite(
        "Tiles kernel replay", "kernels",
        ROOT / "tests" / "test_v8_tiles_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_buffers_leaf_replay": TestSuite(
        "Buffers kernel replay", "kernels",
        ROOT / "tests" / "test_v8_buffers_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_delta_leaf_replay": TestSuite(
        "Delta kernel replay", "kernels",
        ROOT / "tests" / "test_v8_delta_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_workspace_leaf_replay": TestSuite(
        "Workspace kernel replay", "kernels",
        ROOT / "tests" / "test_v8_workspace_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_cache_leaf_replay": TestSuite(
        "Cache kernel replay", "kernels",
        ROOT / "tests" / "test_v8_cache_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_discovery_leaf_replay": TestSuite(
        "Provider discovery replay", "kernels",
        ROOT / "tests" / "test_v8_discovery_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_lowbit_leaf_replay": TestSuite(
        "Low bit projections replay", "kernels",
        ROOT / "tests" / "test_v8_lowbit_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_audio_leaf_replay": TestSuite(
        "Audio plans and transforms replay", "kernels",
        ROOT / "tests" / "test_v8_audio_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_scalar_leaf_replay": TestSuite(
        "Scalar results and workspace replay", "kernels",
        ROOT / "tests" / "test_v8_scalar_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_packing_leaf_replay": TestSuite(
        "Packing and projection kernel replay", "kernels",
        ROOT / "tests" / "test_v8_packing_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_feedforward_leaf_replay": TestSuite(
        "Feedforward kernel replay", "kernels",
        ROOT / "tests" / "test_v8_feedforward_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_state_leaf_replay": TestSuite(
        "State transition kernel replay", "kernels",
        ROOT / "tests" / "test_v8_state_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_sparse_leaf_replay": TestSuite(
        "Sparse and latent attention kernel replay", "kernels",
        ROOT / "tests" / "test_v8_sparse_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_recurrent_leaf_replay": TestSuite(
        "Recurrent kernel replay", "kernels",
        ROOT / "tests" / "test_v8_recurrent_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_attention_leaf_replay": TestSuite(
        "Attention kernel replay", "kernels",
        ROOT / "tests" / "test_v8_attention_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_bf16_panel_projection": TestSuite(
        "Bf16 panel projection", "kernels",
        ROOT / "tests" / "test_v8_bf16_panel_projection.py", timeout_sec=1200, pytest=True,
    ),
    "v8_bison_generated_layer": TestSuite(
        "Bison generated layer", "kernels",
        ROOT / "tests" / "test_v8_bison_generated_layer.py", timeout_sec=1200, pytest=True,
    ),
    "v8_comparison_replay": TestSuite(
        "Comparison replay", "kernels",
        ROOT / "tests" / "test_v8_comparison_replay.py", timeout_sec=1200, pytest=True,
    ),
    "v8_dense_contracts": TestSuite(
        "Dense contracts", "kernels",
        ROOT / "tests" / "test_v8_dense_contracts.py", timeout_sec=1200, pytest=True,
    ),
    "v8_drama3_bf16_tower": TestSuite(
        "Drama3 bf16 tower", "kernels",
        ROOT / "tests" / "test_v8_drama3_bf16_tower.py", timeout_sec=1200, pytest=True,
    ),
    "v8_groundhog_moe": TestSuite(
        "Groundhog moe", "kernels",
        ROOT / "tests" / "test_v8_groundhog_moe.py", timeout_sec=1200, pytest=True,
    ),
    "v8_groundhog_score_providers": TestSuite(
        "Groundhog score providers", "kernels",
        ROOT / "tests" / "test_v8_groundhog_score_providers.py", timeout_sec=1200, pytest=True,
    ),
    "v8_muon_training": TestSuite(
        "Muon training", "kernels",
        ROOT / "tests" / "test_v8_muon_training.py", timeout_sec=1200, pytest=True,
    ),
    "v8_numerical_leaf_replay": TestSuite(
        "Numerical leaf replay", "kernels",
        ROOT / "tests" / "test_v8_numerical_leaf_replay.py", timeout_sec=1200, pytest=True,
    ),
    "v8_relative_position_terms": TestSuite(
        "Relative position terms", "kernels",
        ROOT / "tests" / "test_v8_relative_position_terms.py", timeout_sec=1200, pytest=True,
    ),
    "v8_sam_full_stack": TestSuite(
        "Sam full stack", "kernels",
        ROOT / "tests" / "test_v8_sam_full_stack.py", timeout_sec=1200, pytest=True,
    ),
    "v8_sigma_native_session": TestSuite(
        "Sigma native session", "kernels",
        ROOT / "tests" / "test_v8_sigma_native_session.py", timeout_sec=1200, pytest=True,
    ),
    "v8_unlimited_ocr_bridge": TestSuite(
        "Unlimited ocr bridge", "kernels",
        ROOT / "tests" / "test_v8_unlimited_ocr_bridge.py", timeout_sec=1200, pytest=True,
    ),
    "v8_unlimited_ocr_clip": TestSuite(
        "Unlimited ocr clip", "kernels",
        ROOT / "tests" / "test_v8_unlimited_ocr_clip.py", timeout_sec=1200, pytest=True,
    ),
    "v8_unlimited_ocr_routed_prefill": TestSuite(
        "Unlimited ocr routed prefill", "kernels",
        ROOT / "tests" / "test_v8_unlimited_ocr_routed_prefill.py", timeout_sec=1200, pytest=True,
    ),
    "v8_expert_leaf_replay": TestSuite(
        "Routed and shared expert replay", "kernels",
        ROOT / "tests" / "test_v8_expert_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_operator_leaf_replay": TestSuite(
        "Normalization, routing, loss and vision replay", "kernels",
        ROOT / "tests" / "test_v8_operator_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_input_leaf_replay": TestSuite(
        "Input, convolution, projection and normalization replay", "kernels",
        ROOT / "tests" / "test_v8_input_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_migrated_leaf_replay": TestSuite(
        "Map-owned provider ABI replay", "kernels",
        ROOT / "tests" / "test_v8_migrated_leaf_replay.py", timeout_sec=900, pytest=True,
    ),
    "v8_composite_leaf_replay": TestSuite(
        "Fused, routed and private provider replay", "kernels",
        ROOT / "tests" / "test_v8_composite_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_dense_leaf_replay": TestSuite(
        "Dense matrix, storage and input gradient replay", "kernels",
        ROOT / "tests" / "test_v8_dense_leaf_replay.py", timeout_sec=420, pytest=True,
    ),
    "v8_quantized_leaf_replay": TestSuite(
        "Quantized matrix, vector and input gradient replay", "kernels",
        ROOT / "tests" / "test_v8_quantized_leaf_replay.py", timeout_sec=600, pytest=True,
    ),
    "v8_provider_leaf_parity": TestSuite(
        "Generated kernel projections, reductions, rotations and guidance", "kernels",
        ROOT / "tests" / "test_v8_provider_leaf_parity.py", timeout_sec=420, pytest=True,
    ),
    "v8_decoder_reductions": TestSuite(
        "Tree64 Decoder and Routed Expert Reductions", "parity",
        ROOT / "tests" / "test_v8_decoder_reductions.py", timeout_sec=420, pytest=True,
    ),
    "v8_block_compositions": TestSuite(
        "Mixed prefix ordered pairs and tied training", "training",
        ROOT / "tests/test_v8_block_compositions.py", timeout_sec=420, pytest=True,
    ),
    "v8_mixed_prefix": TestSuite(
        "Mixed Prefix Generated FP32 Parity", "parity",
        ROOT / "tests" / "test_mixed_prefix_v8.py", timeout_sec=420, pytest=True,
    ),
    "v8_wide_decoder": TestSuite(
        "Nano Wide Decoder Operation Parity", "parity",
        ROOT / "tests" / "test_v8_wide_decoder.py", timeout_sec=420, pytest=True,
    ),
    "v8_checked_bf16_projection": TestSuite(
        "Checked BF16 Projection and Replay", "parity",
        ROOT / "tests" / "test_v8_linear_rows_bf16_checked.py", timeout_sec=420, pytest=True,
    ),
    "v8_direct_layout_attention": TestSuite(
        "Direct Layout Attention and Cache Contracts", "parity",
        ROOT / "tests" / "test_v8_direct_layout_attention.py", timeout_sec=420, pytest=True,
    ),
    "v8_grid_encoder": TestSuite(
        "Grid Encoder Generated Parity", "parity",
        ROOT / "tests" / "test_v8_grid_encoder.py", timeout_sec=420, pytest=True,
    ),
    "v8_embedding_batch": TestSuite(
        "Generated BERT Batch Isolation and Normalized Readouts", "parity",
        ROOT / "tests" / "test_v8_embedding_batch.py", timeout_sec=420, pytest=True,
    ),
    "v8_clip_grid": TestSuite(
        "CLIP Grid Generated Parity", "parity",
        ROOT / "tests" / "test_v8_clip_grid.py", timeout_sec=420, pytest=True,
    ),
    # Core kernel tests (FP32)
    "gemm": TestSuite("GEMM", "kernels", UNITTEST_DIR / "test_gemm.py"),
    "gemm_variants": TestSuite("GEMM Variants", "kernels", UNITTEST_DIR / "test_gemm_variants.py"),
    "f32_gemm_row_reuse": TestSuite(
        "FP32 Production Row Reuse and Output Ownership", "kernels",
        ROOT / "tests" / "test_v8_f32_gemm_row_reuse.py"),
    "q4k_tile_schedule": TestSuite(
        "Packed Q4 Tile Scheduling", "kernels",
        ROOT / "tests" / "test_q4k_llama_performance_gate.py", timeout_sec=120),
    "gemm_microkernel": TestSuite("GEMM Microkernel", "kernels", UNITTEST_DIR / "test_gemm_microkernel.py"),
    "add_bf16": TestSuite("BF16 Add Stored-Value Oracle", "kernels", UNITTEST_DIR / "test_add.py"),
    "gemm_fused": TestSuite("GEMM Fused", "kernels", UNITTEST_DIR / "test_gemm_fused.py"),
    "relu": TestSuite("ReLU", "kernels", UNITTEST_DIR / "test_relu.py"),
    "gelu": TestSuite("GELU", "kernels", UNITTEST_DIR / "test_gelu.py"),
    "sigmoid": TestSuite("Sigmoid", "kernels", UNITTEST_DIR / "test_sigmoid.py"),
    "softmax": TestSuite("Softmax", "kernels", UNITTEST_DIR / "test_softmax.py"),
    "swiglu": TestSuite("SwiGLU", "kernels", UNITTEST_DIR / "test_swiglu.py"),
    "layernorm": TestSuite("LayerNorm", "kernels", UNITTEST_DIR / "test_layernorm.py"),
    "rmsnorm": TestSuite("RMSNorm", "kernels", UNITTEST_DIR / "test_rmsnorm.py"),
    "rope": TestSuite("RoPE", "kernels", UNITTEST_DIR / "test_rope.py"),
    "embedding": TestSuite("Embedding", "kernels", UNITTEST_DIR / "test_embedding.py"),
    "attention": TestSuite("Attention", "kernels", UNITTEST_DIR / "test_attention.py"),
    "bf16_exact_output_lanes": TestSuite(
        "v8 BF16 exact output-lane SIMD", "kernels",
        ROOT / "tests" / "test_v8_bf16_exact_output_lanes.py", timeout_sec=180,
    ),
    "attention_matmul_tail": TestSuite(
        "AVX-512 Attention Matmul Tail", "kernels",
        ROOT / "tests" / "test_v8_attention_matmul_tail.py", timeout_sec=180,
    ),
    "attention_softmax_exact": TestSuite(
        "AVX-512 Attention Softmax Exact Reduction", "kernels",
        ROOT / "tests" / "test_v8_attention_softmax_exact.py", timeout_sec=180,
    ),
    "gelu_ggml_parallel": TestSuite(
        "GGML GELU independent-output parallelism", "kernels",
        ROOT / "tests" / "test_v8_gelu_ggml_parallel.py", timeout_sec=180,
    ),
    "encoder_row_parallel": TestSuite(
        "Encoder RoPE and LayerNorm independent-row dispatch", "kernels",
        ROOT / "tests" / "test_v8_encoder_row_parallel.py", timeout_sec=180,
    ),
    "regular_fp16_decode_heads": TestSuite(
        "Regular FP16 Decode Head Scheduling", "kernels",
        ROOT / "tests" / "test_v8_regular_fp16_decode_heads.py", timeout_sec=120,
    ),
    "attention_sliding": TestSuite("Attention Sliding Window", "kernels", UNITTEST_DIR / "test_attention_sliding_contract.py"),
    "attention_gemma3_arithmetic": TestSuite(
        "Gemma3 Attention Arithmetic Fixture", "kernels",
        ROOT / "tests" / "test_v8_gemma3_attention_arithmetic_fixture.py",
        timeout_sec=180,
    ),
    "kv_cache": TestSuite("KV Cache Attention", "kernels", UNITTEST_DIR / "test_kv_cache_attention.py"),
    "kv_cache_decode": TestSuite("KV Cache Decode", "kernels", UNITTEST_DIR / "test_kv_cache_layer_decode.py"),
    "fused_attention_decode": TestSuite("Fused Attention Decode", "kernels", UNITTEST_DIR / "test_fused_attention_decode.py"),
    "fused_swiglu_decode": TestSuite("Fused SwiGLU Decode", "kernels", UNITTEST_DIR / "test_fused_swiglu_decode.py"),
    "mlp": TestSuite("MLP", "kernels", UNITTEST_DIR / "test_mlp.py"),
    "cross_entropy": TestSuite("Cross Entropy", "kernels", UNITTEST_DIR / "test_cross_entropy.py"),
    "optimizer": TestSuite("Optimizer (AdamW/SGD)", "training", UNITTEST_DIR / "test_optimizer.py"),
    "lm_head_litmus": TestSuite("LM Head Litmus", "kernels", UNITTEST_DIR / "test_lm_head_litmus.py"),
    "deepseek_reference": TestSuite("DeepSeek Reference Kernels", "kernels", UNITTEST_DIR / "test_deepseek_reference_kernels.py", pytest=True),
    "yarn_rope_explicit_positions": TestSuite("YaRN RoPE Position Providers", "kernels", UNITTEST_DIR / "test_instella_yarn_rope.py"),
    "relu2": TestSuite("ReLU2", "kernels", UNITTEST_DIR / "test_relu2.py"),
    "nemotron_router": TestSuite("Nemotron Group-Limited Router", "kernels", UNITTEST_DIR / "test_nemotron_router.py"),
    "moe_relu2_expert": TestSuite("MoE ReLU2 Expert", "kernels", UNITTEST_DIR / "test_moe_relu2_expert.py"),
    "mamba2_reference": TestSuite("Mamba2 Reference Kernels", "kernels", UNITTEST_DIR / "test_mamba2_reference.py", pytest=True),
    "rwkv7_reference": TestSuite("RWKV-7 FP32 Decode Reference", "kernels", UNITTEST_DIR / "test_rwkv_decode.py"),
    "rwkv7_block": TestSuite("RWKV-7 Composite Block versus PyTorch", "kernels", UNITTEST_DIR / "test_rwkv7_block.py"),
    "gemma4_assistant": TestSuite("Gemma4 Assistant/MTP Kernels", "kernels", UNITTEST_DIR / "test_gemma4_assistant_kernels.py", pytest=True),
    "gemma4_bf16_reduction": TestSuite(
        "Gemma4 BF16 Projection Reduction Oracle", "parity",
        ROOT / "tests" / "test_v8_gemma4_bf16_reduction_oracle.py",
    ),
    "gemma4v_position_add_order": TestSuite(
        "Gemma4V Position Addition Order", "parity",
        ROOT / "tests" / "test_v8_gemma4v_position_add_order.py",
    ),
    "gemma4v_f16_projection_n8": TestSuite(
        "Gemma4V FP16 Projection Tile Contract", "kernels",
        ROOT / "tests" / "test_v8_gemm_f16_clipped_n8.py",
    ),
    "vision": TestSuite("Vision", "kernels", UNITTEST_DIR / "test_vision.py"),
    "sequence_tensors": TestSuite(
        "Generated sequence tensors and transducer vs NumPy", "kernels",
        ROOT / "tests" / "test_sequence_tensors.py", pytest=True, timeout_sec=300,
    ),
    "audio_kaldi_fbank": TestSuite(
        "Generated Kaldi filterbank vs NumPy and TinyASR", "kernels",
        ROOT / "tests" / "test_audio_kaldi_fbank.py", pytest=True,
    ),
    "audio_frontend": TestSuite(
        "Audio Log-Mel Frontend", "kernels", UNITTEST_DIR / "test_audio.py"
    ),
    "audio_transformer_primitives": TestSuite(
        "Audio Transformer Primitives", "kernels", UNITTEST_DIR / "test_audio_encoder.py"
    ),
    "v8_gpt_oss": TestSuite(
        "GPT-OSS Generated Sink Attention and MXFP4 Replay", "parity",
        ROOT / "tests" / "test_v8_gpt_oss.py", timeout_sec=420, pytest=True,
    ),
    "v8_lfm2": TestSuite(
        "LFM2 Generated Gated Convolution and GQA Replay", "parity",
        ROOT / "tests" / "test_v8_lfm2.py", timeout_sec=420, pytest=True,
    ),
    "v8_deepseek_lite": TestSuite(
        "DeepSeek V2 Lite Generated MLA and Routed Experts", "parity",
        ROOT / "tests" / "test_v8_deepseek_lite.py", timeout_sec=420, pytest=True,
    ),
    "v8_glm4v": TestSuite(
        "GLM-4.6V-Flash Text Rotary and Cache Replay", "parity",
        ROOT / "tests" / "test_v8_glm4v.py", timeout_sec=420, pytest=True,
    ),
    "tts_kokoro_shape_bounds": TestSuite(
        "TTS Kokoro Extent and Duration Expansion", "kernels",
        ROOT / "tests" / "test_v8_kokoro_shape_bounds.py",
    ),
    "tts_phonon31m_codec_ingress": TestSuite(
        "Phonon 31M Generated Mimi Codec Ingress", "inference",
        ROOT / "tests" / "test_v8_phonon31m_codec_ingress.py", pytest=True,
    ),
    "tts_drama3_codec_rvq": TestSuite(
        "Drama 3 Generated Semantic and Residual Codebook Reconstruction", "inference",
        ROOT / "tests" / "test_v8_drama3_codec_rvq.py", pytest=True,
    ),
    "tts_drama3_codec_transformer": TestSuite(
        "Drama 3 Generated Codebooks and Codec Transformer", "inference",
        ROOT / "tests" / "test_v8_drama3_codec_transformer.py", timeout_sec=180, pytest=True,
    ),
    "tts_drama3_frame_feedback": TestSuite(
        "Drama 3 Generated Acoustic Frame Feedback", "inference",
        ROOT / "tests" / "test_v8_drama3_feedback.py", pytest=True,
    ),
    "tts_drama3_native_harness": TestSuite(
        "Drama 3 Speech Harness Request and Recovery Contracts", "inference",
        ROOT / "tests" / "test_v8_drama3_native_harness.py", pytest=True,
    ),
    "tts_drama3_codec_waveform": TestSuite(
        "Drama 3 Generated Reference-Code PCM", "inference",
        ROOT / "tests" / "test_v8_drama3_codec_waveform.py", timeout_sec=240, pytest=True,
    ),
    "tts_phonon31m_mimi_upsample": TestSuite(
        "Phonon 31M Generated Streaming Mimi Upsample", "inference",
        ROOT / "tests" / "test_v8_phonon31m_mimi_upsample.py", pytest=True,
    ),
    "tts_phonon31m_mimi_transformer": TestSuite(
        "Phonon 31M Generated Mimi Upsample and Transformer", "inference",
        ROOT / "tests" / "test_v8_phonon31m_mimi_transformer.py", pytest=True,
    ),
    "tts_phonon31m_seanet_waveform": TestSuite(
        "Phonon 31M Generated Mimi Latent-to-PCM Decoder", "inference",
        ROOT / "tests" / "test_v8_phonon31m_seanet_waveform.py", pytest=True,
    ),
    "tts_ming3_generated_dit_fp32": TestSuite(
        "Ming3 Full Generated DiT FP32 Composition", "inference",
        ROOT / "tests" / "test_v8_ming3_dit.py",
        timeout_sec=120,
    ),
    "sinusoidal_rows_checked": TestSuite(
        "Checked Native Sinusoidal Features", "inference",
        ROOT / "tests" / "test_v8_sinusoidal_rows.py",
        timeout_sec=120,
    ),
    "tts_ming3_generated_dit_block_fp32": TestSuite(
        "Ming3 Nonzero Generated DiT Block FP32 Composition", "inference",
        ROOT / "tests" / "test_v8_ming3_dit_block.py",
        timeout_sec=120,
    ),
    "rope_pairwise_rows_checked": TestSuite(
        "Explicit-Table Checked Pairwise Rotation", "inference",
        ROOT / "tests" / "test_v8_rope_pairwise_rows.py",
        timeout_sec=120,
    ),
    "tts_ming3_aggregator": TestSuite(
        "Ming3 Generated Latent Feedback", "inference",
        ROOT / "tests" / "test_v8_ming3_aggregator.py", timeout_sec=180,
        unittest_targets=("tests.test_v8_ming3_aggregator",),
    ),
    "tts_ming3_native_flow": TestSuite(
        "Ming3 Native Guided Flow", "inference",
        ROOT / "tests" / "test_v8_ming3_native_flow.py", timeout_sec=180,
        unittest_targets=("tests.test_v8_ming3_native_flow",),
    ),
    "checked_latent_execution_contract": TestSuite(
        "Checked Latent Execution Bindings", "inference",
        ROOT / "tests" / "test_v8_latent_execution_contract.py", timeout_sec=240,
        unittest_targets=("tests.test_v8_latent_execution_contract",),
    ),
    "checked_circuit_authoring": TestSuite(
        "Shared Checked Circuit Authoring", "inference",
        ROOT / "tests" / "test_v8_checked_circuit_authoring.py", timeout_sec=240,
        unittest_targets=("tests.test_v8_checked_circuit_authoring",),
    ),
    "tts_ming3_cached_backbone": TestSuite(
        "Ming3 Cached Backbone State", "inference",
        ROOT / "tests" / "test_v8_ming3_cached_backbone.py", timeout_sec=240,
        unittest_targets=("tests.test_v8_ming3_cached_backbone",),
    ),
    "tts_ming3_text_segments": TestSuite(
        "Ming3 Explicit Text Spans", "inference",
        ROOT / "tests" / "test_v8_ming3_text_segments.py", timeout_sec=240,
        unittest_targets=("tests.test_v8_ming3_text_segments",),
    ),
    "tts_ming3_native_latent_loop": TestSuite(
        "Ming3 Connected Native Latent Loop", "inference",
        ROOT / "tests" / "test_v8_ming3_native_latent_loop.py", timeout_sec=180,
        unittest_targets=("tests.test_v8_ming3_native_latent_loop",),
    ),
    "tts_ming3_backbone": TestSuite(
        "Ming3 Runtime Prefix Backbone", "inference",
        ROOT / "tests" / "test_v8_ming3_backbone.py", timeout_sec=180,
        unittest_targets=("tests.test_v8_ming3_backbone",),
    ),
    "tts_ming3_runtime_audio_decoder": TestSuite(
        "Ming3 Resident Audio Decoder", "inference",
        ROOT / "tests" / "test_v8_ming3_runtime_audio_decoder.py", timeout_sec=180,
        unittest_targets=("tests.test_v8_ming3_runtime_audio_decoder",),
    ),
    "tts_ming3_generated_audio_decoder": TestSuite(
        "Ming3 Connected FP32 Latents to Waveform", "inference",
        ROOT / "tests" / "test_v8_ming3_audio_decoder.py", timeout_sec=180,
    ),
    "audio_spectrum_cartesian_checked": TestSuite(
        "Checked Clamped Cartesian Spectrum", "inference",
        ROOT / "tests" / "test_v8_audio_spectrum_cartesian.py", timeout_sec=120,
    ),
    "audio_codec": TestSuite(
        "Generated waveform and spectral codec transforms", "kernels",
        ROOT / "tests" / "test_v8_audio_codec.py", pytest=True, timeout_sec=120,
    ),
    "audio_filterbank": TestSuite(
        "Audio Filterbank, Overlap and MP3 Speech", "kernels",
        ROOT / "tests" / "test_v8_audio_filterbank.py", pytest=True, timeout_sec=120,
    ),
    "audio_istft_complex_window_checked": TestSuite(
        "Audio Explicit-Window Cropped ISTFT and BF16 Fold Order", "inference",
        ROOT / "tests" / "test_v8_audio_istft_complex_window.py",
        timeout_sec=120,
    ),
    "audio_linear_upsample_checked": TestSuite(
        "Audio Linear Half-Pixel Upsampling and Generated Binding", "inference",
        ROOT / "tests" / "test_v8_audio_linear_upsample.py",
        timeout_sec=120,
    ),
    "tts_ming3_generated_flow_step": TestSuite(
        "Ming3 FP32 Supplied-Prediction Generated Flow Step", "inference",
        ROOT / "tests" / "test_v8_ming3_flow_step.py",
        unittest_targets=("tests.test_v8_ming3_flow_step",),
        timeout_sec=120,
    ),
    "tts_qwen3_customvoice_oracle_contract": TestSuite(
        "Qwen3-TTS 0.6B CustomVoice Pinned Oracle Contract", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_oracle_capture.py",
    ),
    "tts_qwen3_accessibility_reference_contract": TestSuite(
        "Qwen3-TTS Technical Text and Reference Stop Contract", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_accessibility_reference_contract.py",
    ),
    "tts_qwen3_customvoice_generated_projection": TestSuite(
        "Qwen3-TTS Generated Text Projection", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_projection.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_generated_first_block": TestSuite(
        "Qwen3-TTS Generated First Talker Block", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_first_block.py",
        timeout_sec=180,
    ),
    "daisyrose_bf16_acceptance": TestSuite(
        "DaisyRose BF16 Logit Acceptance Contract", "inference",
        ROOT / "server" / "tests" / "test_daisyrose_bf16_acceptance.py", pytest=True,
    ),
    "daisyrose_bf16_assets": TestSuite(
        "DaisyRose BF16 Pinned Serving and PyTorch Comparison", "inference",
        ROOT / "server" / "tests" / "test_daisyrose_bf16_assets.py", timeout_sec=3600, pytest=True,
    ),
    "dr_tulu2_bf16_assets": TestSuite(
        "DR-Tulu2 BF16 Pinned Text Generation Comparison", "inference",
        ROOT / "server" / "tests" / "test_dr_tulu2_bf16_assets.py", timeout_sec=300, pytest=True,
    ),
    "capra_navigation": TestSuite(
        "Capra Navigation Output Contract and Pinned BF16 Replay", "inference",
        ROOT / "tests" / "test_v8_capra_navigation.py", timeout_sec=480, pytest=True,
    ),
    "reki_adaptive_norm": TestSuite(
        "REKI BF16 Generated Adaptive RMSNorm", "inference",
        ROOT / "tests" / "test_v8_reki_adaptive_norm.py", pytest=True,
    ),
    "reki_action_stack": TestSuite(
        "REKI BF16 Generated Action Stack and Euler Schedule", "inference",
        ROOT / "tests" / "test_v8_reki_action_stack.py", timeout_sec=300, pytest=True,
    ),
    "positioned_feature_prefill": TestSuite(
        "Generated Positioned Decoder Feature Prefill", "inference",
        ROOT / "tests" / "test_v8_positioned_feature_prefill.py", pytest=True,
    ),
    "reki_conditioned_schedule": TestSuite(
        "REKI Generated State, Time and Cached Action Schedule", "inference",
        ROOT / "tests" / "test_v8_reki_conditioned_schedule.py", timeout_sec=300, pytest=True,
    ),
    "reki_register_attention": TestSuite(
        "REKI BF16 Generated Register Attention", "inference",
        ROOT / "tests" / "test_v8_reki_register_attention.py", pytest=True,
    ),
    "diffusion_vp_step": TestSuite(
        "Diffusion VP step and generated DDPM replay", "inference",
        ROOT / "tests" / "test_v8_diffusion_vp_step.py", pytest=True,
    ),
    "cohere_asr_v2_frontend": TestSuite(
        "Cohere ASR v2 frontend and rounding", "inference",
        ROOT / "tests" / "test_v8_cohere_asr_v2_frontend.py", pytest=True,
    ),
    "cosmos_camera_policy_replay": TestSuite(
        "Generated Cosmos Camera and Text Policy Replay", "inference",
        ROOT / "tests" / "test_v8_cosmos_camera_policy_step.py", timeout_sec=3600, pytest=True,
    ),
    "cosmos_camera_observation": TestSuite(
        "Generated Cosmos Camera Observation Rows", "inference",
        ROOT / "tests" / "test_v8_cosmos_camera_observation.py", pytest=True,
    ),
    "cosmos_und_prefix": TestSuite(
        "Generated Cosmos UND Prefix and Action Flow", "inference",
        ROOT / "tests" / "test_v8_cosmos_und_prefix.py", pytest=True,
    ),
    "cosmos_native_timestep": TestSuite(
        "Generated Cosmos Timestep Conditioning and Action Flow", "inference",
        ROOT / "tests" / "test_v8_cosmos_native_timestep.py", pytest=True,
    ),
    "cosmos_joint_velocity": TestSuite(
        "Generated Cosmos Joint Vision and Action Velocity", "inference",
        ROOT / "tests" / "test_v8_cosmos_joint_velocity.py", pytest=True,
    ),
    "zaya_cca_ingress": TestSuite(
        "Generated ZAYA BF16 CCA Temporal Mixing", "inference",
        ROOT / "tests" / "test_v8_zaya_cca_ingress.py", pytest=True,
    ),
    "zaya_cca_attention": TestSuite(
        "Generated ZAYA BF16 Causal Attention and Cached Append", "inference",
        ROOT / "tests" / "test_v8_zaya_attention.py", pytest=True,
    ),
    "zaya_router": TestSuite(
        "Generated ZAYA BF16 Router, State and Experts", "inference",
        ROOT / "tests" / "test_v8_zaya_router.py", pytest=True,
    ),
    "zaya_decoder_layer": TestSuite(
        "Generated ZAYA BF16 Decoder Layer and Continuation", "inference",
        ROOT / "tests" / "test_v8_zaya_decoder_layer.py", pytest=True,
    ),
    "bf16_packed_bias": TestSuite(
        "Checked Packed BF16 Projection Bias and Rounding", "kernels",
        ROOT / "tests" / "test_v8_bf16_packed_bias.py", pytest=True,
    ),
    "causal_fp32_attention": TestSuite(
        "Causal FP32 queries, rounded KV and factored rotary cache", "kernels",
        ROOT / "tests" / "test_v8_causal_fp32_attention.py", pytest=True,
    ),
    "checked_attention_ranges": TestSuite(
        "Checked Attention Ranges and BF16 Value Reduction", "kernels",
        ROOT / "tests" / "test_v8_attention_ranges_checked.py", pytest=True,
    ),
    "bf16_packed_expert_partitions": TestSuite(
        "Checked Packed BF16 Expert Reduction Partitions", "kernels",
        ROOT / "tests" / "test_v8_bf16_packed_expert_partitions.py", pytest=True,
    ),
    "bf16_packed_grouped_conv": TestSuite(
        "Checked Packed BF16 Grouped Conv1D Arithmetic", "kernels",
        ROOT / "tests" / "test_v8_bf16_packed_grouped_conv.py", pytest=True,
    ),
    "zaya_reference_arithmetic": TestSuite(
        "Checked ZAYA Attention Reduction and Piecewise GELU", "kernels",
        ROOT / "tests" / "test_v8_zaya_reference_arithmetic.py", pytest=True,
    ),
    "zaya_trace_contract": TestSuite(
        "ZAYA Paired Trace and BF16 RoPE Input Contracts", "inference",
        ROOT / "tests" / "test_v8_zaya_trace_comparison.py", pytest=True,
    ),
    "zaya_packed_drafts": TestSuite(
        "Generated ZAYA Draft Projection Precision", "inference",
        ROOT / "tests" / "test_v8_zaya_packed_drafts.py", pytest=True,
    ),
    "v8_resident_session": TestSuite(
        "Checked resident session REPL, stops and HTTP lifecycle", "inference",
        ROOT / "tests" / "test_v8_resident_session.py", pytest=True,
    ),
    "zaya_single_forward": TestSuite(
        "Generated ZAYA BF16 Single-Forward Verification and Markov Drafts", "inference",
        ROOT / "tests" / "test_v8_zaya_single_forward.py", pytest=True,
        timeout_sec=300,  # Compile a cached and an ordinary graph at each rejection boundary.
    ),
    "zaya_decoder": TestSuite(
        "Generated ZAYA BF16 Token Readout and Continuation", "inference",
        ROOT / "tests" / "test_v8_zaya_decoder.py", pytest=True,
    ),
    "smolvla_action_ingress": TestSuite(
        "Generated SmolVLA Action and Timestep Ingress", "inference",
        ROOT / "tests" / "test_v8_smolvla_action_ingress.py", pytest=True,
    ),
    "lingbot_action_layer": TestSuite(
        "Generated LingBot VLA FP32 Cached Action Layer", "inference",
        ROOT / "tests" / "test_v8_lingbot_action_layer.py", pytest=True,
    ),
    "lingbot_robotwin_io": TestSuite(
        "LingBot RoboTwin State and Publisher Action Units", "inference",
        ROOT / "tests" / "test_v8_lingbot_robotwin_io.py", pytest=True,
    ),
    "lingbot_routed_mlp": TestSuite(
        "Generated LingBot VLA FP32 Routed and Shared Expert", "inference",
        ROOT / "tests" / "test_v8_lingbot_routed_mlp.py", pytest=True,
    ),
    "smolvla_action_expert": TestSuite(
        "Generated SmolVLA Multi-Step Action Expert", "inference",
        ROOT / "tests" / "test_v8_smolvla_action_expert.py", pytest=True,
    ),
    "microduck_velstand": TestSuite(
        "Generated Microduck Velstand Policy", "inference",
        ROOT / "tests" / "test_v8_microduck_velstand.py", pytest=True,
    ),
    "cosmos_guided_loop": TestSuite(
        "Generated Cosmos Guided Vision and Action Loop", "inference",
        ROOT / "tests" / "test_v8_cosmos_guided_loop.py", pytest=True,
    ),
    "cosmos_joint_loop": TestSuite(
        "Generated Cosmos Joint UniPC and Timestep", "inference",
        ROOT / "tests" / "test_v8_cosmos_joint_loop.py", pytest=True,
    ),
    "cosmos_action_width": TestSuite(
        "Generated Cosmos Action Width and Tail Mask", "inference",
        ROOT / "tests" / "test_v8_cosmos_action_width.py", pytest=True,
    ),
    "cosmos_action_loop": TestSuite(
        "Generated Cosmos Action Denoising Loop from Prepared Prefix State", "inference",
        ROOT / "tests" / "test_v8_cosmos_action_loop.py", pytest=True,
    ),
    "cosmos_action_velocity": TestSuite(
        "Generated Cosmos Action Velocity from Prepared Prefix State", "inference",
        ROOT / "tests" / "test_v8_cosmos_action_velocity.py", pytest=True,
    ),
    "flux_joint_block": TestSuite(
        "FLUX BF16 Generated Five-Stream Joint Block", "inference",
        ROOT / "tests" / "test_v8_flux_joint_block.py", pytest=True,
    ),
    "cosmos_action_projection": TestSuite(
        "Cosmos BF16 Indexed Action Ingress and Readout", "inference",
        ROOT / "tests" / "test_v8_cosmos_action_projection.py", pytest=True,
    ),
    "cosmos_generator_block": TestSuite(
        "Cosmos BF16 Generated GEN Block and Cached Prefix", "inference",
        ROOT / "tests" / "test_v8_cosmos_generator_block.py", pytest=True,
    ),
    "sigma_native_step": TestSuite(
        "Sigma time frequencies and generated DDPM trajectory",
        "inference", ROOT / "tests" / "test_v8_sigma_native_step.py",
        pytest=True, timeout_sec=600,
    ),
    "sigma_bf16_attention_ingress": TestSuite(
        "Sigma BF16 Generated Attention Ingress", "inference",
        ROOT / "tests" / "test_v8_sigma_bf16_ingress.py", pytest=True,
    ),
    "indexed_scale_checked": TestSuite(
        "Checked Indexed Scale and Generated Router Composition", "kernels",
        ROOT / "tests" / "test_v8_indexed_scale_checked.py", pytest=True,
    ),
    "tts_indexed_sum_rows_checked": TestSuite(
        "Checked Indexed Row Sum", "kernels",
        ROOT / "tests" / "test_v8_indexed_sum_rows_checked.py",
    ),
    "tts_qwen3_customvoice_prompt_first_block": TestSuite(
        "Qwen3-TTS Generated Prompt and First Talker Block", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_prompt_first_block.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_talker_prefill": TestSuite(
        "Qwen3-TTS Generated Complete Talker Prefill", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_talker_prefill.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_talker_continuation": TestSuite(
        "Qwen3-TTS Checked Talker Continuation", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_talker_continuation.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_code_predictor": TestSuite(
        "Qwen3-TTS Checked Code Predictor Teacher-Forced Frame", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_code_predictor_prefill.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_predictor_feedback": TestSuite(
        "Qwen3-TTS Generated Predictor Feedback Frame", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_predictor_feedback.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_talker_predictor_frame": TestSuite(
        "Qwen3-TTS Connected Talker/Predictor Frame", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_talker_predictor_frame.py",
        timeout_sec=240,
    ),
    "tts_qwen3_customvoice_first_frame_waveform": TestSuite(
        "Qwen3-TTS Generated First Frame to PCM", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_first_frame_waveform.py",
        timeout_sec=360,
    ),
    "tts_qwen3_customvoice_generated_talker_continuation": TestSuite(
        "Qwen3-TTS Generated Code Feedback and Talker Continuation", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_generated_talker_continuation.py",
        timeout_sec=360,
    ),
    "tts_qwen3_customvoice_second_generated_frame": TestSuite(
        "Qwen3-TTS Connected Second Speech-Code Frame", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_second_generated_frame.py",
        timeout_sec=360,
    ),
    "tts_checked_multi_entry": TestSuite(
        "Checked Shared-Arena Multi-Entry Composition", "inference",
        ROOT / "tests" / "test_v8_checked_multi_entry.py",
        unittest_targets=("tests.test_v8_checked_multi_entry",
                          "tests.test_v8_checked_bundle_policy"),
    ),
    "tts_qwen3_customvoice_two_phase_speech": TestSuite(
        "Qwen3-TTS Checked Prefill and Rolling Frame Entries", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_two_phase_speech.py",
        timeout_sec=360,
    ),
    "tts_checked_frame_loop": TestSuite(
        "Checked Bounded Speech Frame Loop", "inference",
        ROOT / "tests" / "test_v8_checked_frame_loop.py",
        timeout_sec=120,
    ),
    "tts_checked_frame_codec_prefix": TestSuite(
        "Checked Speech Codec Valid Prefix", "inference",
        ROOT / "tests" / "test_v8_checked_frame_codec_prefix.py",
        timeout_sec=120,
    ),
    "tts_checked_frame_codec_control": TestSuite(
        "Checked Speech Frame Cancellation", "inference",
        ROOT / "tests" / "test_v8_checked_frame_codec_control.py",
        timeout_sec=120,
    ),
    "tts_qwen3_pinned_natural_eos": TestSuite(
        "Qwen3-TTS Pinned Natural EOS Codes", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_full_code_loop.py",
        timeout_sec=420,
    ),
    "tts_qwen3_loop_codec": TestSuite(
        "Qwen3-TTS Generated Code Loop to Codec", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_loop_codec.py",
        timeout_sec=180,
    ),
    "tts_qwen3_full_generated_waveform": TestSuite(
        "Qwen3-TTS Pinned Generated Codes to Waveform", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_full_generated_waveform.py",
        timeout_sec=1200,
    ),
    "tts_qwen3_pinned_session": TestSuite(
        "Qwen3-TTS Pinned Speech Session Contracts", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_pinned_session.py",
        unittest_targets=(
            "tests.test_v8_qwen3_tts_pinned_session.Qwen3TTSPinnedSessionTest.test_base_speaker_replaces_only_the_codec_speaker_row",
            "tests.test_v8_qwen3_tts_pinned_session.Qwen3TTSPinnedSessionTest.test_pcm_wav_header_and_rejection",
            "tests.test_v8_qwen3_tts_pinned_session.Qwen3TTSPinnedSessionTest.test_unsupported_text_rejected_before_model_access",
            "tests.test_v8_qwen3_tts_pinned_session.Qwen3TTSPinnedSessionTest.test_request_text_selects_distinct_prompt_ids",
            "tests.test_v8_qwen3_tts_pinned_session.Qwen3TTSPinnedSessionTest.test_second_reference_fixture_integrity",
        ),
    ),
    "tts_qwen3_pinned_session_asset": TestSuite(
        "Qwen3-TTS Repeated Native Speech Session", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_pinned_session.py",
        timeout_sec=1800,
        unittest_targets=(
            "tests.test_v8_qwen3_tts_pinned_session.Qwen3TTSPinnedSessionTest.test_native_prompt_matches_publisher_role_and_text_ids",
            "tests.test_v8_qwen3_tts_pinned_session.Qwen3TTSPinnedSessionTest.test_repeated_pinned_native_synthesis",
        ),
    ),
    "tts_qwen3_runtime_prompt_rows": TestSuite(
        "Qwen3-TTS Runtime Prompt-Row Contracts", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_runtime_prompt_first_block.py",
        unittest_targets=(
            "tests.test_v8_qwen3_tts_runtime_prompt_first_block.Qwen3TTSRuntimePromptFirstBlockTest.test_committed_circuit_matches_authoring",
            "tests.test_v8_qwen3_tts_runtime_prompt_first_block.Qwen3TTSRuntimePromptFirstBlockTest.test_short_reference_integrity",
            "tests.test_v8_qwen3_tts_runtime_prompt_first_block.Qwen3TTSRuntimePromptFirstBlockTest.test_declared_row_bindings_and_boundaries",
        ),
    ),
    "tts_qwen3_runtime_prompt_rows_asset": TestSuite(
        "Qwen3-TTS Generated Short/Long Prompt Rows", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_runtime_prompt_first_block.py",
        timeout_sec=360,
        unittest_targets=(
            "tests.test_v8_qwen3_tts_runtime_prompt_first_block.Qwen3TTSRuntimePromptFirstBlockTest.test_two_lengths_and_recovery_on_one_generated_entry",
        ),
    ),
    "tts_qwen3_runtime_prompt_cache": TestSuite(
        "Qwen3-TTS Runtime Prompt Cache Contracts", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_runtime_prompt_cache.py",
        unittest_targets=(
            "tests.test_v8_qwen3_tts_runtime_prompt_cache.Qwen3TTSRuntimePromptCacheTest.test_circuit_regeneration_and_scalar_binding",
            "tests.test_v8_qwen3_tts_runtime_prompt_cache.Qwen3TTSRuntimePromptCacheTest.test_short_reference_integrity",
        ),
    ),
    "tts_qwen3_runtime_prompt_cache_asset": TestSuite(
        "Qwen3-TTS Generated Short/Long Prompt Cache", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_runtime_prompt_cache.py",
        timeout_sec=360,
        unittest_targets=(
            "tests.test_v8_qwen3_tts_runtime_prompt_cache.Qwen3TTSRuntimePromptCacheTest.test_two_lengths_seed_cache_and_recover",
        ),
    ),
    "tts_qwen3_runtime_second_frame": TestSuite(
        "Qwen3-TTS Runtime Continuation Contracts", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_runtime_second_frame.py",
        timeout_sec=180,
        unittest_targets=(
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_short_reference_identity",
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_three_token_speech_reference_identity",
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_eight_token_speech_reference_identity",
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_runtime_prompt_rejects_bad_lengths_before_model_execution",
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_canonical_runtime_edges",
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_runtime_loop_artifact_matches_authoring",
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_generated_segments_change_position_and_reject_stale_context",
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_sixteen_token_capacity_stitches_through_generated_frame",
        ),
    ),
    "tts_qwen3_runtime_second_frame_asset": TestSuite(
        "Qwen3-TTS Generated Short/Long Continuation", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_runtime_second_frame.py",
        timeout_sec=1800,
        unittest_targets=(
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_full_weight_short_long_short_continuation",
            "tests.test_v8_qwen3_tts_runtime_second_frame.Qwen3TTSRuntimeSecondFrameTest.test_three_lengths_generated_wavs_match_direct_references",
        ),
    ),
    "tts_copy_i32_span_checked": TestSuite(
        "Checked Integer Span State Copy", "kernels",
        ROOT / "tests" / "test_v8_copy_i32_span_checked.py",
    ),
    "python_server_freeze": TestSuite(
        "Python Serving Freeze and Native Migration Policy", "inference",
        ROOT / "server" / "tests" / "test_python_server_freeze.py",
        unittest_targets=("server.tests.test_python_server_freeze",),
    ),
    "nemotron_local_acceptance_contract": TestSuite(
        "Nemotron Acceptance Report and Preflight (No Model Assets)", "inference",
        ROOT / "server" / "tests" / "test_local_nemotron_nightly.py", pytest=True,
    ),
    "training_job_lifecycle": TestSuite(
        "Training Jobs: Integer/Opaque Revisions, Idempotency and Recovery", "training",
        ROOT / "server" / "tests" / "test_training_jobs.py",
        unittest_targets=("server.tests.test_training_jobs", "server.tests.test_training_bridge", "tests.test_v8_lora_jobs"),
    ),
    "training_backend_contract": TestSuite(
        "Training Capability Discovery and Side-Effect-Free Plan Validation", "training",
        ROOT / "server" / "tests" / "test_training_contract.py",
        unittest_targets=("server.tests.test_training_contract",),
    ),
    "decision_evaluate_contract": TestSuite(
        "Decision Evaluation Contract and Independent Simulated Consumer", "inference",
        ROOT / "server" / "tests" / "test_decision_evaluate.py",
        unittest_targets=("server.tests.test_decision_evaluate",),
    ),
    "decision_feature_capture": TestSuite(
        "Clef Reference Feature Capture and Same-Input Head Replay", "inference",
        ROOT / "tests" / "test_v8_clef_feature_capture.py",
        unittest_targets=("tests.test_v8_clef_feature_capture",),
    ),
    "generated_embedded_entry": TestSuite(
        "Generated Embedded Entry and Declared Visual Layer Output", "inference",
        ROOT / "tests" / "test_v8_codegen_bridge.py",
        unittest_targets=("tests.test_v8_codegen_bridge.EmbeddedEntryContractTests",
                          "tests.test_v8_codegen_bridge.V8CodegenBridgeTests.test_generated_visual_position_policy_is_exported_from_the_contract",
                          "tests.test_v8_codegen_bridge.V8CodegenBridgeTests.test_qwen3vl_decoder_codegen_without_prefill_layout_keeps_prefill_bridge_api"),
    ),
    "generated_composition_training": TestSuite(
        "Generated Composition Claims and Shared Circuit Training Lowering", "training",
        ROOT / "tests" / "test_v8_circuit_training_lowering.py",
        unittest_targets=("tests.test_v8_generated_composition_contract", "tests.test_v8_map_training_binding", "tests.test_v8_circuit_training_lowering", "tests.test_v8_training_float_inputs", "tests.test_v8_portable_training_runtime", "tests.test_v8_frozen_component_training"),
    ),
    "decision_native_frontend": TestSuite(
        "Clef Text Spans and Native Backbone Feature Boundary", "inference",
        ROOT / "tests" / "test_v8_clef_native_frontend.py",
        unittest_targets=("tests.test_v8_clef_native_frontend",
                          "tests.test_v8_native_entry_binding",
                          "tests.test_v8_decoder_feature_sequence",
                          "tests.test_v8_native_feature_head_composition"),
    ),
    "decision_native_head": TestSuite(
        "Registered Generated Decision Head and Independent Consumer", "inference",
        ROOT / "server" / "tests" / "test_decision_native.py",
        unittest_targets=("server.tests.test_decision_native",),
    ),
    "decision_scoring_backward": TestSuite(
        "Indexed Decision Scoring VJPs and Generated Gradient Joins", "training",
        ROOT / "tests" / "test_v8_decision_scoring_backward.py",
        unittest_targets=("tests.test_v8_decision_scoring_backward",),
    ),
    "training_attention_composition": TestSuite(
        "FP32 Noncausal Attention Gradients, Native AdamW and Failure Recovery", "training",
        ROOT / "tests" / "test_v8_attention_training.py",
        unittest_targets=("tests.test_v8_attention_training", "tests.test_v8_attention_cross_backward"),
    ),
    "training_complete_clef_head": TestSuite(
        "FP32 Complete Clef Head Training and Generated Export (Pinned Oracle When Available)",
        "training", ROOT / "tests" / "test_v8_clef_full_training.py",
        unittest_targets=("tests.test_v8_clef_full_training.FullHeadTraining.test_pinned_complete_head_training", "tests.test_v8_clef_full_training.FullHeadTrainingContracts", "tests.test_v8_indexed_rows_training"),
    ),
    "training_clef_registered_recipe": TestSuite(
        "Registered FP32 Clef Dataset, Training, Resume and Native Export",
        "training", ROOT / "tests" / "test_v8_clef_training_recipe.py",
        timeout_sec=600,
        unittest_targets=("tests.test_v8_clef_training_recipe", "tests.test_v8_clef_evaluation", "tests.test_v8_clef_dataset_scale"),
    ),
    "training_released_clef_head": TestSuite(
        "FP32 Released Clef Head Gradients, Updates and Export (Asset-backed)",
        "training", ROOT / "tests" / "test_v8_clef_full_training.py",
        timeout_sec=600,
        unittest_targets=("tests.test_v8_clef_full_training.FullHeadTraining.test_released_head_training",),
    ),
    "training_released_clef2_head": TestSuite(
        "Clef 2 FP32 Head, Hidden Gradients, CPU Measurements and Export (Asset-backed)",
        "training", ROOT / "tests" / "test_v8_clef_full_training.py",
        timeout_sec=600,
        unittest_targets=("tests.test_v8_clef_full_training.FullHeadTraining.test_released_clef2_head_training",),
    ),
    "training_scoring_composition": TestSuite(
        "FP32 Learned Gates, Cosine Branches and Residual Scoring Training",
        "training", ROOT / "tests" / "test_v8_scoring_training.py",
        unittest_targets=("tests.test_v8_scoring_training",),
    ),
    "training_prefix_loss_composition": TestSuite(
        "Karpo Generated Prefix Loss, Gradients and AdamW",
        "training", ROOT / "tests" / "test_v8_prefix_loss_training.py", pytest=True,
    ),
    "training_grouped_loss_composition": TestSuite(
        "FP32 Grouped Decision Loss, Indexed Scorer and Native AdamW",
        "training", ROOT / "tests" / "test_v8_grouped_loss_training.py",
        unittest_targets=("tests.test_v8_grouped_loss_training",),
    ),
    "training_pooling_composition": TestSuite(
        "FP32 Span and Grouped Pooling Training with Per-Batch Integer Inputs",
        "training", ROOT / "tests" / "test_v8_pooling_training.py",
        unittest_targets=("tests.test_v8_pooling_training",),
    ),
    "training_gelu_composition": TestSuite(
        "FP32 Exact-Erf GELU Automatic Backward and Native AdamW",
        "training", ROOT / "tests" / "test_v8_gelu_training.py",
        unittest_targets=("tests.test_v8_gelu_training",),
    ),
    "training_layernorm_composition": TestSuite(
        "FP32 LayerNorm Cached-Statistics Training and Native AdamW", "training",
        ROOT / "tests" / "test_v8_layernorm_training.py",
        unittest_targets=("tests.test_v8_layernorm_training",),
    ),
    "training_selective_parameters": TestSuite(
        "Selective FP32 Training, Frozen Gradient Flow and Native AdamW", "training",
        ROOT / "tests" / "test_v8_selective_training.py",
        unittest_targets=("tests.test_v8_selective_training", "tests.test_v8_training_storage_contract"),
    ),
    "strands_factored_lora_projection": TestSuite(
        "Strands Released Rank-48 LoRA Projection", "inference",
        ROOT / "tests" / "test_v8_strands_lora_projection.py", pytest=True,
    ),
    "training_lora_fp32": TestSuite(
        "FP32 LoRA Authoring, Frozen Base and Native AdamW Oracle", "training",
        ROOT / "tests" / "test_v8_lora_training.py",
        unittest_targets=("tests.test_v8_lora_training", "tests.test_v8_decoder_lora_training", "tests.test_v8_lora_session",
                          "tests.test_v8_wide_frozen_adjoint",
                          "tests.test_v8_portable_training_runtime.PortableTrainingRuntime.test_relocated_lora_trains_without_checkout_or_python"),
    ),
    "bf16_interleaved64_projection": TestSuite(
        "Checked Small-Row BF16 Projection with Interleaved Weights", "kernels",
        ROOT / "tests" / "test_v8_bf16_interleaved64_projection.py", pytest=True,
    ),
    "flow_unipc_native": TestSuite(
        "Generated Flow UniPC Predictor-Corrector", "inference",
        ROOT / "tests" / "test_v8_flow_unipc.py", pytest=True,
    ),
    "mochi_video": TestSuite(
        "Mochi video and text kernel oracles", "parity",
        ROOT / "tests" / "test_v8_mochi.py", pytest=True,
    ),
    "wan_video_ingress": TestSuite(
        "Generated Wan Video Encoder and Gaussian Moments", "inference",
        ROOT / "tests" / "test_v8_wan_video_ingress.py", pytest=True,
    ),
    "training_projection_bf16": TestSuite(
        "BF16 Projection, FP32 Master Gradients and Native AdamW", "training",
        ROOT / "tests" / "test_v8_bf16_projection_training.py",
        unittest_targets=("tests.test_projection_bf16_train_kernel", "tests.test_v8_bf16_projection_training", "tests.test_v8_clef_mixed_training", "tests.test_v8_lora_bf16_base"),
    ),
    "decision_head_backward_bf16": TestSuite(
        "BF16 Decision-Head VJPs and Generated Backward Chain", "kernels",
        ROOT / "tests" / "test_v8_head_backward_bf16.py",
    ),
    "decision_head_backward": TestSuite(
        "Checked Decision-Head VJPs and Generated Backward Chain", "kernels",
        ROOT / "tests" / "test_v8_head_backward.py",
    ),
    "decision_token_span_mean_checked": TestSuite(
        "Checked Token Span Mean and Generated Decision-Head Input", "kernels",
        ROOT / "tests" / "test_v8_token_span_mean_checked.py",
    ),
    "decision_clef_flash_head_ingress": TestSuite(
        "Clef-Flash Generated Decision-Head Ingress", "inference",
        ROOT / "tests" / "test_v8_clef_flash_head_ingress.py",
    ),
    "decision_clef_flash_evidence0": TestSuite(
        "Clef-Flash Generated First Evidence Routing Layer", "inference",
        ROOT / "tests" / "test_v8_clef_flash_evidence0.py",
    ),
    "decision_tensor_ops": TestSuite(
        "Checked Decision Tensor Operations", "kernels",
        ROOT / "tests" / "test_v8_decision_tensor_ops.py",
    ),
    "decision_nemotron": TestSuite(
        "Nemotron Decision packed reads and optional static BF16 invoice", "inference",
        ROOT / "tests" / "test_v8_nemotron_decision.py", pytest=True, timeout_sec=1800,
    ),
    "decision_sage_readout": TestSuite(
        "Sage-Decision 1.5 candidate readout and optional publisher verification", "inference",
        ROOT / "tests" / "test_v8_sage_decision.py", pytest=True, timeout_sec=600,
    ),
    "decision_karpo_readout": TestSuite(
        "Karpo Generated Marker Readout and Unequal Option Counts", "inference",
        ROOT / "tests" / "test_v8_karpo_readout.py", pytest=True,
    ),
    "decision_karpo_native_text": TestSuite(
        "Karpo Native Text Decisions and Request Recovery", "inference",
        ROOT / "tests" / "test_v8_karpo_text_harness.py", pytest=True,
    ),
    "decision_clef_flash_complete_head": TestSuite(
        "Clef-Flash Complete Generated Decision Head", "inference",
        ROOT / "tests" / "test_v8_clef_flash_complete_head.py",
    ),
    "decision_strands_pointer": TestSuite(
        "Strands Generated Pointer Scores and Option Ownership", "inference",
        ROOT / "tests" / "test_v8_strands_pointer_head.py", pytest=True,
    ),
    "decision_grouped_weighted_rows": TestSuite(
        "Checked Grouped Softmax Weighted Rows", "kernels",
        ROOT / "tests" / "test_v8_grouped_weighted_rows.py",
    ),
    "decision_clef_flash_option_summary": TestSuite(
        "Clef-Flash Generated Option Summary", "inference",
        ROOT / "tests" / "test_v8_clef_flash_option_summary.py",
    ),
    "decision_clef_flash_evidence_complete": TestSuite(
        "Clef-Flash Generated Complete Evidence Routing", "inference",
        ROOT / "tests" / "test_v8_clef_flash_evidence_complete.py",
    ),
    "decision_attention_cross_checked": TestSuite(
        "Checked Noncausal Cross Attention", "kernels",
        ROOT / "tests" / "test_v8_attention_cross_token_major_checked.py",
    ),
    "tts_equal_i32_scalar_checked": TestSuite(
        "Checked Integer Expected-State Comparison", "kernels",
        ROOT / "tests" / "test_v8_equal_i32_scalar_checked.py",
    ),
    "tts_select_next_id_checked": TestSuite(
        "Checked Speech-Code Stop and Budget Selection", "kernels",
        ROOT / "tests" / "test_v8_select_next_id_checked.py",
    ),
    "tts_repetition_penalty_checked": TestSuite(
        "Checked Speech-Code Repetition Penalty", "kernels",
        ROOT / "tests" / "test_v8_repetition_penalty_checked.py",
    ),
    "tts_concat_i32_checked": TestSuite(
        "Checked Integer Span Concatenation", "kernels",
        ROOT / "tests" / "test_v8_concat_i32_checked.py",
    ),
    "tts_qwen3_customvoice_two_frame_waveform": TestSuite(
        "Qwen3-TTS Generated Two Frames to PCM", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_two_frame_waveform.py",
        timeout_sec=360,
    ),
    "tts_attention_decode_append_checked": TestSuite(
        "Generated GQA Projections, Partial RoPE and KV Continuation", "kernels",
        ROOT / "tests" / "test_v8_attention_decode_append_checked.py", pytest=True, timeout_sec=300,
    ),
    "tts_qwen3_customvoice_codec_semantic": TestSuite(
        "Qwen3-TTS Generated Split-RVQ Codec Prefix", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_semantic.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_codec_preconv": TestSuite(
        "Qwen3-TTS Generated Codec Causal Pre-Convolution", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_preconv.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_codec_qkv": TestSuite(
        "Qwen3-TTS Generated Codec Pre-Transformer Q/K/V", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_qkv.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_codec_attention": TestSuite(
        "Qwen3-TTS Generated Codec First Sliding Attention", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_attention.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_codec_first_block": TestSuite(
        "Qwen3-TTS Generated Codec First Complete Block", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_first_block.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_codec_pretransformer": TestSuite(
        "Qwen3-TTS Generated Codec Complete Pre-Transformer", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_pretransformer.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_codec_first_upsample": TestSuite(
        "Qwen3-TTS Generated Codec First Causal Upsample", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_first_upsample.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_codec_depthwise": TestSuite(
        "Qwen3-TTS Generated Codec First ConvNeXt Depthwise", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_depthwise.py",
        timeout_sec=180,
    ),
    "tts_qwen3_customvoice_codec_convnext_complete": TestSuite(
        "Qwen3-TTS Generated Codec First Complete ConvNeXt", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_convnext_complete.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_codec_second_upsample": TestSuite(
        "Qwen3-TTS Generated Codec Second Causal Upsample", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_second_upsample.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_codec_second_convnext": TestSuite(
        "Qwen3-TTS Generated Codec Second Complete ConvNeXt", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_second_convnext.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_codec_decoder_ingress": TestSuite(
        "Qwen3-TTS Generated Codec Decoder Ingress", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_decoder_ingress.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_codec_snake_beta": TestSuite(
        "Qwen3-TTS Generated Codec First SnakeBeta", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_snake_beta.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_codec_decoder_upsample": TestSuite(
        "Qwen3-TTS Generated Codec First Causal Decoder Upsample", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_decoder_upsample.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_codec_first_residual_pool": TestSuite(
        "Qwen3-TTS Generated Codec First Decoder Residual Pool", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_first_residual_pool.py",
        timeout_sec=300,
    ),
    "tts_qwen3_customvoice_codec_second_decoder_block": TestSuite(
        "Qwen3-TTS Generated Codec Second Decoder Block", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_second_decoder_block.py",
        timeout_sec=900,
    ),
    "tts_qwen3_customvoice_codec_third_decoder_block": TestSuite(
        "Qwen3-TTS Generated Codec Third Decoder Block", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_third_decoder_block.py",
        timeout_sec=900,
    ),
    "tts_qwen3_customvoice_codec_waveform": TestSuite(
        "Qwen3-TTS Generated Reference-Code Codec Waveform", "inference",
        ROOT / "tests" / "test_v8_qwen3_tts_codec_waveform.py",
        timeout_sec=900,
    ),
    "tts_audio_sliding_attention_oracle": TestSuite(
        "Checked Sliding Attention Independent Oracle", "kernels",
        ROOT / "tests" / "test_v8_attention_sliding_bounded_oracle.py",
    ),
    "tts_channel_scale_rows_oracle": TestSuite(
        "Checked Channel Scale Independent Oracle", "kernels",
        ROOT / "tests" / "test_v8_channel_scale_rows_checked.py",
    ),
    "tts_audio_zero_pad_oracle": TestSuite(
        "Checked Left Zero Padding Independent Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_zero_pad_oracle.py",
    ),
    "tts_audio_zero_pad_generated": TestSuite(
        "Model-Neutral Generated Left Zero Padding", "inference",
        ROOT / "tests" / "test_v8_audio_zero_pad_generated.py",
    ),
    "tts_transformer_rows_checked": TestSuite(
        "TTS Checked Transformer Rows and RoPE Boundaries", "kernels",
        ROOT / "tests" / "test_v8_transformer_rows_checked.py",
        timeout_sec=180,
    ),
    "tts_runtime_extent": TestSuite(
        "TTS Runtime Extent Kernels and Compiler Contract", "kernels",
        ROOT / "tests" / "test_v8_runtime_extent_kernel.py",
    ),
    "tts_runtime_extent_contract": TestSuite(
        "TTS Runtime Extent IR Contract", "kernels",
        ROOT / "tests" / "test_v8_runtime_extent_contract.py",
    ),
    "v8_streamed_decoder": TestSuite(
        "Streamed decoder provider parity and generated request composition", "kernels",
        ROOT / "tests" / "test_v8_streamed_decoder.py", pytest=True, timeout_sec=600,
    ),
    "low_bit_projection": TestSuite(
        "GGUF low-bit generated projection parity and source spans", "kernels",
        ROOT / "tests" / "test_v8_low_bit_projection.py", pytest=True, timeout_sec=300,
    ),
    "intellect4_expert": TestSuite(
        "INTELLECT-4 mixed-format selected expert parity", "inference",
        ROOT / "tests" / "test_v8_intellect4_expert.py", pytest=True, timeout_sec=1200,
    ),
    "intellect4_router": TestSuite(
        "INTELLECT-4 table and top-k routing parity", "inference",
        ROOT / "tests" / "test_v8_intellect4_router.py", pytest=True, timeout_sec=180,
    ),
    "intellect4_streams": TestSuite(
        "INTELLECT-4 Sinkhorn and residual transport parity", "inference",
        ROOT / "tests" / "test_v8_intellect4_streams.py", pytest=True, timeout_sec=180,
    ),
    "intellect4_native": TestSuite(
        "INTELLECT-4 native packed decoder and stream parity", "inference",
        ROOT / "tests" / "test_v8_intellect4_native.py", pytest=True, timeout_sec=300,
    ),
    "intellect4_precision": TestSuite(
        "INTELLECT-4 mixed packed banks, cache precision and tokenizer", "inference",
        ROOT / "tests" / "test_v8_intellect4_precision.py", pytest=True, timeout_sec=600,
    ),
    "intellect4_decode": TestSuite(
        "INTELLECT-4 synthetic 43-layer token and compressed cache parity", "inference",
        ROOT / "tests" / "test_v8_intellect4_decode.py", pytest=True, timeout_sec=300,
    ),
    "intellect4_planner": TestSuite(
        "INTELLECT-4 packed byte and bandwidth accounting", "inference",
        ROOT / "tests" / "test_v8_intellect4_planner.py", pytest=True, timeout_sec=120,
    ),
    "intellect3_router": TestSuite(
        "INTELLECT-3 Generated Router", "inference",
        ROOT / "tests" / "test_v8_intellect3_router.py", pytest=True, timeout_sec=180,
    ),
    "mixed_packed_expert": TestSuite(
        "Generated Q3_K and Q5_1 Expert Projections", "inference",
        ROOT / "tests" / "test_v8_q3_k_projection.py", pytest=True, timeout_sec=180,
    ),
    "intellect3_routed_mlp": TestSuite(
        "INTELLECT-3 Generated Routed and Shared MLP", "inference",
        ROOT / "tests" / "test_v8_intellect3_routed_mlp.py", pytest=True, timeout_sec=180,
    ),
    "iq4_nl_routed_relu2": TestSuite(
        "Generated IQ4_NL Routed ReLU-squared Experts", "inference",
        ROOT / "tests" / "test_v8_routed_relu2_iq4_nl.py", pytest=True, timeout_sec=90,
    ),
    "nemotron_lightning_decode": TestSuite(
        "Nemotron Lightning generated target and incremental draft", "parity",
        ROOT / "tests" / "test_v8_lightning_decode.py", pytest=True, timeout_sec=420,
    ),
    "nemotron_lightning_mtp": TestSuite(
        "Nemotron Lightning generated attention and MoE draft", "parity",
        ROOT / "tests" / "test_v8_lightning_mtp.py", pytest=True, timeout_sec=150,
    ),
    "nemotron_iq4_moe_block": TestSuite(
        "Nemotron IQ4_NL Generated MoE Block", "inference",
        ROOT / "tests" / "test_v8_nemotron_iq4_moe_block.py", pytest=True, timeout_sec=120,
    ),
    "intellect3_decoder_block": TestSuite(
        "INTELLECT-3 Generated Decoder Block and KV Continuation", "inference",
        ROOT / "tests" / "test_v8_intellect3_decoder_block.py", pytest=True, timeout_sec=180,
    ),
    "intellect3_decoder_pair": TestSuite(
        "INTELLECT-3 Generated Dense and Routed Blocks", "inference",
        ROOT / "tests" / "test_v8_intellect3_decoder_pair.py", pytest=True, timeout_sec=180,
    ),
    "intellect3_token_logits": TestSuite(
        "INTELLECT-3 Generated 46-Layer Token-to-Logits", "inference",
        ROOT / "tests" / "test_v8_intellect3_gguf.py", pytest=True, timeout_sec=240,
    ),
    "nemotron35_transcribe_preencode": TestSuite(
        "Nemotron 3.5 Transcribe Generated PEE Projection", "inference",
        ROOT / "tests" / "test_v8_nemotron35_transcribe_preencode.py",
        pytest=True, timeout_sec=90,
    ),
    "nemotron35_raw_mel": TestSuite(
        "Nemotron 3.5 Transcribe Generated Raw Mel", "inference",
        ROOT / "tests" / "test_v8_nemotron35_raw_mel.py",
        pytest=True, timeout_sec=90,
    ),
    "nemotron35_pee_fusion": TestSuite(
        "Nemotron 3.5 Transcribe Generated PEE Fusion", "inference",
        ROOT / "tests" / "test_v8_nemotron35_pee_fusion.py",
        pytest=True, timeout_sec=90,
    ),
    "inkling2_mini_q8_decoder_block": TestSuite(
        "Inkling 2 Mini Packed Q8 Decoder Blocks", "inference",
        ROOT / "tests" / "test_v8_inkling2_q8_decoder_block.py",
        unittest_targets=("tests.test_v8_inkling2_q8_decoder_block", "tests.test_v8_inkling2_cross_pass"),
    ),
    "inkling2_mini_q4km_decoder_block": TestSuite(
        "Inkling 2 Mini Mixed Q4_K_M Decoder Blocks", "inference",
        ROOT / "tests" / "test_v8_inkling2_q4km_block.py",
        unittest_targets=("tests.test_v8_inkling2_q4km_block",),
        timeout_sec=720,
    ),
    "inkling2_mini_iq2_xs_projection": TestSuite(
        "Inkling 2 Mini Generated IQ2_XS Projection", "inference",
        ROOT / "tests" / "test_v8_inkling2_iq2_xs_projection.py", pytest=True, timeout_sec=180,
    ),
    "inkling2_mini_q3_selected_expert": TestSuite(
        "Inkling 2 Mini Generated IQ2_XS/NVFP4 Expert", "inference",
        ROOT / "tests" / "test_v8_inkling2_q3_selected_expert.py", pytest=True, timeout_sec=180,
    ),
    "inkling2_q5_k_token_io": TestSuite(
        "Inkling 2 Mini Generated Q5_K Token I/O", "inference",
        ROOT / "tests" / "test_v8_inkling2_q5_k_token_io.py", pytest=True, timeout_sec=180,
    ),
    "inkling2_mixed_bf16_projection": TestSuite(
        "Inkling 2 Mini Mixed BF16 Projection", "inference",
        ROOT / "tests" / "test_v8_inkling2_mixed_bf16.py", pytest=True, timeout_sec=180,
    ),
    "inkling2_scaled_expert_routing": TestSuite(
        "Inkling 2 Mini Scaled Packed Expert Routing", "inference",
        ROOT / "tests" / "test_v8_inkling2_scaled_expert_routing.py", pytest=True, timeout_sec=180,
    ),
    "inkling2_ud_replay_admission": TestSuite(
        "Inkling 2 Mini Pinned Low-Bit Replay Admission", "inference",
        ROOT / "tests" / "test_v8_inkling2_ud_replay_admission.py", pytest=True, timeout_sec=60,
    ),
    "inkling_decision_bf16_ingress": TestSuite(
        "Inkling Decision Generated BF16 Token and Attention Ingress", "inference",
        ROOT / "tests" / "test_v8_inkling_decision_bf16_ingress.py", pytest=True, timeout_sec=300,
    ),
    "inkling_decision_bf16_sliding_prefix": TestSuite(
        "Inkling Decision Generated BF16 Sliding Prefix", "inference",
        ROOT / "tests" / "test_v8_inkling_decision_bf16_sliding_prefix.py", pytest=True, timeout_sec=300,
    ),
    "inkling_decision_bf16_full_request": TestSuite(
        "Inkling Decision Released BF16 Fresh Request", "inference",
        ROOT / "tests" / "test_v8_inkling_decision_bf16_full_request.py", pytest=True, timeout_sec=1200,
    ),
    "inkling2_mini_text_loop": TestSuite(
        "Inkling 2 Mini Generated Packed Text Loop", "inference",
        ROOT / "tests" / "test_v8_inkling2_text_loop.py",
        unittest_targets=("tests.test_v8_inkling2_text_loop",),
        timeout_sec=300,
    ),
    "tabpfn_v1_classification": TestSuite(
        "TabPFN v1 generated classification", "inference",
        ROOT / "tests" / "test_v8_tabpfn_v1.py", pytest=True,
    ),
    "inkling_decision_core_gate": TestSuite(
        "Inkling Decision Generated Confidence and Joint Schema Scores", "inference",
        ROOT / "tests" / "test_v8_inkling_decision_core_gate.py", pytest=True,
    ),
    "inkling2_mini_gguf_import_contract": TestSuite(
        "Inkling 2 Mini GGUF Tensor and Loop Contract", "inference",
        ROOT / "tests" / "test_v8_inkling2_gguf_import_contract.py",
        unittest_targets=("tests.test_v8_inkling2_gguf_import_contract", "tests.test_v8_gguf_source_integrity"),
    ),
    "inkling2_mini_import_audit": TestSuite(
        "Inkling 2 Mini Import Metadata and State Schedule", "inference",
        ROOT / "tests" / "test_v8_inkling2_mini_audit.py",
        unittest_targets=("tests.test_v8_inkling2_mini_audit",),
    ),
    "inkling2_mini_routed_moe": TestSuite(
        "Inkling 2 Mini Routed MoE and Packed GGUF Expert Weights", "inference",
        ROOT / "tests" / "test_v8_inkling2_routed_moe.py",
        unittest_targets=("tests.test_v8_inkling2_routed_moe",),
    ),
    "inkling2_mini_router": TestSuite(
        "Inkling 2 Mini Generated Sigmoid Router", "inference",
        ROOT / "tests" / "test_v8_inkling2_router.py",
        unittest_targets=("tests.test_v8_inkling2_router",),
    ),
    "inkling2_mini_expert_weights": TestSuite(
        "Inkling 2 Mini Expert Import and Generated Softcapped SwiGLU", "inference",
        ROOT / "tests" / "test_v8_inkling2_expert_weights.py",
        unittest_targets=("tests.test_v8_inkling2_expert_weights",),
    ),
    "inkling2_mini_sliding_attention": TestSuite(
        "Inkling 2 Mini Generated Sliding Attention Output", "inference",
        ROOT / "tests" / "test_v8_inkling2_sliding_attention.py",
        unittest_targets=("tests.test_v8_inkling2_sliding_attention",),
    ),
    "inkling2_mini_relative_attention": TestSuite(
        "Inkling 2 Mini Generated Relative and Sink Attention", "inference",
        ROOT / "tests" / "test_v8_inkling2_mini_relative_attention.py",
        unittest_targets=("tests.test_v8_inkling2_mini_relative_attention",),
    ),
    "inkling2_mini_causal_kv": TestSuite(
        "Inkling 2 Mini Generated K/V Continuation and Slot Isolation", "inference",
        ROOT / "tests" / "test_v8_inkling2_mini_causal_kv.py",
        unittest_targets=("tests.test_v8_inkling2_mini_causal_kv",),
    ),
    "inkling2_mini_generated_projections": TestSuite(
        "Inkling 2 Mini Generated Layer-6 Projection Replay", "inference",
        ROOT / "tests" / "test_v8_inkling2_mini_projections.py",
        unittest_targets=("tests.test_v8_inkling2_mini_projections",),
    ),
    "tts_checked_call_codegen": TestSuite(
        "TTS Generated Checked Call Graph", "kernels",
        ROOT / "tests" / "test_v8_checked_call_codegen.py",
    ),
    "tts_runtime_extent_lowering": TestSuite(
        "TTS Runtime Extent Full v8 Lowering", "kernels",
        ROOT / "tests" / "test_v8_runtime_extent_lowering.py",
    ),
    "tts_checked_static_entry": TestSuite(
        "TTS Fixed-Size Checked Native Entry", "kernels",
        ROOT / "tests" / "test_v8_checked_static_entry.py",
    ),
    "tts_kokoro_generated_embedding": TestSuite(
        "TTS Kokoro Generated Embedding and X-Ray Oracle", "kernels",
        ROOT / "tests" / "test_v8_kokoro_generated_embedding.py",
    ),
    "tts_linear_rows_oracle": TestSuite(
        "TTS Checked FP32 Linear Rows PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_linear_rows_oracle.py",
    ),
    "tts_kokoro_generated_projection": TestSuite(
        "TTS Kokoro Generated Embedding and Projection X-Ray Oracle", "kernels",
        ROOT / "tests" / "test_v8_kokoro_generated_projection.py",
    ),
    "tts_kokoro_runtime_header": TestSuite(
        "TTS Kokoro Runtime-Length Embedding and Projection", "kernels",
        ROOT / "tests" / "test_v8_kokoro_runtime_header.py",
    ),
    "tts_kokoro_runtime_albert_layer": TestSuite(
        "TTS Kokoro Runtime-Length First ALBERT Layer", "kernels",
        ROOT / "tests" / "test_v8_kokoro_runtime_albert_layer.py",
    ),
    "tts_kokoro_runtime_encoder": TestSuite(
        "TTS Kokoro Runtime-Length Complete Phoneme Encoder", "kernels",
        ROOT / "tests" / "test_v8_kokoro_runtime_encoder.py",
    ),
    "tts_kokoro_runtime_duration": TestSuite(
        "TTS Kokoro Runtime-Length Encoder and Duration", "kernels",
        ROOT / "tests" / "test_v8_kokoro_runtime_duration.py",
    ),
    "tts_kokoro_runtime_text_expansion": TestSuite(
        "TTS Kokoro Runtime-Length Acoustic Text and Expansion", "kernels",
        ROOT / "tests" / "test_v8_kokoro_runtime_text_expansion.py",
    ),
    "tts_kokoro_runtime_prosody_shared": TestSuite(
        "TTS Kokoro Runtime-Length Shared Prosody Scan", "kernels",
        ROOT / "tests" / "test_v8_kokoro_runtime_prosody_shared.py",
    ),
    "tts_kokoro_runtime_prosody_norm": TestSuite(
        "TTS Kokoro Runtime-Length F0 and Noise Entry", "kernels",
        ROOT / "tests" / "test_v8_kokoro_runtime_prosody_norm.py",
    ),
    "tts_kokoro_runtime_prosody_complete": TestSuite(
        "TTS Kokoro Runtime-Length Complete F0 and Noise", "kernels",
        ROOT / "tests" / "test_v8_kokoro_runtime_prosody_complete.py",
    ),
    "tts_kokoro_runtime_decoder_ingress": TestSuite(
        "TTS Kokoro Runtime-Length Decoder Ingress", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_decoder_ingress.py",
        timeout_sec=300,
    ),
    "tts_kokoro_runtime_decoder_encode": TestSuite(
        "TTS Kokoro Runtime-Length First Decoder Block", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_decoder_encode.py",
        timeout_sec=600,
    ),
    "tts_kokoro_runtime_decoder_complete": TestSuite(
        "TTS Kokoro Runtime-Length Complete Acoustic Decoder", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_decoder_complete.py",
        timeout_sec=900,
    ),
    "tts_kokoro_runtime_generator_stage0": TestSuite(
        "TTS Kokoro Runtime-Length First Generator Upsample", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_generator_stage0.py",
        timeout_sec=900,
    ),
    "tts_kokoro_runtime_source_projection": TestSuite(
        "TTS Kokoro Runtime-Length F0 Source Projection", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_source_projection.py",
        timeout_sec=300,
    ),
    "tts_kokoro_runtime_source_stft_conv": TestSuite(
        "TTS Kokoro Runtime-Length Source STFT and Convolution", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_source_stft_conv.py",
        timeout_sec=300,
    ),
    "tts_kokoro_runtime_stage0_join": TestSuite(
        "TTS Kokoro Runtime-Length First Generator Join", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_stage0_join.py",
        timeout_sec=300,
    ),
    "tts_kokoro_runtime_stage0_pool": TestSuite(
        "TTS Kokoro Runtime-Length First Generator Pool", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_stage0_pool.py",
        timeout_sec=420,
    ),
    "tts_kokoro_runtime_stage1_ingress": TestSuite(
        "TTS Kokoro Runtime-Length Second Generator Ingress", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_stage1_ingress.py",
        timeout_sec=420,
    ),
    "tts_kokoro_runtime_stage1_source_join": TestSuite(
        "TTS Kokoro Runtime-Length Second Source Join", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_stage1_source_join.py",
        timeout_sec=420,
    ),
    "tts_kokoro_runtime_waveform": TestSuite(
        "TTS Kokoro Runtime-Length Diagnostic Waveform", "inference",
        ROOT / "tests" / "test_v8_kokoro_runtime_waveform.py",
        timeout_sec=900,
    ),
    "tts_checked_op_constants": TestSuite(
        "Checked Per-Operation ABI Constants Generated Graph", "kernels",
        ROOT / "tests" / "test_v8_checked_op_constants.py",
    ),
    "tts_kokoro_generated_qkv": TestSuite(
        "TTS Kokoro Generated QKV X-Ray Oracle", "kernels",
        ROOT / "tests" / "test_v8_kokoro_generated_qkv.py",
    ),
    "tts_attention_full_token_major_oracle": TestSuite(
        "TTS Full Token-Major Attention PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_attention_full_token_major_oracle.py",
    ),
    "tts_attention_full_token_major_generated": TestSuite(
        "Model-Neutral Generated Full Token-Major Attention", "kernels",
        ROOT / "tests" / "test_v8_attention_full_token_major_generated.py",
    ),
    "tts_kokoro_generated_attention_context": TestSuite(
        "TTS Kokoro Generated Attention Context X-Ray Oracle", "kernels",
        ROOT / "tests" / "test_v8_kokoro_generated_attention_context.py",
    ),
    "feature_concat_broadcast_oracle": TestSuite(
        "Checked FP32 Feature Broadcast Concat Numerical Oracle", "kernels",
        ROOT / "tests" / "test_v8_feature_concat_broadcast_oracle.py",
    ),
    "feature_concat_broadcast_generated": TestSuite(
        "Model-Neutral Generated Feature Broadcast Composition", "inference",
        ROOT / "tests" / "test_v8_feature_concat_broadcast_generated.py",
    ),
    "normalization_checked_generated": TestSuite(
        "Model-Neutral Checked Normalization Generated Graph", "kernels",
        ROOT / "tests" / "test_v8_normalization_checked_generated.py",
    ),
    "tts_kokoro_generated_albert_layer": TestSuite(
        "Kokoro Complete First ALBERT Layer and X-Ray Oracle", "kernels",
        ROOT / "tests" / "test_v8_kokoro_generated_albert_layer.py",
    ),
    "tts_kokoro_generated_encoder": TestSuite(
        "Kokoro Complete Shared-Layer Encoder and X-Ray Oracle", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_encoder.py",
        # Four compiled 147-operation graphs, independent affine checks and
        # standalone replay exceeded the default 120s on a hosted runner.
        timeout_sec=300,
    ),
    "tts_kokoro_generated_duration": TestSuite(
        "Kokoro Connected Encoder and Duration Predictor Oracle", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_duration.py",
        timeout_sec=180,
    ),
    "tts_kokoro_generated_expansion": TestSuite(
        "Kokoro Generated Duration and Two-Stream Expansion Oracle", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_expansion.py",
        timeout_sec=180,
    ),
    "normalization_checked_oracle": TestSuite(
        "Checked LayerNorm and Tanh GELU Numerical Contracts", "kernels",
        ROOT / "tests" / "test_v8_normalization_checked_oracle.py",
    ),
    "tts_duration_logits_runtime_graph": TestSuite(
        "TTS Duration Logits Full v8 Lowering", "kernels",
        ROOT / "tests" / "test_v8_duration_logits_runtime_graph.py",
    ),
    "tts_duration_two_stream_runtime_graph": TestSuite(
        "TTS Two-Stream Duration Generated Graph", "kernels",
        ROOT / "tests" / "test_v8_duration_two_stream_runtime_graph.py",
    ),
    "tts_istft_oracle": TestSuite(
        "TTS Inverse STFT PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_istft_oracle.py",
    ),
    "tts_duration_expand_oracle": TestSuite(
        "TTS Duration Expansion PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_duration_expand_oracle.py",
    ),
    "tts_duration_expand_token_major_oracle": TestSuite(
        "TTS Token-Major Duration Expansion Numerical Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_duration_expand_token_major_oracle.py",
    ),
    "tts_text_embedding_oracle": TestSuite(
        "TTS Channel-Major Text Embedding Numerical Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_text_embedding_oracle.py",
    ),
    "tts_text_embedding_generated": TestSuite(
        "Model-Neutral Generated Checked Embedding", "inference",
        ROOT / "tests" / "test_v8_audio_text_embedding_generated.py",
    ),
    "tts_kokoro_generated_text_embedding": TestSuite(
        "Kokoro Generated Acoustic Text Embedding and Duration Alignment", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_text_embedding.py",
        timeout_sec=180,
    ),
    "tts_kokoro_text_primitives": TestSuite(
        "TTS Checked Conv1D, Transpose, and LeakyReLU Oracles", "kernels",
        ROOT / "tests" / "test_v8_kokoro_text_primitives.py",
    ),
    "tts_adain_instance_norm_oracle": TestSuite(
        "TTS AdaIN InstanceNorm PyTorch Oracle and Bounds", "kernels",
        ROOT / "tests" / "test_v8_audio_adain_instance_norm_oracle.py",
    ),
    "tts_adain_instance_norm_live": TestSuite(
        "TTS AdaIN InstanceNorm Live PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_adain_instance_norm_live.py",
    ),
    "tts_checked_adain_generated": TestSuite(
        "Model-Neutral Checked AdaIN Generated Graph", "inference",
        ROOT / "tests" / "test_v8_checked_adain_generated.py",
    ),
    "tts_scaled_sum_strided_oracle": TestSuite(
        "TTS Checked Strided Scaled Sum Numerical Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_scaled_sum_strided.py",
    ),
    "tts_checked_scaled_sum_generated": TestSuite(
        "Model-Neutral Checked Strided Scaled Sum Generated Graph", "inference",
        ROOT / "tests" / "test_v8_checked_scaled_sum_generated.py",
    ),
    "tts_kokoro_generated_prosody_norm": TestSuite(
        "Kokoro Generated First F0/Noise AdaIN Stages", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_prosody_norm.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generated_prosody_first_block": TestSuite(
        "Kokoro Generated First F0/Noise Residual Blocks", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_prosody_first_block.py",
        timeout_sec=300,
    ),
    "tts_prosody_upsample_oracle": TestSuite(
        "TTS Nearest and Depthwise Transposed Conv1D Pinned Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_prosody_upsample_oracle.py",
    ),
    "tts_dense_deconv_oracle": TestSuite(
        "TTS Dense Transposed Conv1D PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_dense_deconv_oracle.py",
    ),
    "tts_dense_deconv_generated": TestSuite(
        "Model-Neutral Generated Dense Transposed Conv1D Graph", "inference",
        ROOT / "tests" / "test_v8_audio_dense_deconv_generated.py",
    ),
    "tts_reflect_pad_oracle": TestSuite(
        "TTS Left Reflection Independent Numerical Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_reflect_pad_oracle.py",
    ),
    "tts_reflect_pad_generated": TestSuite(
        "Model-Neutral Generated Left Reflection and Consumer", "inference",
        ROOT / "tests" / "test_v8_audio_reflect_pad_generated.py",
    ),
    "tts_runtime_extent_scale": TestSuite(
        "Checked Runtime Extent Scale", "kernels",
        ROOT / "tests" / "test_v8_runtime_extent_scale.py",
    ),
    "tts_runtime_extent_affine": TestSuite(
        "Checked Runtime Extent Affine", "kernels",
        ROOT / "tests" / "test_v8_runtime_extent_affine.py",
    ),
    "tts_runtime_extent_affine_generated": TestSuite(
        "Model-Neutral Generated Affine Extent and Consumer", "inference",
        ROOT / "tests" / "test_v8_runtime_extent_affine_generated.py",
    ),
    "tts_prosody_upsample_generated": TestSuite(
        "Model-Neutral Generated A-to-2A Upsampling Graph", "inference",
        ROOT / "tests" / "test_v8_prosody_upsample_generated.py",
    ),
    "tts_kokoro_generated_complete_prosody": TestSuite(
        "Kokoro Generated Complete F0/Noise Prosody", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_prosody_complete.py",
        timeout_sec=300,
    ),
    "tts_audio_concat_channels": TestSuite(
        "TTS Checked Channel-Major Concatenation NumPy Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_concat_channels_checked.py",
    ),
    "tts_audio_concat_channels_generated": TestSuite(
        "Model-Neutral Generated Checked Channel Join", "inference",
        ROOT / "tests" / "test_v8_audio_concat_channels_generated.py",
    ),
    "tts_kokoro_generated_decoder_ingress": TestSuite(
        "Kokoro Connected Generated Decoder Ingress", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_decoder_ingress.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generated_decoder_encode": TestSuite(
        "Kokoro Connected Generated First Decoder Block", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_decoder_encode.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generated_decoder_complete": TestSuite(
        "Kokoro Connected Generated Complete Acoustic Decoder", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_decoder_complete.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generated_generator_stage0": TestSuite(
        "Kokoro Connected Generated First Waveform Generator Upsample", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_generator_stage0.py",
        timeout_sec=300,
    ),
    "tts_audio_stft_mag_phase": TestSuite(
        "Checked Audio Magnitude/Phase STFT NumPy and PyTorch Oracles", "kernels",
        ROOT / "tests" / "test_v8_audio_stft_mag_phase_oracle.py",
    ),
    "tts_audio_harmonic_source": TestSuite(
        "Checked Harmonic Source Direct Kokoro/PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_harmonic_source_oracle.py",
    ),
    "tts_audio_harmonic_source_weighted_fma": TestSuite(
        "Checked Weighted-FMA Harmonic Source Pinned PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_harmonic_source_weighted_fma_oracle.py",
    ),
    "tts_audio_noise_counter": TestSuite(
        "Checked Request-Local Gaussian Excitation Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_noise_counter_oracle.py",
    ),
    "tts_native_kokoro_wav_host": TestSuite(
        "Native Kokoro WAV Host Seeded Excitation Contract", "inference",
        ROOT / "tests" / "test_v8_native_kokoro_wav_host.py",
    ),
    "tts_kokoro_request_package": TestSuite(
        "Kokoro Static and Runtime Request Package BUMP and Bounds Contract", "inference",
        ROOT / "tests" / "test_v8_kokoro_request_package.py",
    ),
    "tts_kokoro_native_dispatch": TestSuite(
        "Kokoro Native Exact and Runtime Length Dispatch and Artifact Identity", "inference",
        ROOT / "tests" / "test_v8_kokoro_native_dispatch.py",
    ),
    "tts_kokoro_native_lexicon_text": TestSuite(
        "Kokoro Native Dictionary Text Preparation and Dispatch", "inference",
        ROOT / "tests" / "test_v8_kokoro_native_lexicon_text.py",
    ),
    "tts_kokoro_accessibility_text_plan": TestSuite(
        "Kokoro Pinned Text Conversion and Bounded Chunk Planning", "inference",
        ROOT / "tests" / "test_v8_kokoro_accessibility_text_plan.py",
    ),
    "tts_kokoro_whole_text_wav": TestSuite(
        "Kokoro Whole-Text Persistent Worker and WAV Publication", "inference",
        ROOT / "tests" / "test_v8_kokoro_whole_text_wav.py",
    ),
    "tts_kokoro_whisper_roundtrip": TestSuite(
        "Generated Kokoro to Whisper Known-Text Round Trip", "inference",
        ROOT / "tests" / "test_v8_kokoro_whisper_roundtrip.py",
        timeout_sec=300,
        unittest_targets=(
            "tests.test_v8_kokoro_whisper_roundtrip.KokoroWhisperRoundTripTest.test_asset_coverage_is_explicit",
            "tests.test_v8_kokoro_whisper_roundtrip.KokoroWhisperRoundTripTest.test_generated_speech_round_trip",
        ),
    ),
    "tts_kokoro_whisper_long_reply_eval": TestSuite(
        "Kokoro to Whisper Long-Reply Integrity and Critical-Fact Evaluation", "inference",
        ROOT / "tests" / "test_v8_kokoro_whisper_long_reply_eval.py",
    ),
    "nemotron_asr_rnnt_predictor": TestSuite(
        "Nemotron ASR Generated RNNT Prediction and LSTM State", "inference",
        ROOT / "tests" / "test_v8_nemotron_asr_predictor.py", pytest=True,
    ),
    "nemotron_asr_native_rnnt_decode": TestSuite(
        "Nemotron ASR Native RNNT Decoding and Blank Control", "inference",
        ROOT / "tests" / "test_v8_nemotron_native_rnnt_decode.py", pytest=True,
    ),
    "strands_fresh_text": TestSuite(
        "Strands Fresh Text Decisions and Session Recovery", "inference",
        ROOT / "tests" / "test_v8_strands_text_harness.py", pytest=True,
    ),
    "strands_adapted_replay": TestSuite(
        "Strands Released Adapted Backbone and Pointer Replay", "inference",
        ROOT / "tests" / "test_v8_strands_adapted_replay.py", pytest=True,
    ),
    "phonon31m_text_to_wav": TestSuite(
        "Phonon 31M Generated Text to WAV and Frame Trajectory", "inference",
        ROOT / "tests" / "test_v8_phonon31m_text_to_wav.py", pytest=True, timeout_sec=300,
    ),
    "phonon31m_cached_decode": TestSuite(
        "Phonon 31M Checked Resident Causal Decode", "inference",
        ROOT / "tests" / "test_v8_phonon31m_cached_decode.py", pytest=True,
    ),
    "phonon31m_text_backbone": TestSuite(
        "Phonon 31M Generated Text Backbone and First Frame", "inference",
        ROOT / "tests" / "test_v8_phonon31m_text_backbone.py", pytest=True,
    ),
    "phonon31m_lsd_flow": TestSuite(
        "Phonon 31M Generated LSD Step and Waveform", "inference",
        ROOT / "tests" / "test_v8_phonon31m_lsd_flow.py", pytest=True,
    ),
    "nemotron_asr_waveform_harness": TestSuite(
        "Nemotron ASR Generated Audio Frontend and WAV Harness", "inference",
        ROOT / "tests" / "test_v8_nemotron_asr_waveform.py", pytest=True, timeout_sec=300,
    ),
    "nemotron_asr_conformer_stack": TestSuite(
        "Nemotron ASR Generated Conformer Stack", "inference",
        ROOT / "tests" / "test_v8_nemotron_asr_conformer_stack.py", pytest=True,
    ),
    "nemotron_asr_conformer_block": TestSuite(
        "Nemotron ASR Generated Conformer Block With History", "inference",
        ROOT / "tests" / "test_v8_nemotron_asr_conformer_block.py", pytest=True,
    ),
    "nemotron_asr_relative_attention": TestSuite(
        "Nemotron ASR Generated Streaming Relative Attention", "inference",
        ROOT / "tests" / "test_v8_attention_relative_ranges_checked.py", pytest=True,
    ),
    "nemotron_asr_streaming_stem": TestSuite(
        "Nemotron ASR Generated Causal Convolution Stem", "inference",
        ROOT / "tests" / "test_v8_nemotron_asr_streaming_stem.py", pytest=True,
    ),
    "whisper_public_audio_spawn": TestSuite(
        "Whisper Public Audio Spawn Contract", "inference",
        ROOT / "tests" / "test_v8_kokoro_whisper_roundtrip.py",
        unittest_targets=(
            "tests.test_v8_kokoro_whisper_roundtrip.KokoroWhisperRoundTripTest.test_public_audio_entry_uses_importable_worker_target",
        ),
    ),
    "nemotron_asr_streaming_rnnt_joint": TestSuite(
        "Nemotron Streaming ASR Generated RNNT Joint", "inference",
        ROOT / "tests" / "test_v8_nemotron_asr_rnnt_joint.py", pytest=True,
    ),
    "whisper_native_attention_alignment": TestSuite(
        "Native Selected-Attention Token Alignment", "inference",
        ROOT / "tests" / "test_v8_alignment_attention_dtw.py",
    ),
    "whisper_generated_attention_alignment": TestSuite(
        "Generated Selected-Attention Token Alignment", "inference",
        ROOT / "tests" / "test_v8_alignment_attention_dtw_generated.py",
        unittest_targets=("tests.test_v8_alignment_attention_dtw_generated",),
    ),
    "whisper_native_attention_trace": TestSuite(
        "Native Selected-Attention Trace", "inference",
        ROOT / "tests" / "test_v8_attention_last_query_prob_trace.py",
    ),
    "whisper_generated_attention_trace": TestSuite(
        "Generated Selected-Attention Trace", "inference",
        ROOT / "tests" / "test_v8_attention_last_query_prob_trace_generated.py",
    ),
    "whisper_alignment_trace_authoring": TestSuite(
        "Whisper Alignment Trace Authoring", "inference",
        ROOT / "tests" / "test_v8_whisper_alignment_trace_manifest.py",
    ),
    "whisper_word_boundary_evaluation": TestSuite(
        "Whisper Word Boundary Evaluation Contract", "inference",
        ROOT / "tests" / "test_v8_whisper_word_boundary_eval.py",
    ),
    "whisper_filler_review": TestSuite(
        "Whisper Filler Review Contract", "inference",
        ROOT / "tests" / "test_v8_whisper_filler_review.py",
    ),
    "tts_kokoro_native_speech_session": TestSuite(
        "Kokoro Native Speech Stop, Replace and Recovery", "inference",
        ROOT / "tests" / "test_v8_kokoro_native_speech_session.py",
    ),
    "accessible_voice_control": TestSuite(
        "Confirmed Voice Request and Correlated CKE Reply", "inference",
        ROOT / "tests" / "test_v8_accessible_voice.py",
    ),
    "tts_kokoro_voice_playback": TestSuite(
        "Checked Kokoro Whole-Text WAV Playback Adapter", "inference",
        ROOT / "tests" / "test_v8_kokoro_voice_playback.py",
    ),
    "tts_kokoro_document_plan": TestSuite(
        "Checked Kokoro Long-Document Source Coverage", "inference",
        ROOT / "tests" / "test_v8_kokoro_document_plan.py",
    ),
    "tts_audio_harmonic_source_generated": TestSuite(
        "Checked Harmonic Source Normal-Compiler Generated Graph", "inference",
        ROOT / "tests" / "test_v8_audio_harmonic_source_generated.py",
    ),
    "tts_audio_tanh_checked": TestSuite(
        "Checked Strided Tanh NumPy and PyTorch Oracles", "kernels",
        ROOT / "tests" / "test_v8_audio_tanh_checked_oracle.py",
    ),
    "tts_audio_clip_checked": TestSuite(
        "Checked Strided Clip Independent NumPy Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_clip_checked_oracle.py",
    ),
    "tts_audio_snake_checked": TestSuite(
        "Checked Channelwise Snake PyTorch Oracles", "kernels",
        ROOT / "tests" / "test_v8_audio_snake_checked_oracle.py",
    ),
    "tts_audio_snake_generated": TestSuite(
        "Checked Channelwise Snake Normal-Compiler Generated Graph", "inference",
        ROOT / "tests" / "test_v8_audio_snake_generated.py",
    ),
    "tts_audio_snake_beta_checked": TestSuite(
        "Checked Two-Parameter SnakeBeta Independent Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_snake_beta_checked.py",
    ),
    "tts_audio_snake_beta_generated": TestSuite(
        "Checked Two-Parameter SnakeBeta Generated Graph", "inference",
        ROOT / "tests" / "test_v8_audio_snake_beta_generated.py",
    ),
    "tts_dense_deconv_crop_right": TestSuite(
        "Checked Right-Cropped Dense ConvTranspose1D Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_dense_deconv_crop_right.py",
    ),
    "tts_dense_deconv_crop_right_generated": TestSuite(
        "Checked Right-Cropped Dense ConvTranspose1D Generated Graph", "inference",
        ROOT / "tests" / "test_v8_audio_dense_deconv_crop_right_generated.py",
    ),
    "tts_audio_dilated_conv": TestSuite(
        "Checked Dilated Conv1D PyTorch Oracles", "kernels",
        ROOT / "tests" / "test_v8_audio_dilated_conv_oracle.py",
    ),
    "tts_audio_conv_hardware_fma": TestSuite(
        "Checked Conv1D Hardware FMA and Pinned PyTorch Oracles", "kernels",
        ROOT / "tests" / "test_v8_audio_conv_hwfma_oracle.py",
    ),
    "tts_audio_conv_parallel": TestSuite(
        "Checked Parallel Conv1D Pinned PyTorch and Serial AVX2 Oracles", "kernels",
        ROOT / "tests" / "test_v8_audio_conv_parallel_oracle.py",
    ),
    "tts_audio_conv_parallel_generated": TestSuite(
        "Checked Parallel Conv1D Normal-Compiler Graph", "inference",
        ROOT / "tests" / "test_v8_audio_conv_parallel_generated.py",
    ),
    "tts_audio_dilated_conv_generated": TestSuite(
        "Checked Dilated Conv1D and Snake Generated Graph", "inference",
        ROOT / "tests" / "test_v8_audio_dilated_conv_generated.py",
    ),
    "tts_audio_source_projection_generated": TestSuite(
        "Kokoro Generated Harmonic Source Linear Tanh Projection", "inference",
        ROOT / "tests" / "test_v8_audio_source_projection_generated.py",
    ),
    "tts_kokoro_generated_f0_source": TestSuite(
        "Kokoro Generated F0 to Harmonic Source Projection", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_f0_source.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generated_source_stft_conv": TestSuite(
        "Kokoro Generated Source STFT and First Convolution", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_source_stft_conv.py",
        timeout_sec=300,
    ),
    "tts_kokoro_source_impact_diagnostic": TestSuite(
        "Kokoro Source Impact and Oracle Reproduction Diagnostic", "inference",
        ROOT / "tests" / "test_v8_kokoro_source_impact_diagnostic.py",
        timeout_sec=300,
    ),
    "tts_kokoro_oracle_circuit_inventory": TestSuite(
        "Kokoro Diagnostic Circuit Regeneration", "inference",
        ROOT / "tests" / "test_v8_kokoro_oracle_circuit_inventory.py",
        unittest_targets=("tests.test_v8_kokoro_oracle_circuit_inventory",),
    ),
    "tts_kokoro_source_residual_prefix": TestSuite(
        "Kokoro Generated First Source Residual Prefix", "inference",
        ROOT / "tests" / "test_v8_kokoro_source_residual_prefix.py",
        timeout_sec=300,
    ),
    "tts_kokoro_source_residual_first_pair": TestSuite(
        "Kokoro Generated First Source Residual Pair", "inference",
        ROOT / "tests" / "test_v8_kokoro_source_residual_first_pair.py",
        timeout_sec=300,
    ),
    "tts_kokoro_source_residual_block0": TestSuite(
        "Kokoro Generated Complete First Source Residual Block", "inference",
        ROOT / "tests" / "test_v8_kokoro_source_residual_block0.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generator_stage0_join": TestSuite(
        "Kokoro Generated First Main and Source Generator Join", "inference",
        ROOT / "tests" / "test_v8_kokoro_generator_stage0_join.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generator_main_resblock0": TestSuite(
        "Kokoro Generated First Main Generator Residual Block", "inference",
        ROOT / "tests" / "test_v8_kokoro_generator_main_resblock0.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generator_stage0_pool": TestSuite(
        "Kokoro Generated First-Stage Generator Pool", "inference",
        ROOT / "tests" / "test_v8_kokoro_generator_stage0_pool.py",
        timeout_sec=420,
    ),
    "tts_kokoro_generator_stage1_ingress": TestSuite(
        "Kokoro Generated Second Generator Upsample and Reflection", "inference",
        ROOT / "tests" / "test_v8_kokoro_generator_stage1_ingress.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generator_stage1_source_conv": TestSuite(
        "Kokoro Generated Second Source Convolution", "inference",
        ROOT / "tests" / "test_v8_kokoro_generator_stage1_source_conv.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generator_stage1_join": TestSuite(
        "Kokoro Generated Second Source Residual and Main Join", "inference",
        ROOT / "tests" / "test_v8_kokoro_generator_stage1_join.py",
        timeout_sec=300,
    ),
    "tts_kokoro_generator_stage1_pool": TestSuite(
        "Kokoro Generated Second-Stage Residual Pool", "inference",
        ROOT / "tests" / "test_v8_kokoro_generator_stage1_pool.py",
        # This full connected suite passed in 379.2s on the merged #795 CI
        # runner and timed out once at 420s. Preserve the blocking test with
        # measured headroom for runner variation; a 600s timeout still fails.
        timeout_sec=600,
    ),
    "tts_audio_spectral_head_oracle": TestSuite(
        "TTS Spectral Head Pinned PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_spectral_head_oracle.py",
    ),
    "tts_kokoro_istft_full_model": TestSuite(
        "Kokoro Direct Full-Model Inverse STFT", "kernels",
        ROOT / "tests" / "test_v8_kokoro_istft_full_model.py",
    ),
    "tts_kokoro_generated_waveform": TestSuite(
        "Kokoro Complete Generated Diagnostic Waveform", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_waveform.py",
        timeout_sec=300,
    ),
    "tts_kokoro_waveform_two_lengths": TestSuite(
        "Kokoro Exact-Length Circuit Authoring", "inference",
        ROOT / "tests" / "test_v8_kokoro_waveform_two_lengths.py",
        unittest_targets=("tests.test_v8_kokoro_waveform_two_lengths."
            "KokoroWaveformTwoLengthsTest.test_exact_bucket_authoring_preserves_default",),
    ),
    "tts_kokoro_waveform_two_lengths_asset": TestSuite(
        "Kokoro Exact-Length Asset-Backed Waveforms", "inference",
        ROOT / "tests" / "test_v8_kokoro_waveform_two_lengths.py",
        timeout_sec=480,
        unittest_targets=("tests.test_v8_kokoro_waveform_two_lengths."
            "KokoroWaveformTwoLengthsTest.test_loaded_exact_buckets_short_long_short",),
    ),
    "tts_kokoro_voice_bank_asset": TestSuite(
        "Kokoro Pinned Voice-Row Conditioning", "inference",
        ROOT / "tests" / "test_v8_kokoro_waveform_two_lengths.py",
        unittest_targets=("tests.test_v8_kokoro_waveform_two_lengths."
            "KokoroWaveformTwoLengthsTest.test_selected_voice_styles_match_pinned_bank",),
    ),
    "tts_checked_text_ops_generated": TestSuite(
        "Model-Neutral Checked Conv1D, Transpose, and Activation Graph", "inference",
        ROOT / "tests" / "test_v8_checked_text_ops_generated.py",
    ),
    "tts_kokoro_generated_text_encoder": TestSuite(
        "Kokoro Generated Acoustic Text Encoder and Duration Alignment", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_text_encoder.py",
        timeout_sec=180,
    ),
    "tts_kokoro_generated_prosody_shared": TestSuite(
        "Kokoro Generated Shared Prosody LSTM", "inference",
        ROOT / "tests" / "test_v8_kokoro_generated_prosody_shared.py",
        timeout_sec=180,
    ),
    "tts_duration_logits_oracle": TestSuite(
        "TTS Duration Logits Committed PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_duration_logits_oracle.py",
    ),
    "tts_embedding_oracle": TestSuite(
        "TTS Three-Table Embedding Pinned PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_bert_embedding_oracle.py",
    ),
    "tts_embedding_live": TestSuite(
        "TTS Three-Table Embedding Live Pinned PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_bert_embedding_live.py",
    ),
    "tts_duration_logits_live": TestSuite(
        "TTS Duration Logits Live PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_duration_logits_live.py",
    ),
    "tts_lstm_scan_oracle": TestSuite(
        "TTS Bidirectional LSTM Scan PyTorch Oracle", "kernels",
        ROOT / "tests" / "test_v8_audio_lstm_scan_oracle.py",
    ),
    "tts_adaptive_layer_norm_oracle": TestSuite(
        "Adaptive LayerNorm Native Fixture and Safety", "kernels",
        ROOT / "tests" / "test_v8_audio_adaptive_layer_norm_oracle.py",
        unittest_targets=tuple("tests.test_v8_audio_adaptive_layer_norm_oracle.AdaptiveLayerNormOracleTest." + name for name in (
            "test_committed_torch_fixture", "test_optimized_matches_scalar",
            "test_rejection_preserves_output", "test_exact_capacity_and_large_geometry_rejection")),
    ),
    "tts_adaptive_layer_norm_live": TestSuite(
        "Adaptive LayerNorm Native versus Live PyTorch", "kernels",
        ROOT / "tests" / "test_v8_audio_adaptive_layer_norm_oracle.py",
        unittest_targets=("tests.test_v8_audio_adaptive_layer_norm_oracle.AdaptiveLayerNormOracleTest.test_live_torch_oracle",
                          "tests.test_v8_audio_adaptive_layer_norm_oracle.AdaptiveLayerNormOracleTest.test_live_production_geometry"),
    ),
    "tts_adaptive_layer_norm_reference": TestSuite(
        "Adaptive LayerNorm Fixture versus Live PyTorch", "kernels",
        ROOT / "tests" / "test_v8_audio_adaptive_layer_norm_oracle.py",
        unittest_targets=("tests.test_v8_audio_adaptive_layer_norm_oracle.AdaptiveLayerNormOracleTest.test_fixture_vs_live_oracle",),
        explicit_only=True,
    ),
    "rwkv7_providers": TestSuite(
        "RWKV-7 Block Providers vs PyTorch", "kernels",
        ROOT / "tests" / "test_v8_rwkv7_providers.py", pytest=True,
    ),
    "rwkv7_decode_oracle": TestSuite(
        "RWKV-7 Decode Pinned Fixture and Robustness", "kernels",
        ROOT / "tests" / "test_v8_rwkv7_decode_oracle.py",
        unittest_targets=tuple("tests.test_v8_rwkv7_decode_oracle.Rwkv7DecodeOracleTest." + name for name in (
            "test_tail_alias_contract", "test_norm_kk_independent_heads",
            "test_committed_torch_fixture", "test_optimized_matches_scalar",
            "test_finite_overflow", "test_boundary_odd_dims",
            "test_saturation_zero_norms", "test_long_recurrence_changing_inputs",
            "test_inplace_state_allowed")),
    ),
    "rwkv7_decode_live": TestSuite(
        "RWKV-7 Decode Native versus Live PyTorch", "kernels",
        ROOT / "tests" / "test_v8_rwkv7_decode_oracle.py",
        unittest_targets=("tests.test_v8_rwkv7_decode_oracle.Rwkv7DecodeOracleTest.test_live_torch_oracle",),
    ),
    "tts_kokoro_bump_export": TestSuite(
        "Kokoro BUMP Export Contract", "kernels",
        ROOT / "tests" / "test_v8_kokoro_bump_export.py",
    ),
    "tts_kokoro_bump_export_live": TestSuite(
        "Kokoro Pinned BUMP Export and Waveform Invariant", "kernels",
        ROOT / "tests" / "test_v8_kokoro_bump_export_live.py",
    ),
    "tts_kokoro_checkpoint_manifest": TestSuite(
        "Kokoro Predictor Checkpoint Manifest", "kernels",
        ROOT / "tests" / "test_v8_kokoro_checkpoint_manifest.py",
    ),
    "tts_kokoro_checkpoint_live": TestSuite(
        "Kokoro Pinned Predictor Checkpoint Recapture", "kernels",
        ROOT / "tests" / "test_v8_kokoro_checkpoint_capture_live.py",
    ),
    "repository_hygiene": TestSuite(
        "Repository Test and Circuit Inventory Hygiene", "inference",
        ROOT / "tests" / "test_repository_hygiene.py",
        unittest_targets=("tests.test_repository_hygiene",),
    ),
    "kernel_oracle_reporting": TestSuite(
        "Kernel Oracle Reporting and Registration Contracts", "kernels",
        ROOT / "tests" / "test_kernel_oracle_reporting.py",
    ),
    "nightly_verdict_contract": TestSuite(
        "Nightly Required Verdict and Nonblocking Diagnostic Contracts", "inference",
        ROOT / "tests" / "test_verify_nightly_results.py",
    ),
    "make_diagnostic_verdicts": TestSuite(
        "Make and llama.cpp Parity Exit Contracts", "kernels",
        ROOT / "tests" / "test_make_diagnostic_verdicts.py",
    ),
    "nightly_runner_hardware": TestSuite(
        "Nightly Runner Hardware Capture",
        "inference",
        UNITTEST_DIR / "test_nightly_runner_hardware.py",
    ),
    "idle_nightly_coordinator": TestSuite(
        "Idle-host Nightly Coordinator",
        "inference",
        ROOT / "tests" / "test_idle_nightly_coordinator.py",
    ),
    # NOTE: Orchestration test disabled - v6.5 uses generated code with local helpers,
    # not orchestration layer. Use llamacpp-parity-full for quantized kernel validation.
    # "orchestration": TestSuite("Orchestration", "kernels", UNITTEST_DIR / "test_orchestration_layer.py"),

    # BF16 tests
    "relu_bf16": TestSuite("ReLU BF16", "bf16", BF16_DIR / "test_relu_bf16.py"),
    "gelu_bf16": TestSuite("GELU BF16", "bf16", BF16_DIR / "test_gelu_bf16.py"),
    "sigmoid_bf16": TestSuite("Sigmoid BF16", "bf16", BF16_DIR / "test_sigmoid_bf16.py"),
    "swiglu_bf16": TestSuite("SwiGLU BF16", "bf16", BF16_DIR / "test_swiglu_bf16.py"),
    "layernorm_bf16": TestSuite("LayerNorm BF16", "bf16", BF16_DIR / "test_layernorm_bf16.py"),
    "rmsnorm_bf16": TestSuite("RMSNorm BF16", "bf16", BF16_DIR / "test_rmsnorm_bf16.py"),
    "rope_bf16": TestSuite("RoPE BF16", "bf16", BF16_DIR / "test_rope_bf16.py"),
    "yarn_rope_explicit_positions_bf16": TestSuite("YaRN RoPE Position Providers BF16", "bf16", UNITTEST_DIR / "test_instella_yarn_rope.py"),
    "embedding_bf16": TestSuite("Embedding BF16", "bf16", BF16_DIR / "test_embedding_bf16.py"),
    "attention_bf16": TestSuite("Attention BF16", "bf16", BF16_DIR / "test_attention_bf16.py"),
    "mlp_bf16": TestSuite("MLP BF16", "bf16", BF16_DIR / "test_mlp_bf16.py"),
    "cross_entropy_bf16": TestSuite("Cross Entropy BF16", "bf16", BF16_DIR / "test_cross_entropy_bf16.py"),
    "vision_position_storage_bf16": TestSuite(
        "Vision Position Storage BF16",
        "bf16",
        BF16_DIR / "test_vision_position_storage_bf16.py", pytest=True,
    ),
    "v8_bf16_safetensors_lowering": TestSuite(
        "v8 BF16 safetensors lowering",
        "bf16",
        ROOT / "version" / "v8" / "scripts" / "bf16_safetensors_lowering_guard_v8.py",
        timeout_sec=180,
    ),
    "v8_bf16_file_backed_bump": TestSuite(
        "v8 BF16 file-backed BUMP",
        "bf16",
        UNITTEST_DIR / "test_bump_alloc_mixed.py",
    ),
    "v8_instella_moe_circuit_contracts": TestSuite(
        "Instella-MoE Circuit/Codegen Contracts",
        "inference",
        ROOT / "tests" / "test_v8_instella_moe_bringup.py",
        timeout_sec=300,
    ),
    "v8_instella_onednn_expert_contract": TestSuite(
        "Instella BF16 Expert Provider Contract",
        "inference",
        ROOT / "tests" / "test_v8_instella_onednn_expert_contract.py",
        timeout_sec=120,
    ),
    "v8_instella_onednn_expert_oracle": TestSuite(
        "Instella Pinned oneDNN Expert Oracle",
        "inference",
        ROOT / "tests" / "test_v8_instella_onednn_real_oracle.py",
        timeout_sec=180,
    ),
    "v8_instella_onednn_grouping_oracle": TestSuite(
        "Instella Pinned Grouped-Row Expert Oracle",
        "inference",
        ROOT / "tests" / "test_v8_instella_onednn_grouping_oracle.py",
        timeout_sec=180,
    ),
    "v8_instella_onednn_shared_contract": TestSuite(
        "Instella BF16 Shared FarSkip Contract",
        "inference",
        ROOT / "tests" / "test_v8_instella_onednn_shared_contract.py",
        timeout_sec=120,
    ),
    "v8_instella_onednn_shared_oracle": TestSuite(
        "Instella Pinned Shared FarSkip Oracle",
        "inference",
        ROOT / "tests" / "test_v8_instella_onednn_shared_oracle.py",
        timeout_sec=180,
    ),
    "v8_instella_onednn_generated_replay": TestSuite(
        "Instella Generated oneDNN Expert Replay",
        "inference",
        ROOT / "tests" / "test_v8_instella_onednn_generated_replay.py",
        timeout_sec=660,
    ),
    "v8_static_chat": TestSuite(
        "Generated v8 Static Chat Relocation and Link Policy",
        "inference",
        ROOT / "tests" / "test_v8_static_chat.py",
        timeout_sec=1200, pytest=True,
    ),
    "v8_xray_operation_bundle": TestSuite(
        "X-Ray Operation Replay Packet Integrity",
        "parity",
        ROOT / "tests" / "test_v8_xray_operation_bundle.py",
        timeout_sec=120,
    ),
    "v8_ggml_attention_packet": TestSuite(
        "X-Ray Pinned GGML Attention Replay Contracts",
        "parity",
        ROOT / "tests" / "test_v8_ggml_attention_packet.py",
        timeout_sec=120,
    ),
    "v8_nonflash_attention_operands": TestSuite(
        "X-Ray Non-Flash Attention Operand Contracts",
        "parity",
        ROOT / "tests" / "test_v8_nonflash_attention_operands.py",
        timeout_sec=120,
    ),
    "v8_xray_execution_equivalence": TestSuite(
        "X-Ray Full/Chunked Execution Equivalence",
        "parity",
        ROOT / "tests" / "test_v8_xray_execution_equivalence.py",
        timeout_sec=120,
    ),
    "v8_xray_conv_operands": TestSuite(
        "X-Ray Convolution Operand Construction",
        "parity",
        ROOT / "tests" / "test_v8_xray_conv_operands.py",
        timeout_sec=120,
    ),
    "v8_f16_patch_projection_replay": TestSuite(
        "X-Ray FP16 Patch Projection Replay",
        "parity",
        ROOT / "tests" / "test_v8_replay_f16_patch_projection.py",
        timeout_sec=120,
    ),
    "v8_instella_vl_host_geometry": TestSuite(
        "Instella VL CPU Host Geometry",
        "inference",
        ROOT / "tests" / "test_v8_instella_vl_cpu.py",
        timeout_sec=120,
    ),
    "v8_instella_vl_generated_clip": TestSuite(
        "Instella VL Generated CLIP Composition",
        "parity",
        ROOT / "tests" / "test_v8_instella_vl_checked.py",
        unittest_targets=("tests.test_v8_instella_vl_checked",),
        timeout_sec=120,
    ),
    "v8_super_vl_projector": TestSuite(
        "Super-VL BF16 MTP final normalization, pixel shuffle and projection", "inference",
        ROOT / "tests" / "test_v8_super_vl.py", pytest=True,
    ),
    "v8_nemotron_vl_projector_input": TestSuite(
        "Nemotron VL Generated Projector Input Packing",
        "parity",
        ROOT / "tests" / "test_v8_nemotron_vl_projector_input.py",
        timeout_sec=120,
    ),
    "v8_nemotron_vl_projector": TestSuite(
        "Nemotron VL Generated Weighted Projector",
        "parity",
        ROOT / "tests" / "test_v8_nemotron_vl_projector.py",
        timeout_sec=120,
    ),
    "v8_nemotron_radio_checked": TestSuite(
        "Nemotron VL Generated RADIO Block",
        "parity",
        ROOT / "tests" / "test_v8_nemotron_radio_checked.py",
        timeout_sec=120,
    ),
    "v8_nemotron_vision_http_contract": TestSuite(
        "Nemotron VL HTTP Profile and Image Span",
        "inference",
        ROOT / "server" / "tests" / "test_vision_nemotron.py",
        timeout_sec=120,
    ),
    "v8_vision_http_admission": TestSuite(
        "Vision HTTP Admission and Worker Lifecycle",
        "inference",
        ROOT / "server" / "tests" / "test_vision_http.py",
        unittest_targets=("server.tests.test_vision_http", "server.tests.test_vision_linear_contract"),
        timeout_sec=120,
    ),
    "v8_pi_vision_attachment": TestSuite(
        "Pi One-Shot Vision Attachment Contract",
        "inference",
        ROOT / "server" / "tests" / "test_pi_vision_once.py",
        timeout_sec=120,
    ),
    "v8_vision_repl_contract": TestSuite(
        "Vision REPL History and Cancellation Contract",
        "inference",
        ROOT / "server" / "tests" / "test_vision_repl.py",
        timeout_sec=120,
    ),
    "v8_visual_session": TestSuite(
        "Native Visual Session Geometry and Lifecycle",
        "inference", ROOT / "server" / "tests" / "test_visual_session.py",
        timeout_sec=240, pytest=True,
    ),
    "ocria_nano_reference_scoring": TestSuite(
        "OCRia Reference Scoring Contracts (No Model Assets)",
        "inference", ROOT / "tests" / "test_ocria_nano_reference.py",
        unittest_targets=("tests.test_ocria_nano_reference",),
    ),
    "v8_hidden_export_extents": TestSuite(
        "Generated Hidden Export Extents",
        "parity",
        ROOT / "tests" / "test_v8_codegen_hidden_exports.py",
        timeout_sec=120,
    ),
    "v8_long_kv_offset_codegen": TestSuite(
        "Generated Long-Context KV Offset Width",
        "inference",
        ROOT / "tests" / "test_v8_long_kv_offset_codegen.py",
        timeout_sec=120,
    ),
    "v8_ocria_latin_host_contract": TestSuite(
        "OCRia Latin Hybrid Host Contract (No Model Assets)",
        "inference", ROOT / "tests" / "test_v8_ocria_latin_hybrid.py",
        unittest_targets=("tests.test_v8_ocria_latin_hybrid",),
    ),
    "v8_instella_mla_bf16_phases": TestSuite(
        "Instella MLA BF16 Arithmetic",
        "inference",
        ROOT / "tests" / "test_v8_instella_mla_bf16_phases.py",
        timeout_sec=300, pytest=True,
    ),
    "v8_instella_pointwise_bf16": TestSuite(
        "Instella Pointwise BF16 Boundaries",
        "inference",
        ROOT / "tests" / "test_v8_instella_pointwise_bf16.py",
        timeout_sec=300,
    ),
    "v8_moe_bf16_stage_storage": TestSuite(
        "Routed MoE BF16 Stage Storage",
        "inference",
        ROOT / "tests" / "test_v8_moe_bf16_stage_storage.py",
        timeout_sec=300, pytest=True,
    ),
    "v8_farskip_bf16_stage_storage": TestSuite(
        "FarSkip Shared BF16 Stage Storage",
        "inference",
        ROOT / "tests" / "test_v8_farskip_bf16_stage_storage.py",
        timeout_sec=300,
    ),
    "pytorch_onednn_oracle_contract_bf16": TestSuite(
        "PyTorch/oneDNN Oracle Contract BF16",
        "bf16",
        BF16_DIR / "test_pytorch_onednn_oracle_contract_bf16.py",
    ),
    # Quantization tests
    # NOTE: test_quant_kernels.py and test_q4_k_quantize.py removed - use llamacpp-parity-full
    # for authoritative kernel correctness testing against llama.cpp reference
    "q4k_kernels": TestSuite("Q4_K Kernels", "quant", UNITTEST_DIR / "test_q4k_kernels.py"),
    "q6k_kernels": TestSuite("Q6_K Kernels", "quant", UNITTEST_DIR / "test_q6k_kernels.py"),
    "q4_k_q8_k_matvec": TestSuite("Q4_K x Q8_K MatVec", "quant", UNITTEST_DIR / "test_q4_k_q8_k_matvec.py"),

    # Training/backward tests
    "softmax_backward": TestSuite("Softmax Backward", "training", UNITTEST_DIR / "test_softmax_backward.py"),
    "attention_backward": TestSuite("Attention Backward", "training", UNITTEST_DIR / "test_attention_backward.py"),
    "geglu_native": TestSuite("GeGLU Native Forward and Backward", "training", UNITTEST_DIR / "test_geglu.py", pytest=True),
    "recurrent_silu": TestSuite("Recurrent SiLU Forward and Backward", "training", UNITTEST_DIR / "test_recurrent_silu.py"),
    "recurrent_conv_state_update": TestSuite("Recurrent Conv State Update Forward and Backward", "training", UNITTEST_DIR / "test_recurrent_conv_state_update.py"),
    "recurrent_dt_gate": TestSuite("Recurrent Dt Gate Forward and Backward", "training", UNITTEST_DIR / "test_recurrent_dt_gate.py"),
    "recurrent_norm_gate": TestSuite("Recurrent Norm Gate Forward and Backward", "training", UNITTEST_DIR / "test_recurrent_norm_gate.py"),
    "recurrent_qk_l2_norm": TestSuite("Recurrent QK L2 Norm Forward and Backward", "training", UNITTEST_DIR / "test_recurrent_qk_l2_norm.py"),
    "recurrent_split_conv_qkv": TestSuite("Recurrent Split Conv QKV Forward and Backward", "training", UNITTEST_DIR / "test_recurrent_split_conv_qkv.py"),
    "recurrent_split_qkv": TestSuite("Recurrent Split QKV Forward and Backward", "training", UNITTEST_DIR / "test_recurrent_split_qkv.py"),
    "ssm_conv": TestSuite("SSM Conv Forward and Backward", "training", UNITTEST_DIR / "test_ssm_conv.py"),
    "attn_gate_sigmoid_mul": TestSuite("Attn Gate Sigmoid Mul Forward and Backward", "training", UNITTEST_DIR / "test_attn_gate_sigmoid_mul.py", pytest=True),
    "split_q_gate": TestSuite("Split Q Gate Forward and Backward", "training", UNITTEST_DIR / "test_split_q_gate.py", pytest=True),
    "concurrent_build_stamp": TestSuite(
        "Concurrent Make flag stamp updates", "kernels",
        ROOT / "tests/test_nightly_build_stamp.py", pytest=True,
    ),
    "kernel_oracle_audit": TestSuite(
        "Kernel Oracle Audit Contracts", "kernels",
        ROOT / "tests/test_kernel_oracle_audit.py", pytest=True,
    ),
    "wide_frozen_adjoint": TestSuite(
        "Wide Frozen Projection Input Gradient", "training",
        ROOT / "tests/test_v8_wide_frozen_adjoint.py", pytest=True,
    ),
    "deltanet_grouped_bf16": TestSuite(
        "DeltaNet BF16 Grouped Decode and Prefill", "kernels",
        ROOT / "tests/test_deltanet_pytorch_bf16.py", pytest=True,
    ),
    "deltanet_chunked_bf16": TestSuite(
        "DeltaNet Chunked Prefill and State", "kernels",
        ROOT / "tests/test_v8_deltanet_chunked_bf16.py", pytest=True,
    ),
    "deltanet_backward": TestSuite(
        "DeltaNet Backward", "training", ROOT / "tests/test_deltanet.py",
        perf_pattern=r"deltanet_backward_h16_d128_us=([0-9.]+)", perf_unit="us",
    ),

    # Parity tests
    "pytorch_parity": TestSuite("PyTorch Parity", "parity", UNITTEST_DIR / "test_pytorch_parity.py", timeout_sec=300),
    "qwen3vl_private_corpus_contract": TestSuite(
        "Qwen3-VL Private Corpus Runner Contract",
        "parity",
        ROOT / "tests" / "test_v8_qwen3vl_private_corpus_certification.py",
    ),
    "qwen3vl_encoder_input_contract": TestSuite(
        "Qwen3-VL Encoder Input Contract",
        "parity",
        ROOT / "tests" / "test_v8_numeric_parity_qwen3vl_mmproj.py",
    ),
    "v8_practical_speculation": TestSuite(
        "Practical speculation prompt and comparison contracts", "inference",
        ROOT / "tests" / "test_v8_practical_speculation.py", pytest=True,
    ),
    "v8_vision_mtp_audit": TestSuite(
        "Vision declarations, draft coverage and typed bridge outputs", "inference",
        ROOT / "tests" / "test_v8_vision_mtp_audit.py", pytest=True,
    ),
    "v8_mtp_sources": TestSuite(
        "MTP source contracts and local companion preservation", "inference",
        ROOT / "tests" / "test_mtp_sources.py", pytest=True,
    ),
    "v8_mtp_training": TestSuite(
        "Frozen-target MTP head gradients, export and greedy replay", "training",
        ROOT / "tests" / "test_v8_mtp_training.py", timeout_sec=180, pytest=True,
    ),
    "v8_deepseek_mtp": TestSuite(
        "DeepSeek-V3 grouped routing, YaRN, FP8 import and native greedy replay",
        "parity", ROOT / "tests" / "test_v8_deepseek_mtp.py", pytest=True, timeout_sec=180,
    ),
    "v8_glm_mtp": TestSuite(
        "Generated cached GLM compressed and grouped-query drafts with routed experts",
        "parity", ROOT / "tests" / "test_v8_glm_mtp.py", pytest=True, timeout_sec=480,
    ),
    "v8_mimo_mtp": TestSuite(
        "MiMo generated target and draft against independent causal reference and static replay",
        "parity", ROOT / "tests" / "test_v8_mimo_mtp.py", pytest=True, timeout_sec=150,
    ),
    "v8_mtp_external": TestSuite(
        "Native independent assistant rollback and token ID compatibility",
        "parity", ROOT / "tests" / "test_v8_mtp_external.py", pytest=True, timeout_sec=30,
    ),
    "v8_mtp_decode": TestSuite(
        "Native greedy target and draft replay with forced prefix mismatches",
        "parity", ROOT / "tests" / "test_v8_mtp_decode.py", pytest=True, timeout_sec=30,
    ),
    "v8_nextn_f32_ingress": TestSuite(
        "NextN FP32 normalization, embedding-first join and bias-free projection",
        "parity", ROOT / "tests" / "test_v8_nextn_ingress.py",
        timeout_sec=120, pytest=True,
    ),
    "v8_qwen35_nextn_ingress": TestSuite(
        "Qwen NextN F32, Q8_0, Q4_K and Q5_K drafts and transactional verification",
        "parity",
        ROOT / "tests" / "test_v8_qwen35_nextn.py",
        timeout_sec=300, pytest=True,
    ),
    "v8_qwen35_import_policy": TestSuite(
        "Qwen Hybrid GGUF Import and Stop Policy",
        "inference",
        ROOT / "tests" / "test_v8_qwen35_policy.py",
        timeout_sec=120,
    ),
    "vision_encoder_accuracy_contract": TestSuite(
        "Vision Encoder Accuracy Contract",
        "parity",
        ROOT / "tests" / "test_v8_vision_encoder_accuracy_gate.py",
    ),
    "v8_indra_tiny": TestSuite(
        "Indra Tiny checked tensor providers and optional six-network page parity",
        "inference", ROOT / "tests" / "test_v8_indra_tiny.py", timeout_sec=600, pytest=True,
    ),
    "v8_masked_rgba": TestSuite(
        "Checked Masked RGBA Replacement", "inference",
        ROOT / "tests" / "test_v8_masked_rgba.py", pytest=True,
    ),
    "v8_image_plane_ops_checked": TestSuite(
        "Checked Image Plane Providers",
        "inference", ROOT / "tests" / "test_v8_ocria_generated_detector.py",
        unittest_targets=("tests.test_v8_ocria_generated_detector", "tests.test_v8_ocria_generated_latin",
                          "tests.test_v8_ocria_packed_pointwise", "tests.test_v8_ocria_byte_activations",
                          "tests.test_v8_ocria_detector_hwc"),
    ),
    "v8_pointwise_conv_schedule": TestSuite(
        "Pointwise Conv Geometry and Thread Schedule",
        "kernels", ROOT / "tests" / "test_v8_pointwise_conv_schedule.py",
        unittest_targets=("tests.test_v8_pointwise_conv_schedule",),
    ),
    "v8_first_run": TestSuite(
        "v8 first-run launcher and checkpoint cache",
        "inference", ROOT / "tests" / "test_v8_first_run.py",
        pytest=True, timeout_sec=600,
    ),
    "v8_native_repl": TestSuite(
        "Native v8 REPL Commands and Session Reset",
        "inference",
        ROOT / "tests" / "test_v8_native_bridge_host.py",
        unittest_targets=(
            "tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_native_repl_commands_and_reset_without_python_path",
            "tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_native_bundle_uses_compiled_thinking_mode_and_respects_markers",
        ),
        timeout_sec=180,
    ),
    "vision_encoder_resize_manifest_contract": TestSuite(
        "Vision Encoder Resize Manifest Capacity",
        "parity",
        ROOT / "tests" / "test_v8_native_bridge_host.py",
        unittest_targets=tuple(
            "tests.test_v8_native_bridge_host.V8NativeBridgeHostTests." + name
            for name in (
                "test_bridge_prepare_encoder_runtime_applies_activation_and_geometry_overrides",
                "test_encoder_geometry_does_not_mask_conflicting_source_capacity",
            )
        ),
        timeout_sec=120,
    ),
    "mtmd_capture_layout": TestSuite(
        "MTMD Strided Capture Layout",
        "parity",
        ROOT / "tests" / "test_v8_mtmd_capture_layout.py",
    ),
    "gemma4_vision_resize_contract": TestSuite(
        "Gemma4 Vision Resize Contract",
        "parity",
        ROOT / "tests" / "test_v8_native_bridge_host.py",
        unittest_targets=tuple(
            "tests.test_v8_native_bridge_host.V8NativeBridgeHostTests." + name
            for name in (
                "test_gemma4_geometry_override_uses_pooled_projector_tokens",
                "test_gemma4_bicubic_resize_uses_centered_ceil_padding",
                "test_gemma4_padding_geometry_and_normalization_boundaries",
                "test_gemma4_prebuilt_encoder_rejects_old_resize_policy",
            )
        ),
    ),
    "v8_geglu_quick_contract": TestSuite(
        "v8 GeGLU Quick Numerical and Alias Contract",
        "kernels",
        ROOT / "tests" / "test_v8_geglu_quick.py",
    ),
    "v8_generated_layout_bridges": TestSuite(
        "v8 Generated Layout Bridge Execution",
        "parity",
        ROOT / "tests" / "test_v8_layout_provider_selection.py",
    ),
    "rope_pairwise_layout": TestSuite(
        "RoPE Pairwise Layout (Llama)",
        "parity",
        ROOT / "version" / "v7" / "scripts" / "parity" / "test_check_decode_attention_contract.py",
        explicit_only=True,
        timeout_sec=120,
    ),
}

# Hosted run 52140703194 spent 782s on one passing pytest group alone.
# The dashboard also builds the full map gate without a prior same-run pass.
KERNEL_MAP_TIMEOUT_SEC = 1500

# Make targets to run (non-Python tests)
MAKE_TARGETS = {
    "provider_matrix": {
        "name": "Native provider arithmetic, packing and gradient matrix",
        "category": "kernels",
        "target": "test-provider-matrix",
        "env": {"CK_PROVIDER_BENCH": "1"},
        "timeout_sec": 600,
    },
    "rwkv_world_tokenizer": {
        "name": "RWKV World Native Trie and Capacity",
        "category": "inference",
        "target": "test-rwkv-world-tokenizer",
        "timeout_sec": 180,
    },
    "v8_native_session_ffi": {
        "name": "v8 Native Session/CLI FFI",
        "category": "inference",
        "target": "test-native-session-v8",
        "timeout_sec": 180,
    },
    "server_schema_scaffold": {
        "name": "Server Protocol and Lifecycle",
        "category": "inference",
        "target": "test-server-schema",
        "timeout_sec": 120,
    },
    "v8_audio_contracts": {
        "name": "v8 Audio Circuit/Codegen Contracts",
        "category": "inference",
        "target": "test-audio-v8-contracts",
        "timeout_sec": 180,
    },
    "v8_cohere_asr_v2_generated_long_audio": {
        "name": "Cohere Transcribe 2 Generated Long Audio",
        "category": "inference",
        "target": "test-cohere-asr-v2-generated-long-audio-auto",
        "timeout_sec": 900,
        "redact_output": True,
    },
    "tokenizer_byte_fallback_parity": {
        "name": "Tokenizer Byte/UTF-8 Parity",
        "category": "inference",
        "target": "test-tokenizer-special",
        "timeout_sec": 180,
    },
    "v8_gguf_bytelevel_pretokenizer": {
        "name": "v8 GGUF Byte-Level Pretokenizer Contract",
        "category": "inference",
        "target": "test-v8-gguf-bytelevel-pretokenizer",
        "timeout_sec": 180,
    },
    "litmus": {
        "name": "Litmus Test",
        "category": "parity",
        "target": "litmus",
        "timeout_sec": 180,
    },
    # NOTE: Layer parity disabled - v6.5 uses generated code, not orchestration layer.
    # Use llamacpp-parity-full for quantized kernel validation.
    # "layer_parity": {
    #     "name": "Layer Parity",
    #     "category": "parity",
    #     "target": "layer-parity",
    #     "timeout_sec": 300,
    # },
    # TODO: Re-enable in v7 when training pipeline is updated
    # "smollm_parity": {
    #     "name": "SmolLM Train Parity",
    #     "category": "parity",
    #     "target": "smollm-train-parity",
    #     "timeout_sec": 600,
    # },
    "f32_gemm_llama_production": {
        "name": "FP32 GEMM and bias vs ggml",
        "category": "parity",
        "target": "test-f32-gemm-llama-production",
        "env": {"CK_F32_GEMM_ORACLE_THREADS": "1 16 20 24"},
        "timeout_sec": 300,
    },
    "ssm_conv_llama_production": {
        "name": "SSM convolution arithmetic and ggml classification",
        "category": "parity",
        "target": "test-ssm-conv-llama-production",
        "env": {"CK_SSM_CONV_ORACLE_THREADS": "1 16 20 24"},
        "timeout_sec": 300,
    },
    "geglu_ggml_native": {
        "name": "GeGLU aliases vs ggml",
        "category": "parity",
        "target": "test-geglu-ggml-native",
        "timeout_sec": 300,
    },
    "rmsnorm_llama_production": {
        "name": "RMSNorm and grouped QK wrappers vs llama.cpp",
        "category": "parity",
        "target": "test-rmsnorm-llama-production",
        "env": {"CK_RMSNORM_ORACLE_THREADS": "1 16 20 24"},
        "timeout_sec": 300,
    },
    "deltanet_llama_production": {
        "name": "DeltaNet Production Decode and Prefill vs llama.cpp",
        "category": "parity",
        "target": "test-deltanet-llamacpp-production",
        "timeout_sec": 300,
    },
    "llamacpp_parity": {
        "name": "llama.cpp Full Kernel Parity (Nightly)",
        "category": "parity",
        "target": "llamacpp-parity-nightly",
        "timeout_sec": 1800,
    },
    "llamacpp_xray_callback": {
        "name": "llama.cpp X-Ray Callback Neutrality",
        "category": "parity",
        "target": "test-llamacpp-xray-callback",
        "timeout_sec": 300,
    },
    "flash_attention": {
        "name": "Flash Attention (50K+)",
        "category": "kernels",
        "target": "test-flash-attention",
        "timeout_sec": 1800,
    },
    "v8_f16_gemm_fp32_input": {
        "name": "F16 GEMM llama.cpp Contract (FP32 input)",
        "category": "kernels",
        "target": "test-f16-gemm-llama-contract",
        "timeout_sec": 600,
    },
    "attention_f16_split_kv": {
        "name": "FP16 Prefill/Decode Attention Contracts",
        "category": "kernels",
        "target": "test-attention-f16-split-kv",
        "timeout_sec": 180,
    },
    "q4q6_production_graph_parity": {
        "name": "Q4/Q6 Production Graph Parity",
        "category": "parity",
        "target": "test-q4q6-llama-production-native",
        "timeout_sec": 300,
    },
    "q4k_prefill_sweep": {
        "name": "Q4_K production prefill by prompt length",
        "category": "bench",
        "target": "test-q4k-prefill-sweep",
        "timeout_sec": 300,
    },
    "q4k_q8k_llama_performance": {
        "name": "Q4_K x Q8_K vs llama.cpp Performance",
        "category": "bench",
        "target": "test-q4k-q8k-llama-performance",
        "timeout_sec": 300,
    },
    "qwen36_q6k_m4_performance": {
        "name": "Qwen3.6 Q6_K M4 Prefill Performance",
        "category": "bench",
        "target": "test-qwen36-q6k-m4-performance",
        "timeout_sec": 300,
    },
    "whisper_f16_gemm_performance": {
        "name": "Whisper AVX2 FP16 GEMM Performance",
        "category": "bench",
        "target": "test-whisper-f16-gemm-performance",
        "timeout_sec": 180,
    },
    "numerical_replay_fixture_contract": {
        "name": "Numerical Replay Fixture Contract",
        "category": "parity",
        "target": "test-private-numerical-replay-runner",
        "timeout_sec": 60,
    },
    "v8_dump_alignment": {
        "name": "v8 Stitched Dump Alignment",
        "category": "parity",
        "target": "test-v8-dump-alignment",
        "timeout_sec": 60,
    },
    "threadpool_parity": {
        "name": "Quantized Linear Scalar/Production/Threadpool Parity",
        "category": "parity",
        "target": "test-threadpool-parity",
        "timeout_sec": 300,
    },
    "threadpool_dispatch_contracts": {
        "name": "Threadpool Dispatch and Concurrent Caller Contracts",
        "category": "parity",
        "target": "test-threadpool",
        "timeout_sec": 60,
    },
    "v6_6_contracts": {
        "name": "v6.6 Tooling Contracts (archive)",
        "category": "archive",
        "target": "v6.6-validate-contracts",
        "timeout_sec": 180,
    },
    "v6_6_kernel_map_gate": {
        "name": "v6.6 Kernel Map Gate (archive)",
        "category": "archive",
        "target": "v6.6-kernel-map-gate",
        "timeout_sec": 240,
    },
    "v6_6_model_matrix": {
        "name": "v6.6 Model Matrix (archive)",
        "category": "archive",
        "target": "v6.6-validate-matrix-nightly",
        "timeout_sec": 2400,
    },
    "v8_kernel_parity_train": {
        "name": "v8 Backprop Kernel Parity",
        "category": "training",
        "target": "v8-kernel-parity-train",
        "timeout_sec": 1800,
    },
    "v8_visualizer_health": {
        "name": "v8 Visualizer Health",
        "category": "inference",
        "target": "v8-visualizer-health",
        "timeout_sec": 300,
    },
    "v7_kernel_map_contracts": {
        "name": "v7 Kernel Map Contracts",
        "category": "archive",
        "target": "v7-kernel-map-contracts",
        "timeout_sec": 600,
    },
    "v7_training_family_regression_full": {
        "name": "v7 Training Family Regression (full)",
        "category": "archive",
        "target": "v7-regression-training-full",
        "timeout_sec": 10800,
    },
    "v8_training_certification_fp32": {
        "name": "v8 FP32 Generated Training Certification",
        "category": "training",
        "target": "v8-training-certify-fp32",
        "timeout_sec": 1800,
    },
    "v8_training_workflow_fp32": {
        "name": "v8 FP32 Training-to-Inference Workflow",
        "category": "training",
        "target": "v8-training-workflow-fp32",
        "timeout_sec": 2400,
    },
    "v8_training_matrix_gqa": {
        "name": "v8 FP32 BPE/GQA Training Matrix",
        "category": "training",
        "target": "v8-training-matrix-nightly",
        "timeout_sec": 1500,
    },
    "v8_training_composition_gqa": {
        "name": "v8 FP32 Authored Two-Layer GQA Composition",
        "category": "training",
        "target": "v8-training-composition-nightly",
        "timeout_sec": 1500,
    },
    "v7_backprop_long_epoch_nightly": {
        "name": "v7 Backprop Long-Epoch Drift",
        "category": "archive",
        "target": "v7-backprop-long-epoch-nightly",
        "timeout_sec": 2400,
    },
    "v7_kernel_parity_train": {
        "name": "v7 Backprop Kernel Parity",
        "category": "archive",
        "target": "v7-kernel-parity-train",
        "timeout_sec": 1800,
    },
    "v7_ir_visualizer_e2e": {
        "name": "v7 IR Visualizer E2E (nightly)",
        "category": "archive",
        "target": "v7-ir-visualizer-e2e-nightly",
        "timeout_sec": 5400,
    },
    "v7_visualizer_health": {
        "name": "v7 Visualizer Health (L1+L2)",
        "category": "archive",
        "target": "v7-visualizer-health",
        "timeout_sec": 60,
    },
    "v7_visualizer_generated_e2e": {
        "name": "v7 Visualizer Generated E2E (L3)",
        "category": "archive",
        "target": "v7-visualizer-generated-e2e",
        "timeout_sec": 600,
    },
    "v7_core_stabilization_nightly": {
        "name": "v7 Core Stabilization Matrix",
        "category": "archive",
        "target": "v7-stabilization-nightly",
        "timeout_sec": 7200,
    },
    "v8_validate_contracts": {
        "name": "v8 Inference Runtime Contracts",
        "category": "inference",
        "target": "v8-validate-contracts",
        "timeout_sec": 600,
    },
    "v8_kernel_map_contracts": {
        "name": "v8 Kernel Map Contracts",
        "category": "inference",
        "target": "v8-kernel-map-contracts",
        "timeout_sec": KERNEL_MAP_TIMEOUT_SEC,
        "env": {"PYTEST_ADDOPTS": "--durations=10 -vv"},
    },
    "v8_model_memory_plans": {
        "name": "v8 Model Memory Plan Matrix",
        "category": "inference",
        "target": "v8-model-memory-plans-nightly",
        "timeout_sec": 21600,
    },
    "v8_numerical_contracts": {
        "name": "v8 Numerical Kernel Contracts",
        "category": "parity",
        "target": "test-numerical-contracts",
        "timeout_sec": 300,
    },
    "v8_cohere_laguna_contracts": {
        "name": "Cohere/Laguna Compiler/Circuit Contracts",
        "category": "inference",
        "target": "test-v8-cohere-laguna-contracts",
        "timeout_sec": 300,
    },
    "v8_artifact_compile_matrix": {
        "name": "v8 Real-Manifest Lowering/Compile Matrix",
        "category": "inference",
        "target": "test-v8-artifact-compile-matrix",
        "timeout_sec": 300,
    },
    "v8_muse_glimmer_contracts": {
        "name": "Muse-Glimmer Text Compiler/Kernel Contracts",
        "category": "parity",
        "target": "test-v8-muse-glimmer-contracts",
        "timeout_sec": 300,
    },
    "v8_capability_cases": {
        "name": "v8 Capability Case Coverage",
        "category": "inference",
        "target": "test-v8-capability-cases",
        "timeout_sec": 120,
        "status_artifact": "build/v8/capability-case-audit.json",
    },
    "v8_dense_vision_contracts": {
        "name": "v8 Dense Chat and Generated Image Encoder Contracts",
        "category": "inference",
        "target": "test-v8-dense-vision-contracts",
        # Two full Pixtral inputs and a Phi crop on provisioned CPU workers.
        "timeout_sec": 1800,
    },
    "v8_qwen38_dense_contracts": {
        "name": "Qwen3.6/3.8 Dense Metadata and Chat Contracts",
        "category": "inference",
        "target": "test-v8-qwen38-dense-contracts",
        "timeout_sec": 300,
    },
    "v8_multimodal_ocr_contracts": {
        "name": "Multimodal OCR Generated-Execution Evidence Contracts",
        "category": "inference",
        "target": "test-v8-multimodal-ocr-contracts",
        "timeout_sec": 120,
    },
    "v8_routed_moe_contracts": {
        "name": "Qwen3.5 Routed-MoE Storage and Execution Contracts",
        "category": "parity",
        "target": "test-v8-routed-moe-contracts",
        "timeout_sec": 300,
    },
    "v8_qwen38_flash_contracts": {
        "name": "Qwen3.8 Flash Circuit and Numerical Providers",
        "category": "parity",
        "target": "test-v8-qwen38-flash-contracts",
        "timeout_sec": 600,
    },
    "v8_command_a_plus_nvfp4": {
        "name": "Command A+ Native NVFP4 / X-ray Contracts",
        "category": "parity",
        "target": "test-v8-command-a-plus-nvfp4",
        "timeout_sec": 300,
    },
    "v8_xray_contracts": {
        "name": "v8 Numerical X-ray Contracts",
        "category": "bf16",
        "target": "test-bf16-xray",
        "timeout_sec": 300,
    },
    "v8_xray_validator_selftest": {
        "name": "v8 X-ray Injected-Fault Validator",
        "category": "bf16",
        "target": "test-xray-validator-selftest",
        "timeout_sec": 120,
    },
    "v8_bf16_pytorch_onednn_oracle": {
        "name": "BF16 PyTorch/oneDNN Production-Shape Oracle",
        "category": "bf16",
        "target": "test-bf16-pytorch-onednn-oracle-auto",
        "timeout_sec": 1800,
    },
    "qwen3vl_bf16_kernel_oracles": {
        "name": "Qwen3-VL BF16 Generated Kernel Oracle Matrix",
        "category": "bf16",
        "target": "test-qwen3vl-bf16-kernel-oracles",
        "timeout_sec": 1800,
    },
    "qwen3vl_bf16_private_corpus_parity": {
        "name": "Qwen3-VL BF16 Private 40-Image E2E Parity",
        "category": "bf16",
        "target": "test-qwen3vl-bf16-private-corpus-parity-auto",
        "timeout_sec": 21600,
        "redact_output": True,
    },
    "v8_host_ownership": {
        "name": "v8 Python Host Ownership and Explicit Kernel References",
        "category": "inference",
        "target": "test-v8-host-ownership",
        "timeout_sec": 120,
    },
    "v8_reverse_native": {
        "name": "v8 Reverse DSL and Python-Free Component Replay",
        "category": "inference",
        "target": "test-v8-reverse-native",
        "timeout_sec": 300,
    },
    "v8_dsl_policy": {
        "name": "v8 DSL Zero-Hardcoding Policy",
        "category": "inference",
        "target": "test-v8-dsl-policy",
        "timeout_sec": 300,
    },
    "source_integrity": {
        "name": "Repository Source Integrity",
        "category": "inference",
        "target": "test-source-integrity",
        "timeout_sec": 120,
    },
    "v8_template_circuit_audit": {
        "name": "v8 Template Circuit/Dataflow Audit",
        "category": "inference",
        "target": "test-v8-template-circuit-audit",
        "timeout_sec": 300,
    },
    "v8_architecture_contracts": {
        "name": "Architecture Contract Dashboard",
        "category": "inference",
        "target": "test-architecture-contracts",
        "reuse_passed": ("v8-kernel-map-contracts",),
        "timeout_sec": KERNEL_MAP_TIMEOUT_SEC,
    },
    "v8_regression_fast": {
        "name": "v8 Inference Regression (fast)",
        "category": "inference",
        "target": "v8-regression-fast",
        "timeout_sec": 5400,
    },
    "v8_vision_visualizer_artifacts": {
        "name": "v8 Vision Visualizer Artifacts",
        "category": "inference",
        "target": "v8-visualizer-vision-artifacts",
        "timeout_sec": 120,
    },
    "v8_vision_kernel_parity": {
        "name": "v8 Vision Kernel Parity",
        "category": "kernels",
        "target": "test-v8-vision-kernels",
        "timeout_sec": 300,
    },
    "qwen3vl_template_contracts": {
        "name": "Qwen3-VL Circuit/Codegen Contracts",
        "category": "inference",
        "target": "test-v8-qwen3vl",
        "timeout_sec": 600,
    },
    "qwen3vl_methodical_layer_parity": {
        "name": "Qwen3-VL Methodical Layer Parity",
        "category": "parity",
        "target": "test-qwen3vl-methodical-parity",
        "timeout_sec": 1200,
    },
    "qwen3vl_private_corpus_parity": {
        "name": "Qwen3-VL Private 40-Image E2E Parity",
        "category": "parity",
        "target": "test-qwen3vl-private-corpus-parity-auto",
        "timeout_sec": 21600,
        "redact_output": True,
        "env": {"QWEN3VL_PRIVATE_CORPUS_PRETTY": "0"},
    },
    "qwen36vl_private_corpus_parity": {
        "name": "Qwen3.6-VL Private 40-Image E2E Parity",
        "category": "parity",
        "target": "test-qwen36vl-private-corpus-parity-auto",
        "timeout_sec": 21600,
        "redact_output": True,
        "env": {"QWEN36VL_PRIVATE_CORPUS_PRETTY": "0"},
    },
    "gemma4_private_corpus_parity": {
        "name": "Gemma4 Private 40-Image First-Token Parity",
        "category": "parity",
        "target": "test-gemma4-private-corpus-parity-auto",
        "timeout_sec": 21600,
        "redact_output": True,
        "env": {"GEMMA4_PRIVATE_CORPUS_PRETTY": "0"},
    },
    "v8_qwen3vl_vision_smoke": {
        "name": "v8 Qwen3-VL Vision Smoke",
        "category": "inference",
        "target": "test-v8-qwen3vl-e2e-smoke",
        "timeout_sec": 5400,
    },
    "v8_vision_encoder_accuracy": {
        "name": "v8 Qwen3-VL Q8 Encoder Accuracy (llama.cpp artifact gate)",
        "category": "parity",
        "target": "vision-encoder-full",
        "timeout_sec": 21600,
        "status_artifact": "build/vision_encoder_accuracy/summary.json",
        "status_phase": "q8_mmproj_llamacpp",
    },
    "v8_gemma4_vision_smoke": {
        "name": "v8 Gemma4 Vision Smoke",
        "category": "inference",
        "target": "test-v8-gemma4-vision-smoke",
        "timeout_sec": 5400,
    },
    "v8_model_certification": {
        "name": "v8 rotating checkpoint capability checks",
        "category": "inference",
        "target": "nightly-v8-models",
        "timeout_sec": 7200,
        "status_artifact": "build/v8_model_certification/summary.json",
    },
    "v8_decoder_matrix_quick": {
        "name": "v8 Decoder Matrix (quick)",
        "category": "inference",
        "target": "test-v8-decoder-matrix-quick",
        "timeout_sec": 3600,
    },
    "v8_gemma4_highmem": {
        "name": "v8 Gemma4 High-Memory Certification",
        "category": "inference",
        "target": "test-v8-gemma4-highmem",
        "timeout_sec": 21600,
        "status_artifact": "build/v8_gemma4_certification/summary.json",
        "sweep_storage": {
            "required_gb": 20,
            "model_env": "V8_GEMMA4_MODEL",
        },
    },
    "v8_nemotron9_highmem": {
        "name": "v8 Nemotron Nano 9B High-Memory Smoke",
        "category": "inference",
        "target": "test-v8-nemotron9-highmem",
        "timeout_sec": 7200,
    },
    "v8_glm4_highmem": {
        "name": "v8 GLM-4 9B High-Memory Smoke",
        "category": "inference",
        "target": "test-v8-glm4-highmem",
        "timeout_sec": 7200,
        "sweep_storage": {
            "required_gb": 24,
            "model_env": "V8_GLM4_MODEL",
        },
    },
    "v8_kimi_highmem": {
        "name": "v8 Kimi High-Memory Smoke",
        "category": "inference",
        "target": "test-v8-kimi-highmem",
        "timeout_sec": 7200,
        "sweep_storage": {
            "required_gb": 48,
            "model_env": "V8_KIMI_MODEL",
            "skip_when_model_unset": True,
        },
    },
    "v8_qwen36_highmem": {
        "name": "v8 Qwen3.6-27B High-Memory Coherent-Answer Smoke",
        "category": "inference",
        "target": "test-v8-qwen36-highmem",
        "timeout_sec": 7200,
        "sweep_storage": {
            "required_gb": 45,
            "model_env": "V8_QWEN36_MODEL",
            "skip_when_model_unset": True,
        },
    },
    "v8_xeon_decoder_family_sweep": {
        "name": "v8 Xeon Qwen2/Qwen3/Qwen3.5 Decoder-Family Sweep",
        "category": "inference",
        "target": "test-v8-xeon-decoder-family-sweep",
        "timeout_sec": 7200,
        "profile_only": "xeon-e2e",
    },
    "v8_xeon_family_contracts": {
        "name": "v8 Xeon Family Compiler/Circuit Contracts",
        "category": "inference",
        "target": "test-v8-xeon-family-contracts",
        "timeout_sec": 1800,
    },
    "v8_serve_localhost_e2e": {
        "name": "v8 Serve Localhost E2E (Qwen3-0.6B)",
        "category": "inference",
        "target": "test-v8-serve-localhost-e2e",
        "timeout_sec": 600,
    },
    "v8_serve_native_jinja": {
        "name": "v8 Serve Native Qwen Jinja Tool Contract",
        "category": "inference",
        "target": "test-v8-serve-native-jinja",
        "timeout_sec": 60,
    },
}

# Keep narrow replays out of default nightly and category runs. Their parent
# targets remain scheduled, including hardware-dependent Make recipes.
MAP_SUITE_KEYS = set()
for _file in MAP_PYTEST + MAP_SCRIPTS:
    _key = "map_" + Path(_file).stem
    if _key in TEST_SUITES:
        raise ValueError(f"duplicate kernel map suite: {_key}")
    TEST_SUITES[_key] = TestSuite(
        Path(_file).stem, "kernels", ROOT / _file,
        timeout_sec=360, pytest=_file in MAP_PYTEST, explicit_only=True,
    )
    MAP_SUITE_KEYS.add(_key)

for _target in sorted(set(MAP_MAKE.values())):
    if not any(info["target"] == _target for info in MAKE_TARGETS.values()):
        MAKE_TARGETS["map_" + _target.replace("-", "_")] = {
            "target": _target, "name": _target, "category": "kernels",
            "profile_only": "kernel-map-tests", "timeout_sec": 600,
        }


# Benchmark targets with perf extraction
BENCH_TARGETS = {
    "bench_gemm": {
        "name": "GEMM Benchmark (CK Native)",
        "category": "bench",
        "target": "bench_gemm",
        "timeout_sec": 300,
        "perf_pattern": r"(?m)^CK Native: +([0-9.]+) +GFLOPS",
        "perf_unit": "GFLOPS",
    },
    "q4k_dispatch_matrix": {
        "name": "Q4_K Dispatch Matrix",
        "category": "bench",
        "target": "bench-q4k-dispatch-matrix-quick",
        "timeout_sec": 300,
        "perf_pattern": r"(?m)^CKE_Q4K shape=qwen35_down M=32 N=896 K=4864 packed_n_speedup=([0-9.eE+-]+)$",
        "perf_unit": "packed-N speedup",
    },
    "q8_0_fp32_gemm": {
        "name": "Q8_0 FP32 GEMM",
        "category": "bench",
        "target": "bench-q8-0-fp32-gemm-quick",
        "timeout_sec": 300,
        "perf_pattern": r"speedup\s+(\d+\.?\d*)x",
        "perf_unit": "speedup",
    },
    "q4k_gateup_x16_chunk4": {
        "name": "Q4_K Gate/Up x16 Chunk4",
        "category": "bench",
        "target": "bench-q4k-gateup-swiglu-x16-chunk4-quick",
        "timeout_sec": 300,
        "perf_pattern": r"speedup_x16\s+(\d+\.?\d*)x",
        "perf_unit": "speedup",
    },
}

# Quick subset for fast validation
QUICK_TESTS = [
    "gemm", "relu", "relu2", "nemotron_router", "moe_relu2_expert", "mamba2_reference", "gemma4_assistant", "softmax", "rmsnorm", "attention", "attention_sliding",
    "deltanet_backward", "rwkv7_reference", "v8_generated_layout_bridges",
    "relu_bf16", "rmsnorm_bf16",
    "q4k_kernels", "idle_nightly_coordinator",
    "tts_kokoro_shape_bounds", "tts_istft_oracle", "tts_duration_expand_oracle",
    "tts_duration_expand_token_major_oracle",
    "tts_text_embedding_oracle",
    "tts_text_embedding_generated",
    "tts_lstm_scan_oracle",
    "tts_adaptive_layer_norm_oracle", "tts_adaptive_layer_norm_live",
    "tts_kokoro_bump_export", "tts_kokoro_bump_export_live",
    "tts_kokoro_checkpoint_manifest", "tts_kokoro_checkpoint_live",
    "tts_runtime_extent", "tts_runtime_extent_contract", "tts_checked_call_codegen",
    "tts_runtime_extent_lowering",
]

NIGHTLY_PROFILES = {
    "model-certification": ["v8_model_certification"],
    "legacy-v7": [key for key in MAKE_TARGETS if key.startswith("v7_")],
    "demo-readiness": [
        "v8_validate_contracts",
        "v8_kernel_map_contracts",
        "v8_model_memory_plans",
        "v8_numerical_contracts",
        "v8_cohere_laguna_contracts",
        "v8_artifact_compile_matrix",
        "v8_muse_glimmer_contracts",
        "v8_dense_vision_contracts",
        "v8_qwen38_dense_contracts",
        "v8_qwen38_flash_contracts",
        "v8_multimodal_ocr_contracts",
        "v8_command_a_plus_nvfp4",
        "v8_host_ownership",
        "v8_reverse_native",
        "v8_dsl_policy",
        "v8_template_circuit_audit",
        "v8_architecture_contracts",
        "llamacpp_parity",
        "llamacpp_xray_callback",
        "q4q6_production_graph_parity",
        "threadpool_parity",
        "threadpool_dispatch_contracts",
        "v8_regression_fast",
        "v8_audio_contracts",
        "v8_xeon_family_contracts",
        "qwen3vl_template_contracts",
        "qwen3vl_methodical_layer_parity",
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
    ],
    "xeon-e2e": [
        "v8_xeon_family_contracts",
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
    ],
    "gemma4-e2e": [
        "gemma4_private_corpus_parity",
        "v8_gemma4_highmem",
    ],
}

NIGHTLY_PROFILE_TESTS = {
    "legacy-v7": ["rope_pairwise_layout"],
    "demo-readiness": [
        "v8_instella_moe_circuit_contracts",
        "qwen3vl_private_corpus_contract",
    ],
}


def bind_registered_unittest_targets() -> None:
    """Use standard unittest entry points for mapped test modules, once per suite."""
    mapped = set()
    for path in (ROOT / "version/v8/kernel_maps").glob("*.json"):
        payload = json.loads(path.read_text())
        if isinstance(payload, dict):
            mapped.update(payload.get("tests", {}).get("unit", []))
    for suite in TEST_SUITES.values():
        relative = suite.test_file.relative_to(ROOT).as_posix()
        if suite.unittest_targets or relative not in mapped or not relative.startswith("tests/"):
            continue
        tree = ast.parse(suite.test_file.read_text())
        if any(isinstance(node, ast.ClassDef) and any(
                isinstance(base, ast.Attribute) and base.attr == "TestCase" for base in node.bases)
                for node in tree.body):
            suite.unittest_targets = (relative[:-3].replace("/", "."),)


bind_registered_unittest_targets()


def parse_unittest_cases(stderr: str) -> list[SubTestResult]:
    cases = []
    for match in re.finditer(r"^(?:test\w+|setUpClass|setUpModule) \(([^)]+)\) \.\.\. (ok|FAIL|ERROR|skipped .+)$", stderr, re.MULTILINE):
        identity, outcome = match.groups()
        status = "pass" if outcome == "ok" else "not_tested" if outcome.startswith("skipped") else "fail"
        cases.append(SubTestResult(name=identity, case_id=identity, status=status,
                                   evidence_kind="test_execution", metadata={"outcome": outcome}))
    # Native libraries and warnings can write between the verbose case header
    # and "ok". A successful single-test summary identifies the sole named case.
    if not cases and re.search(r"^Ran 1 test in [^\n]+\n\s*OK\s*\Z", stderr, re.MULTILINE):
        headers = re.findall(r"^test\w+ \(([^)]+)\) \.\.\. ", stderr, re.MULTILINE)
        if len(headers) == 1 and re.search(r"^ok$", stderr, re.MULTILINE):
            cases.append(SubTestResult(name=headers[0], case_id=headers[0], status="pass",
                                       evidence_kind="test_execution", metadata={"outcome": "ok"}))
    return cases


def parse_pytest_cases(stdout: str) -> list[SubTestResult]:
    cases = []
    for match in re.finditer(
        r"^([^\n]+\.py::[^\n]+?)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)(?:\s+|$)",
        stdout,
        re.MULTILINE,
    ):
        identity, outcome = match.groups()
        status = "pass" if outcome == "PASSED" else "fail" if outcome in {"FAILED", "ERROR"} else "not_tested"
        cases.append(SubTestResult(name=identity, case_id=identity, status=status,
                                   evidence_kind="test_execution", metadata={"outcome": outcome}))
    return cases


def github_coverage_gaps(report: dict) -> tuple[dict, list]:
    """Match hosted gaps to exact, locally registered Python suites or Make invocations."""
    identity = report.get("run_identity", {})
    if not (re.fullmatch(r"[0-9a-f]{40}", str(identity.get("repository_commit", "")))
            and str(identity.get("github_run_id", "")).isdigit()
            and isinstance(report.get("results"), list) and report["results"]):
        raise ValueError("expected a nightly results report with GitHub run and commit identity")
    registered = {("python", key, tuple(suite.unittest_targets)): key for key, suite in TEST_SUITES.items()}
    registered.update({("make", spec["target"], tuple(map(str, spec.get("args", [])))): key
                       for key, spec in MAKE_TARGETS.items() if not spec.get("sweep_storage")})
    gaps = {}
    unselected = []
    for row in report["results"]:
        cases = [case for case in row.get("sub_tests", []) if case.get("status") == "not_tested"
                 and case.get("evidence_kind") == "test_execution"]
        if row.get("status") != "skip" and not (row.get("status") == "pass" and cases):
            continue
        key = registered.get((row.get("execution_kind"), row.get("execution_id"),
                              tuple(row.get("execution_args", []))))
        if key is None:
            unselected.append({"id": row.get("execution_id"), "kind": row.get("execution_kind"),
                               "args": row.get("execution_args", []), "reason": row.get("error_msg", "")})
            continue
        if key in gaps:
            raise ValueError(f"ambiguous source report for {key}")
        gaps[key] = {"kind": row["execution_kind"], "suite_status": row["status"],
                     "case_ids": [case["case_id"] for case in cases],
                     "reason": row.get("error_msg", ""),
                     "case_outcomes": {case["case_id"]: case.get("metadata", {}).get("outcome", "")
                                       for case in cases}}
    return gaps, unselected


def check_replayed_cases(result: TestResult, expected: list[str]) -> None:
    if result.status != "pass":
        return
    passed = {case.case_id for case in result.sub_tests
              if case.evidence_kind == "test_execution" and case.status == "pass"}
    missing = sorted(set(expected) - passed)
    if missing:
        result.status = "skip"
        result.error_msg = "Hosted skipped cases without a local PASS: " + ", ".join(missing)


def select_reviewed_oracles(contracts: dict) -> tuple[list[str], list[str]]:
    """Schedule each registered suite or native target once for the oracle audit."""
    if not isinstance(contracts, dict) or not contracts:
        raise ValueError("empty oracle inventory")
    suites, targets = {}, {}
    for provider, contract in contracts.items():
        if not isinstance(contract, dict) or ("python" in contract) == ("make" in contract):
            raise ValueError(f"{provider}: expected one oracle route")
        if "python" in contract:
            key = contract["python"]
            if not isinstance(key, str) or key not in TEST_SUITES:
                raise ValueError(f"{provider}: unknown Python suite {key}")
            suites[key] = None
        else:
            target = contract["make"]
            matches = [key for key, spec in MAKE_TARGETS.items() if spec["target"] == target]
            if len(matches) != 1:
                raise ValueError(f"{provider}: unknown or ambiguous Make target {target}")
            targets[matches[0]] = None
    return list(suites), list(targets)


def select_kernel_map_tests(map_paths: list[str]) -> tuple[list[str], list[str]]:
    """Run declared unit files and reviewed routes without evaluating map commands."""
    inventory = json.loads((ROOT / "version/v8/testing/kernel_oracles.json").read_bytes())
    registered = {}
    for key, suite in TEST_SUITES.items():
        if not suite.explicit_only or key in MAP_SUITE_KEYS:
            registered.setdefault(suite.test_file.resolve(), []).append(key)
    selected, native = {}, {}
    for name in map_paths:
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError(f"map outside repository: {name}")
        payload = json.loads(path.read_text())
        provider = payload.get("id")
        tests = payload.get("tests", {})
        files = [entry.split("::", 1)[0] for entry in tests.get("unit", [])]
        if not files:
            for case in tests.get("parity", []):
                if isinstance(case, dict):
                    files.extend(re.findall(r"(?:tests|unittest)/[\w/.-]+\.py\b", case.get("command", "")))
        contracts = {provider: inventory[provider]} if provider in inventory else {}
        suites = []
        for file in files:
            if file in MAP_MAKE:
                contracts[file] = {"make": MAP_MAKE[file]}
            elif file.endswith(".py"):
                matches = registered.get((ROOT / file).resolve())
                if not matches:
                    raise ValueError(f"map test missing nightly registration: {file}")
                suites.extend(matches)
        if contracts:
            reviewed, targets = select_reviewed_oracles(contracts)
            suites.extend(reviewed)
            native.update(dict.fromkeys(targets))
        if not (suites or contracts):
            raise ValueError(f"{name}: no executable suites or targets")
        selected.update(dict.fromkeys(suites))
    return list(selected), list(native)


def _select_make_targets(*, category: Optional[str] = None) -> list[str]:
    """Select ordinary nightly targets, excluding named artifact profiles."""
    return [
        key
        for key, value in MAKE_TARGETS.items()
        if (category is None or value["category"] == category)
        and (category is not None or value["category"] != "archive")
        and not value.get("profile_only")
    ]


MAKE_TARGET_FAILURE_ARTIFACTS = {
    "v6.6-validate-matrix-nightly": ROOT / "version" / "legacy" / "v6.6" / "tools" / "model_matrix_report_latest.json",
    "v7-kernel-map-contracts": ROOT / "version" / "v7" / ".cache" / "reports" / "kernel_map_validation_latest.json",
    "v7-regression-training-full": ROOT / "version" / "v7" / ".cache" / "reports" / "backprop_family_matrix" / "full" / "v7_backprop_family_matrix_latest.json",
    "v8-training-certify-fp32": ROOT / "version" / "v8" / ".cache" / "reports" / "training_certification_latest.json",
    "v8-training-workflow-fp32": ROOT / "version" / "v8" / ".cache" / "reports" / "training_workflow_latest.json",
    "v8-training-matrix-nightly": ROOT / "version" / "v8" / ".cache" / "reports" / "training_matrix_latest.json",
    "v8-training-composition-nightly": ROOT / "version" / "v8" / ".cache" / "reports" / "training_composition_latest.json",
    "v7-ir-visualizer-e2e-nightly": ROOT / "version" / "v7" / ".cache" / "reports" / "ir_visualizer_e2e_latest.json",
    "v7-visualizer-health": ROOT / "version" / "v7" / ".cache" / "reports" / "visualizer_health_latest.json",
    "v7-visualizer-generated-e2e": ROOT / "version" / "v7" / ".cache" / "reports" / "visualizer_generated_e2e_latest.json",
    "v7-stabilization-nightly": ROOT / "version" / "v7" / ".cache" / "reports" / "training_stabilization_scorecard_latest.json",
    "test-architecture-contracts": ROOT / "version" / "v8" / ".cache" / "reports" / "architecture_contracts_latest.json",
    "v8-kernel-map-contracts": ROOT / "version" / "v8" / ".cache" / "reports" / "kernel_interface_audit_latest.json",
    "v8-model-memory-plans-nightly": ROOT / "version" / "v8" / ".cache" / "reports" / "model_memory_plans_latest.json",
    "v8-visualizer-vision-artifacts": ROOT / "version" / "v8" / ".cache" / "reports" / "vision_visualizer_latest.json",
    "vision-encoder-full": ROOT / "build" / "vision_encoder_accuracy" / "summary.json",
}


def _load_json_if_fresh(path: Path, *, start_ts: float) -> Optional[dict]:
    try:
        if not path.exists():
            return None
        # Ignore stale artifacts from a previous run.
        if path.stat().st_mtime < (start_ts - 5.0):
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _summarize_make_failure_artifact(target: str, *, start_ts: float) -> str:
    path = MAKE_TARGET_FAILURE_ARTIFACTS.get(target)
    if path is None:
        return ""
    payload = _load_json_if_fresh(path, start_ts=start_ts)
    if payload is None:
        return ""

    prefix = f"artifact={path}"
    if target == "v6.6-validate-matrix-nightly":
        rows = payload.get("rows")
        if not isinstance(rows, list):
            return prefix
        failing = [r for r in rows if isinstance(r, dict) and r.get("overall") != "PASS"]
        if not failing:
            summary = payload.get("summary")
            return f"{prefix}; summary={summary}"
        details = []
        for row in failing[:3]:
            details.append(
                f"{row.get('model')}:{row.get('overall')}:{row.get('note')}"
            )
        if len(failing) > 3:
            details.append(f"+{len(failing) - 3} more")
        return f"{prefix}; failing_rows={' | '.join(details)}"

    if target == "v7-kernel-map-contracts":
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        warnings = payload.get("warnings") if isinstance(payload.get("warnings"), list) else []
        parts = [
            f"summary=status:{summary.get('status')} passed:{summary.get('passed')}/{summary.get('kernel_maps')} failed:{summary.get('failed')} warnings:{summary.get('warnings')}"
        ]
        if warnings:
            parts.append("warning_sample=" + " | ".join(str(item) for item in warnings[:2]))
        return f"{prefix}; {'; '.join(parts)}"

    if target == "v8-kernel-map-contracts":
        counts = payload.get("counts") if isinstance(payload.get("counts"), dict) else {}
        selection = payload.get("selection") if isinstance(payload.get("selection"), dict) else {}
        allocation_path = (
            ROOT
            / "version"
            / "v8"
            / ".cache"
            / "reports"
            / "kernel_allocation_audit_latest.json"
        )
        allocation = _load_json_if_fresh(allocation_path, start_ts=start_ts) or {}
        allocation_counts = (
            allocation.get("counts")
            if isinstance(allocation.get("counts"), dict)
            else {}
        )
        allocation_warnings = (
            allocation.get("warnings")
            if isinstance(allocation.get("warnings"), list)
            else []
        )
        # Migration burn-down: hardened/ABI/selection-managed maps rise, contract
        # debt and legacy resolver conditionals fall. The ratchet enforces
        # monotonicity; this line makes the movement visible in nightly output.
        return (
            f"{prefix}; hardened={counts.get('interface_hardened_maps')} "
            f"interface_abi={counts.get('interface_abi_crossvalidated_maps')} "
            f"contract_pending={counts.get('contract_pending_maps')} "
            f"selection_managed={counts.get('selection_managed_maps')} "
            f"map_abi={counts.get('map_owned_call_abi')} "
            f"legacy_if={selection.get('legacy_selection_if_statements')} "
            f"op_if={selection.get('operation_specific_if_statements')} "
            f"kernel_allocs={allocation_counts.get('production_allocation_calls')} "
            f"kernel_frees={allocation_counts.get('free_calls')} "
            f"mapped_allocators={allocation_counts.get('mapped_allocating_providers')} "
            f"allocation_warnings={len(allocation_warnings)}"
        )

    if target == "v8-model-memory-plans-nightly":
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        rows = payload.get("rows") if isinstance(payload.get("rows"), list) else []
        failures = [
            row for row in rows
            if isinstance(row, dict) and row.get("status") == "FAIL"
        ]
        detail = " | ".join(
            f"{row.get('model_id')}@{row.get('context_len')}:{row.get('reason')}"
            for row in failures[:3]
        )
        return (
            f"{prefix}; status={summary.get('status')} pass={summary.get('passed')} "
            f"fail={summary.get('failed')} skip={summary.get('skipped')} "
            f"writes={summary.get('extent_validated_writes')}/"
            f"{summary.get('writable_operations')}"
            + (f"; failures={detail}" if detail else "")
        )

    if target == "v7-regression-training-full":
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        rows = payload.get("results") if isinstance(payload.get("results"), list) else []
        failing = [row for row in rows if isinstance(row, dict) and not bool(row.get("passed", False))]
        parts = [
            f"summary=passed:{summary.get('passed')} families:{summary.get('passed_families')}/{summary.get('total_families')}"
        ]
        if failing:
            details = []
            for row in failing[:4]:
                failed_stage_ids = []
                row_summary = row.get("summary")
                if isinstance(row_summary, dict):
                    failed_stage_ids = list(row_summary.get("failed_stage_ids") or [])
                detail = ",".join(str(stage) for stage in failed_stage_ids[:4]) or f"rc={row.get('rc')}"
                details.append(f"{row.get('family')}:{detail}")
            if len(failing) > 4:
                details.append(f"+{len(failing) - 4} more")
            parts.append("family_fail=" + " | ".join(details))
        return f"{prefix}; {'; '.join(parts)}"

    if target == "v8-training-certify-fp32":
        checks = payload.get("checks") if isinstance(payload.get("checks"), dict) else {}
        controls = payload.get("negative_controls") if isinstance(payload.get("negative_controls"), dict) else {}
        failed_checks = [name for name, row in checks.items() if isinstance(row, dict) and not row.get("passed", False)]
        failed_controls = [name for name, row in controls.items() if isinstance(row, dict) and not row.get("passed", False)]
        failures = payload.get("failures") if isinstance(payload.get("failures"), list) else []
        return (
            f"{prefix}; status={payload.get('status')} "
            f"failed_checks={','.join(failed_checks) or '-'} "
            f"failed_controls={','.join(failed_controls) or '-'} "
            f"failures={' | '.join(str(item) for item in failures[:3]) or '-'}"
        )

    if target == "v8-training-workflow-fp32":
        checks = payload.get("checks") if isinstance(payload.get("checks"), dict) else {}
        failed_checks = [name for name, row in checks.items() if isinstance(row, dict) and not row.get("passed", False)]
        return (
            f"{prefix}; status={payload.get('status')} "
            f"failed_checks={','.join(failed_checks) or '-'} "
            f"failures={' | '.join(str(item) for item in list(payload.get('failures') or [])[:3]) or '-'}"
        )

    if target == "v8-training-matrix-nightly":
        cases = payload.get("cases") if isinstance(payload.get("cases"), list) else []
        failing = [row for row in cases if isinstance(row, dict) and row.get("passed") is not True]
        details = " | ".join(
            f"{row.get('profile')}:{row.get('failure_kind', 'failed')}:{','.join(row.get('identity_errors') or []) or '-'}"
            for row in failing[:3]
        )
        return (
            f"{prefix}; status={payload.get('status')} "
            f"cases={len(cases) - len(failing)}/{len(cases)} "
            f"failures={details or '-'}"
        )

    if target == "v8-training-composition-nightly":
        cases = payload.get("cases") if isinstance(payload.get("cases"), list) else []
        failing = [row for row in cases if isinstance(row, dict) and row.get("status") != "PASS"]
        details = " | ".join(
            f"{row.get('case')}:{','.join(str(value) for value in row.get('errors', [])[:2]) or row.get('status')}"
            for row in failing[:3]
        )
        return (f"{prefix}; status={payload.get('status')} "
                f"cases={len(cases) - len(failing)}/{len(cases)} failures={details or '-'}")

    if target == "v7-ir-visualizer-e2e-nightly":
        checks = payload.get("checks")
        if not isinstance(checks, list):
            return prefix
        failing = [c for c in checks if isinstance(c, dict) and not c.get("passed", False)]
        if not failing:
            ok = payload.get("ok")
            return f"{prefix}; ok={ok}"
        details = []
        for chk in failing[:4]:
            details.append(f"{chk.get('name')}:{chk.get('detail')}")
        if len(failing) > 4:
            details.append(f"+{len(failing) - 4} more")
        return f"{prefix}; failing_checks={' | '.join(details)}"

    if target in ("v7-visualizer-health", "v7-visualizer-generated-e2e"):
        if payload.get("skipped"):
            return f"{prefix}; skipped={payload.get('reason', 'no runs')}"
        total = payload.get("total_checks", payload.get("total", 0))
        passed = payload.get("passed", 0)
        failed = payload.get("failed", 0)
        warnings = payload.get("warnings", 0)
        if failed == 0:
            return f"{prefix}; {passed}/{total} passed ({warnings} warnings)"
        # Show failing stages/suites
        stages = payload.get("stages", payload.get("suites", []))
        failing_names = [
            s.get("stage", s.get("suite", "?"))
            for s in stages if isinstance(s, dict) and s.get("failed", 0) > 0
        ]
        return f"{prefix}; {failed}/{total} failed: {', '.join(failing_names[:5])}"

    if target == "v7-stabilization-nightly":
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        tokenizer = payload.get("tokenizer_gates") if isinstance(payload.get("tokenizer_gates"), list) else []
        matrix = payload.get("matrix_cases") if isinstance(payload.get("matrix_cases"), list) else []
        failing_tokenizer = [g for g in tokenizer if isinstance(g, dict) and g.get("status") != "PASS"]
        failing_matrix = [c for c in matrix if isinstance(c, dict) and c.get("status") != "PASS"]
        parts = [
            f"summary=passed:{summary.get('passed')} tokenizer:{summary.get('passed_tokenizer_gates')}/{summary.get('total_tokenizer_gates')} matrix:{summary.get('passed_matrix_cases')}/{summary.get('total_matrix_cases')}"
        ]
        if failing_tokenizer:
            parts.append(
                "tokenizer_fail="
                + " | ".join(f"{g.get('mode')}:{g.get('metrics', {})}" for g in failing_tokenizer[:2])
            )
        if failing_matrix:
            details = []
            for case in failing_matrix[:3]:
                metrics = case.get("metrics") if isinstance(case.get("metrics"), dict) else {}
                details.append(
                    f"{case.get('case_id')}:{metrics.get('failed_stage_ids')}"
                )
            if len(failing_matrix) > 3:
                details.append(f"+{len(failing_matrix) - 3} more")
            parts.append("matrix_fail=" + " | ".join(details))
        return f"{prefix}; {'; '.join(parts)}"

    return prefix


def blocking_case(cases):
    for case in cases:
        if case.status == "pass" and invalid_measurement(case.max_diff, case.tolerance):
            return f"invalid passing measurement: {case.case_id or case.name}"
        if case.status == "fail" and not (
            case.metadata.get("gate") == "diagnostic" and case.metadata.get("blocking") is False
        ):
            return f"failed subtest: {case.case_id or case.name}"
    return ""


def run_python_test(suite: TestSuite, verbose: bool = False) -> TestResult:
    """Run a Python test file and capture results."""
    if not suite.test_file.exists():
        return TestResult(
            name=suite.name,
            category=suite.category,
            status="skip",
            duration_sec=0.0,
            error_msg=f"Test file not found: {suite.test_file}",
        )

    start = time.time()
    try:
        command = [sys.executable, "-u"]
        if suite.pytest:
            command += ["-m", "pytest", "-v", "-rs", "--color=no", str(suite.test_file)]
        elif suite.unittest_targets:
            command += ["-m", "scripts.nightly_unittest", *suite.unittest_targets]
        else:
            command.append(str(suite.test_file))
        result = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=suite.timeout_sec,
            env=_runner_environment(),
        )
        duration = time.time() - start

        # Extract perf metric if pattern provided
        perf_metric = None
        if suite.perf_pattern:
            match = re.search(suite.perf_pattern, result.stdout)
            if match:
                perf_metric = float(match.group(1))

        # Parse sub-test results from output
        sub_tests = parse_sub_tests(result.stdout) + parse_unittest_cases(result.stderr)

        combined_output = f"{result.stdout}\n{result.stderr}"
        explicit_skip = next(
            (
                line.strip()
                for line in combined_output.splitlines()
                if "skipping this test" in line.lower() or line.strip().lower().startswith("test skipped:")
            ),
            "",
        )

        # Standalone BF16 probes use a zero exit code for unsupported ISAs
        # and libraries. A partial run cannot certify the complete suite.
        if suite.test_file.parent == BF16_DIR and not suite.pytest:
            for line in combined_output.splitlines():
                optional = re.fullmatch(r"(\S+) \[SKIP\] (.+)", line.strip())
                if optional:
                    name, reason = optional.groups()
                    sub_tests.append(SubTestResult(
                        name=name, case_id=name, status="not_tested",
                        evidence_kind="test_execution", metadata={"outcome": reason},
                    ))
                    if not any(case.status == "pass" for case in sub_tests):
                        explicit_skip = reason
                    continue
                if re.search(r"(?:^|\[|:\s*)SKIP(?:\s*:|\s*\()", line.strip(), re.I):
                    explicit_skip = line.strip()
                    break

        counts = re.search(r"Ran (\d+) tests?", combined_output)
        skips = re.search(r"OK \(skipped=(\d+)\)", combined_output)
        execution_cases = [case for case in sub_tests if case.evidence_kind == "test_execution"]
        if suite.pytest:
            pytest_cases = parse_pytest_cases(result.stdout)
            sub_tests.extend(pytest_cases)
            all_cases_skipped = pytest_cases and all(case.status == "not_tested" for case in pytest_cases)
            collection_skipped = not pytest_cases and re.search(
                r"^=+ .*\b\d+ skipped\b.* in [\d.]+s =+$", result.stdout, re.MULTILINE,
            )
            if all_cases_skipped or collection_skipped:
                reasons = [line for line in result.stdout.splitlines() if line.startswith("SKIPPED ")]
                explicit_skip = "; ".join(reasons) or "all selected pytest cases skipped"
            elif not pytest_cases and result.returncode == 0:
                return TestResult(name=suite.name, category=suite.category, status="fail",
                                  duration_sec=duration, stdout=result.stdout, stderr=result.stderr,
                                  error_msg="registered pytest suite produced no case results")
        if counts and skips and (counts.group(1) == skips.group(1) or (execution_cases and all(case.status == "not_tested" for case in execution_cases))):
            reasons = [case.metadata["outcome"] for case in sub_tests if case.status == "not_tested" and case.evidence_kind == "test_execution"]
            explicit_skip = "all selected unittest cases skipped: " + ("; ".join(reasons) if reasons else skips.group(0))
        if result.returncode == 0 and counts and counts.group(1) == "0" and not skips:
            return TestResult(name=suite.name, category=suite.category, status="fail",
                duration_sec=duration, error_msg="registered unittest suite executed zero cases",
                stdout=result.stdout, stderr=result.stderr, sub_tests=sub_tests)
        failure = blocking_case(sub_tests)
        if result.returncode == 0 and failure:
            return TestResult(name=suite.name, category=suite.category, status="fail",
                              duration_sec=duration, error_msg=failure, sub_tests=sub_tests)
        if result.returncode == 0 and explicit_skip:
            return TestResult(
                name=suite.name,
                category=suite.category,
                status="skip",
                duration_sec=duration,
                stdout=_trim_output(result.stdout, PASS_STDOUT_CHARS),
                stderr=_trim_output(result.stderr, PASS_STDERR_CHARS),
                error_msg=explicit_skip,
                sub_tests=sub_tests,
            )
        if result.returncode == 0:
            return TestResult(
                name=suite.name,
                category=suite.category,
                status="pass",
                duration_sec=duration,
                stdout=_trim_output(result.stdout, PASS_STDOUT_CHARS),
                stderr=_trim_output(result.stderr, PASS_STDERR_CHARS),
                perf_metric=perf_metric,
                perf_unit=suite.perf_unit if suite.perf_pattern else "",
                sub_tests=sub_tests,
            )
        else:
            # Extract error message from output
            error_lines = []
            for line in (result.stdout + result.stderr).splitlines():
                if any(x in line.lower() for x in ["error", "fail", "assert", "exception"]):
                    error_lines.append(line)
            error_msg = "\n".join(error_lines[-10:]) if error_lines else "Non-zero exit code"

            return TestResult(
                name=suite.name,
                category=suite.category,
                status="fail",
                duration_sec=duration,
                stdout=_trim_output(result.stdout, FAIL_STDOUT_CHARS, keep_head_tail=True),
                stderr=_trim_output(result.stderr, FAIL_STDERR_CHARS, keep_head_tail=True),
                error_msg=error_msg,
                sub_tests=sub_tests,
            )

    except subprocess.TimeoutExpired as expired:
        # TimeoutExpired can hold bytes even when subprocess.run(text=True).
        # Preserve completed cases without turning an incomplete suite into PASS.
        def decoded(output):
            return output.decode("utf-8", errors="replace") if isinstance(output, bytes) else output or ""
        stdout, stderr = decoded(expired.stdout), decoded(expired.stderr)
        error_msg = f"Test timed out after {suite.timeout_sec}s"
        try:
            sub_tests = parse_sub_tests(stdout) + parse_unittest_cases(stderr)
            if suite.pytest:
                sub_tests.extend(parse_pytest_cases(stdout))
        except (ValueError, TypeError) as parse_error:
            sub_tests = []
            error_msg += f"; partial-output parsing failed: {parse_error}"
        return TestResult(
            name=suite.name,
            category=suite.category,
            status="timeout",
            duration_sec=suite.timeout_sec,
            error_msg=error_msg,
            stdout=_trim_output(stdout, FAIL_STDOUT_CHARS, keep_head_tail=True),
            stderr=_trim_output(stderr, FAIL_STDERR_CHARS, keep_head_tail=True),
            sub_tests=sub_tests,
        )
    except Exception as e:
        return TestResult(
            name=suite.name,
            category=suite.category,
            status="fail",
            duration_sec=time.time() - start,
            error_msg=str(e),
        )


def provider_cases(stdout: str) -> list[SubTestResult]:
    """Read only the rows emitted by this invocation, before log truncation."""
    cases = []
    for line in stdout.splitlines():
        if not line.startswith('{"provider":'):
            continue
        row = json.loads(line)
        name = row["provider"]
        maximum, tolerance = row.get("max_abs"), row.get("atol")
        ok = ("error" not in row and maximum is not None and tolerance is not None
              and not invalid_measurement(maximum, tolerance))
        median = row.get("median_ns")
        cases.append(SubTestResult(
            name=name, case_id=name, status="pass" if ok else "fail",
            max_diff=maximum, tolerance=tolerance,
            c_time_us=median / 1000 if median else None,
            evidence_kind="numerical_and_performance" if median else "numerical",
            metadata={k: row.get(k) for k in ("symbol", "shape", "quant", "oracle")},
        ))
    return cases


def run_make_target(target_info: dict, verbose: bool = False, *, prior_results=()) -> TestResult:
    """Run a make target and capture results."""
    start = time.time()
    # GNU make -o suppresses only a prerequisite verified by this invocation.
    # Standalone replay and failed or missing prerequisites still run normally.
    command = ["make"]
    for prerequisite in target_info.get("reuse_passed", ()):
        if any(r.execution_kind == "make" and r.execution_id == prerequisite
               and r.status == "pass" and not r.execution_args for r in prior_results):
            command.extend(["-o", prerequisite])
    command.append(target_info["target"])
    try:
        result = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=target_info["timeout_sec"],
            env=_runner_environment(target_info.get("env")),
        )
        duration = time.time() - start

        # Extract perf metric if pattern provided
        perf_metric = None
        perf_unit = ""
        if "perf_pattern" in target_info:
            matches = re.findall(target_info["perf_pattern"], result.stdout)
            if len(matches) == 1:
                perf_metric = float(matches[0])
                perf_unit = target_info.get("perf_unit", "")

        status = "pass" if result.returncode == 0 else "fail"
        output_lines = (
            re.sub(r'\x1b\[[0-9;]*m', '', line).strip()
            for line in f"{result.stdout}\n{result.stderr}".splitlines()
        )
        explicit_skip = next(
            (line for line in output_lines if line.lower().startswith(("skip:", "[skip]"))),
            "",
        )
        if result.returncode == 0 and explicit_skip:
            status = "skip"
        status_artifact = target_info.get("status_artifact")
        artifact_payload = None
        artifact_reason = ""
        if status_artifact:
            artifact_payload = _load_json_if_fresh(ROOT / status_artifact, start_ts=start)
            if artifact_payload is None:
                artifact_status = ""
                artifact_reason = f"Missing or stale required status artifact: {status_artifact}"
            else:
                status_phase = target_info.get("status_phase")
                if status_phase:
                    phase = (artifact_payload.get("phases") or {}).get(status_phase) or {}
                    artifact_status = str(phase.get("status") or "").lower()
                    artifact_reason = str(phase.get("reason") or "")
                else:
                    artifact_status = str(artifact_payload.get("status") or "").lower()
            if result.returncode != 0:
                status = "fail"
            elif artifact_status in {"pass", "fail", "skip"}:
                status = artifact_status
            else:
                status = "fail"
                if not artifact_reason:
                    artifact_reason = (
                        f"Required status artifact has invalid status: {status_artifact}"
                    )
        error_msg = ""
        if status == "skip":
            error_msg = artifact_reason or explicit_skip
        if status == "fail":
            # Look for error indicators in both stdout and stderr
            # Match: [ERROR], [FAIL], error, Error, failed, FAILED
            combined = result.stdout + "\n" + result.stderr
            error_patterns = ["error", "[fail]", "[error]", "failed", "failure"]
            error_lines = []
            for line in combined.splitlines():
                line_lower = line.lower()
                if any(pat in line_lower for pat in error_patterns):
                    # Strip ANSI codes for cleaner output
                    clean_line = re.sub(r'\x1b\[[0-9;]*m', '', line).strip()
                    if clean_line and clean_line not in error_lines:
                        error_lines.append(clean_line)
            error_msg = (
                "\n".join(error_lines[-10:])
                if error_lines
                else ("" if artifact_reason else f"Exit code {result.returncode}")
            )
            if artifact_reason:
                error_msg = f"{error_msg}\n{artifact_reason}" if error_msg else artifact_reason
            artifact_summary = _summarize_make_failure_artifact(target_info["target"], start_ts=start)
            if artifact_summary:
                error_msg = f"{error_msg}\n{artifact_summary}" if error_msg else artifact_summary

        if status == "pass" and "perf_pattern" in target_info and (
                perf_metric is None or not math.isfinite(perf_metric) or perf_metric <= 0):
            status = "fail"
            error_msg = f"{target_info['target']}: expected one positive finite performance measurement"
            perf_metric = None
        sub_tests = parse_sub_tests(result.stdout)
        if target_info["target"] == "test-provider-matrix":
            try:
                cases = provider_cases(result.stdout)
                if not cases or len({c.case_id for c in cases}) != len(cases):
                    raise ValueError("missing or duplicate provider measurements")
                sub_tests.extend(cases)
            except (KeyError, ValueError, TypeError) as exc:
                status, error_msg = "fail", f"Invalid provider matrix: {exc}"
        failure = blocking_case(sub_tests)
        if status != "fail" and failure:
            status, error_msg = "fail", failure
        result_stdout = result.stdout
        result_stderr = result.stderr
        if target_info.get("redact_output"):
            sub_tests = []
            result_stdout = (
                "[private corpus output redacted from nightly report; "
                "inspect the configured local certification output directory]"
            )
            result_stderr = ""
            if status == "fail":
                error_msg = "Private corpus lane failed; inspect local private artifacts."
            elif status == "skip":
                error_msg = "Private corpus lane is not configured on this runner."
        return TestResult(
            name=target_info["name"],
            category=target_info["category"],
            status=status,
            duration_sec=duration,
            stdout=_trim_output(
                result_stdout,
                FAIL_STDOUT_CHARS if status == "fail" else PASS_STDOUT_CHARS,
                keep_head_tail=(status == "fail"),
            ),
            stderr=_trim_output(
                result_stderr,
                FAIL_STDERR_CHARS if status == "fail" else PASS_STDERR_CHARS,
                keep_head_tail=(status == "fail"),
            ),
            error_msg=error_msg,
            perf_metric=perf_metric,
            perf_unit=perf_unit,
            sub_tests=sub_tests,
        )

    except subprocess.TimeoutExpired as exc:
        def tail(output, limit):
            if target_info.get("redact_output") or not output:
                return ""
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            return _trim_output(output, limit)

        return TestResult(
            stdout=tail(exc.stdout, FAIL_STDOUT_CHARS),
            stderr=tail(exc.stderr, FAIL_STDERR_CHARS),
            name=target_info["name"],
            category=target_info["category"],
            status="timeout",
            duration_sec=target_info["timeout_sec"],
            error_msg=f"Timed out after {target_info['timeout_sec']}s",
        )
    except Exception as e:
        return TestResult(
            name=target_info["name"],
            category=target_info["category"],
            status="fail",
            duration_sec=time.time() - start,
            error_msg=str(e),
        )


def load_baseline() -> dict:
    """Load performance baseline from file."""
    if BASELINE_FILE.exists():
        try:
            return json.loads(BASELINE_FILE.read_text())
        except:
            pass
    return {}


def save_baseline(results: list[TestResult]):
    """Save current perf metrics as baseline."""
    measured = [r for r in results if r.perf_metric is not None]
    if not measured or any(r.status in ("fail", "timeout") for r in results):
        raise ValueError("no usable performance baseline or failed execution")
    baseline = json.loads(BASELINE_FILE.read_text()) if BASELINE_FILE.exists() else {}
    if not isinstance(baseline, dict):
        raise ValueError("invalid baseline file")
    for r in measured:
        if r.status != "pass" or not math.isfinite(r.perf_metric) or r.perf_metric <= 0:
            raise ValueError(f"invalid baseline measurement: {r.name}")
        baseline[r.name] = {
            "perf": r.perf_metric,
            "unit": r.perf_unit,
            "timestamp": datetime.now().isoformat(),
        }
    temporary = BASELINE_FILE.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(baseline, indent=2, allow_nan=False))
    temporary.replace(BASELINE_FILE)
    print(f"\nSaved baseline to {BASELINE_FILE}")


def compare_with_baseline(results: list[TestResult], baseline: dict):
    """Add baseline comparison to results."""
    for r in results:
        if r.name in baseline and r.perf_metric is not None:
            base_perf = baseline[r.name]["perf"]
            r.baseline_perf = base_perf
            if base_perf > 0:
                r.perf_delta_pct = ((r.perf_metric - base_perf) / base_perf) * 100


def _repository_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _execution_inventory(
    *,
    prepare: bool,
    tests: list[str],
    make_targets: list[str],
    benchmarks: list[str],
) -> list[dict]:
    inventory = []
    if prepare:
        allowed_cpus = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        )
        inventory.append({"kind": "command", "id": "make", "args": [f"-j{allowed_cpus}"]})
    inventory.extend({"kind": "python", "id": key, "args": list(TEST_SUITES[key].unittest_targets)} for key in tests)
    inventory.extend(
        {
            "kind": "make",
            "id": MAKE_TARGETS[key]["target"],
            "args": [str(arg) for arg in MAKE_TARGETS[key].get("args", [])],
        }
        for key in make_targets
    )
    inventory.extend(
        {
            "kind": "make",
            "id": BENCH_TARGETS[key]["target"],
            "args": [str(arg) for arg in BENCH_TARGETS[key].get("args", [])],
        }
        for key in benchmarks
    )
    return inventory


def print_summary(results: list[TestResult], start_time: datetime):
    """Print test run summary."""
    total = len(results)
    passed = sum(1 for r in results if r.status == "pass")
    failed = sum(1 for r in results if r.status == "fail")
    skipped = sum(1 for r in results if r.status == "skip")
    timeout = sum(1 for r in results if r.status == "timeout")
    total_duration = sum(r.duration_sec for r in results)

    print("\n" + "=" * 70)
    print("  C-KERNEL-ENGINE NIGHTLY TEST REPORT")
    print("=" * 70)
    print(f"\n  Run started:  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Run finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Total time:   {total_duration:.1f}s")
    print()
    print(f"  PASSED:   {passed:>3}  {'█' * passed}")
    print(f"  FAILED:   {failed:>3}  {'█' * failed}" if failed else f"  FAILED:   {failed:>3}")
    print(f"  SKIPPED:  {skipped:>3}" if skipped else f"  SKIPPED:  {skipped:>3}")
    print(f"  TIMEOUT:  {timeout:>3}" if timeout else f"  TIMEOUT:  {timeout:>3}")
    print(f"  ─────────────")
    print(f"  TOTAL:    {total:>3}")
    print()

    # Group by category
    categories = {}
    for r in results:
        if r.category not in categories:
            categories[r.category] = {"pass": 0, "fail": 0, "skip": 0, "timeout": 0}
        categories[r.category][r.status] += 1

    print("  BY CATEGORY:")
    print("  " + "-" * 50)
    for cat, counts in sorted(categories.items()):
        status_str = f"✓{counts['pass']}"
        if counts['fail']:
            status_str += f" ✗{counts['fail']}"
        if counts['skip']:
            status_str += f" ○{counts['skip']}"
        if counts['timeout']:
            status_str += f" ⏱{counts['timeout']}"
        print(f"  {cat:<15} {status_str}")

    # Print failures
    failures = [r for r in results if r.status in ("fail", "timeout")]
    if failures:
        print("\n" + "=" * 70)
        print("  FAILURES")
        print("=" * 70)
        for r in failures:
            status_icon = "✗" if r.status == "fail" else "⏱"
            print(f"\n  {status_icon} {r.name} [{r.category}]")
            print(f"    Duration: {r.duration_sec:.1f}s")
            if r.error_msg:
                print("    Error details:")
                for line in r.error_msg.splitlines()[:10]:
                    print(f"      {line[:100]}")
            # For make targets, show summary section from stdout if available
            if r.stdout and "SUMMARY" in r.stdout:
                lines = r.stdout.splitlines()
                for i, line in enumerate(lines):
                    if "SUMMARY" in line:
                        # Print summary section (up to 15 lines)
                        print("    Test summary:")
                        for j in range(i, min(i + 15, len(lines))):
                            clean = re.sub(r'\x1b\[[0-9;]*m', '', lines[j]).strip()
                            if clean:
                                print(f"      {clean[:100]}")

    # Print performance regressions
    regressions = [r for r in results if r.perf_delta_pct is not None and r.perf_delta_pct < -10]
    if regressions:
        print("\n" + "=" * 70)
        print("  PERFORMANCE REGRESSIONS (>10% slower)")
        print("=" * 70)
        for r in regressions:
            print(f"\n  ⚠ {r.name}")
            print(f"    Baseline: {r.baseline_perf:.1f} {r.perf_unit}")
            print(f"    Current:  {r.perf_metric:.1f} {r.perf_unit}")
            print(f"    Delta:    {r.perf_delta_pct:+.1f}%")

    print("\n" + "=" * 70)

    # Return exit code
    return 0 if failed == 0 and timeout == 0 else 1


def save_json_report(
    results: list[TestResult],
    filepath: Path,
    start_time: datetime,
    *,
    selection: dict | None = None,
):
    """Save results as JSON report."""
    # Count total sub-tests
    total_sub_tests = sum(len(r.sub_tests) for r in results)
    passed_sub_tests = sum(
        sum(1 for st in r.sub_tests if st.status == "pass")
        for r in results
    )
    failed_sub_tests = sum(
        sum(1 for st in r.sub_tests if st.status == "fail")
        for r in results
    )
    not_tested_sub_tests = sum(
        sum(1 for st in r.sub_tests if st.status == "not_tested")
        for r in results
    )

    # Convert results to dicts, handling sub_tests properly
    results_dicts = []
    for r in results:
        d = asdict(r)
        # Convert SubTestResult objects to dicts
        d['sub_tests'] = [asdict(st) for st in r.sub_tests]
        # Keep pass reports compact, but preserve bounded failure context so
        # red dashboard rows explain non-zero exits, timeouts, and setup issues.
        if r.status in ("fail", "timeout"):
            d['stdout'] = r.stdout
            d['stderr'] = r.stderr
        else:
            d['stdout'] = ""
            d['stderr'] = ""
        results_dicts.append(d)

    report = {
        "timestamp": start_time.isoformat(),
        "event": os.environ.get("GITHUB_EVENT_NAME", "local"),
        "run_identity": {
            "attempt_id": os.environ.get("CK_IDLE_NIGHTLY_ATTEMPT", ""),
            "repository_commit": _repository_commit(),
            "github_run_id": os.environ.get("GITHUB_RUN_ID", ""),
            "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
        },
        "selection": selection or {},
        "duration_sec": sum(r.duration_sec for r in results),
        "runner_python": {
            "executable": sys.executable,
            "version": platform.python_version(),
        },
        "runner_hardware": capture_runner_hardware(),
        "oracle_environment": {
            "lane": os.environ.get("CKE_ORACLE_LANE", "ordinary-native"),
            "torch_version_requested": os.environ.get("CKE_EXPECTED_TORCH_VERSION"),
            "mkl_cbwr_requested": os.environ.get("MKL_CBWR"),
            "aten_cpu_capability_requested": os.environ.get("ATEN_CPU_CAPABILITY"),
            "dispatch_identity_verified": False,
        },
        "summary": {
            "total": len(results),
            "passed": sum(1 for r in results if r.status == "pass"),
            "failed": sum(1 for r in results if r.status == "fail"),
            "skipped": sum(1 for r in results if r.status == "skip"),
            "timeout": sum(1 for r in results if r.status == "timeout"),
            "sub_tests_total": total_sub_tests,
            "sub_tests_passed": passed_sub_tests,
            "sub_tests_failed": failed_sub_tests,
            "sub_tests_not_tested": not_tested_sub_tests,
        },
        "results": results_dicts,
    }
    capability_manifest = ROOT / "version" / "v8" / "testing" / "capability_cases.json"
    try:
        manifest_bytes = capability_manifest.read_bytes()
        report["capability_evidence"] = build_capability_evidence_report(
            json.loads(manifest_bytes),
            results_dicts,
            root=ROOT,
            manifest_bytes=manifest_bytes,
            event=report["event"],
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        report["capability_evidence"] = {
            "schema": "cke.v8.capability_evidence_report",
            "schema_version": 1,
            "scope": "current_run",
            "source": {
                "repository_commit": "",
                "manifest_sha256": "0" * 64,
                "event": report["event"],
            },
            "summary": {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "errors": 1,
                "timeouts": 0,
                "not_tested": 0,
            },
            "cases": [],
            "errors": [f"cannot build capability evidence: {exc}"],
        }
    architecture_contracts = _load_json_if_fresh(
        ROOT / "version" / "v8" / ".cache" / "reports" / "architecture_contracts_latest.json",
        start_ts=start_time.timestamp(),
    )
    if architecture_contracts is not None:
        report["architecture_contracts"] = architecture_contracts
    vision_visualizer = _load_json_if_fresh(
        ROOT / "version" / "v8" / ".cache" / "reports" / "vision_visualizer_latest.json",
        start_ts=start_time.timestamp(),
    )
    if vision_visualizer is not None:
        report["vision_visualizer"] = vision_visualizer
    vision_encoder_accuracy = _load_json_if_fresh(
        ROOT / "build" / "vision_encoder_accuracy" / "summary.json",
        start_ts=start_time.timestamp(),
    )
    if vision_encoder_accuracy is not None:
        report["vision_encoder_accuracy"] = vision_encoder_accuracy
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(json.dumps(report, indent=2))
    print(f"\nJSON report saved to: {filepath}")
    return report["capability_evidence"]


def _markdown_cell(value: object) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", "<br>")


def save_markdown_report(results: list[TestResult], filepath: Path, start_time: datetime):
    """Write an operator-readable morning report alongside the JSON evidence."""
    finished = datetime.now()
    counts = {
        status: sum(1 for result in results if result.status == status)
        for status in ("pass", "fail", "skip", "timeout")
    }
    overall = "PASS" if counts["fail"] == 0 and counts["timeout"] == 0 else "FAIL"
    lines = [
        "# CKE Demo Readiness Report",
        "",
        f"**Overall:** {overall}",
        "",
        f"- Started: `{start_time.isoformat(timespec='seconds')}`",
        f"- Finished: `{finished.isoformat(timespec='seconds')}`",
        f"- Duration: `{sum(result.duration_sec for result in results):.1f}s`",
        (
            f"- Results: `{counts['pass']} passed`, `{counts['fail']} failed`, "
            f"`{counts['skip']} skipped`, `{counts['timeout']} timed out`"
        ),
        "",
        "| Status | Test | Category | Duration | Detail |",
        "|---|---|---:|---:|---|",
    ]
    labels = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP", "timeout": "TIMEOUT"}
    for result in results:
        detail = result.error_msg if result.status != "pass" else ""
        lines.append(
            "| {status} | {name} | {category} | {duration:.1f}s | {detail} |".format(
                status=labels[result.status],
                name=_markdown_cell(result.name),
                category=_markdown_cell(result.category),
                duration=result.duration_sec,
                detail=_markdown_cell(detail),
            )
        )
    lines.extend(
        [
            "",
            "Configured artifact lanes fail when broken. Unconfigured optional model and private-corpus lanes report SKIP.",
            "",
        ]
    )
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text("\n".join(lines), encoding="utf-8")
    print(f"Markdown report saved to: {filepath}")


def update_nightly_index(results_dir=None):
    """Update the nightly results index.json file."""
    if results_dir:
        reports_dir = Path(results_dir)
    else:
        reports_dir = ROOT / "docs" / "site" / "nightly-results"
    index_file = reports_dir / "index.json"

    index_data = {
        "updated": datetime.utcnow().isoformat() + "Z",
        "reports": []
    }

    # Get all report files, sorted newest first
    report_files = sorted(
        [f for f in os.listdir(reports_dir) if f.startswith("report-") and f.endswith(".json")],
        reverse=True
    )[:30]

    for filename in report_files:
        filepath = os.path.join(reports_dir, filename)
        try:
            with open(filepath) as f:
                data = json.load(f)
            # Extract date from filename: report-YYYY-MM-DD.json
            date = filename.replace("report-", "").replace(".json", "")
            index_data["reports"].append({
                "date": date,
                "file": filename,
                "summary": data.get("summary", {}),
                "duration_sec": data.get("duration_sec", 0)
            })
        except Exception as e:
            print(f"Warning: Could not read {filename}: {e}")

    with open(index_file, "w") as f:
        json.dump(index_data, f, indent=2)

    print(f"Created index.json with {len(index_data['reports'])} reports")


def merge_environment_reports(primary_path: Path, directory: Path, expected_count: int) -> int:
    """Attach standard nightly reports, preserving per-host identity and failures."""
    try:
        primary = json.loads(primary_path.read_text())
    except (OSError, ValueError) as exc:
        primary = {"results": [asdict(TestResult(name="Primary nightly report unavailable",
                   category="kernels", status="fail", duration_sec=0., error_msg=str(exc)))],
                   "summary": {}, "selection": {}, "run_identity": {
                       "repository_commit": _repository_commit(),
                       "github_run_id": os.environ.get("GITHUB_RUN_ID", ""),
                       "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", "")}}
    rows = primary["results"]
    paths = sorted(directory.glob("**/nightly-report*.json"))
    errors = []
    if len(paths) != expected_count:
        errors.append(f"expected {expected_count} oracle reports, found {len(paths)}")
    for path in paths:
        try:
            extra = json.loads(path.read_text())
            identity = extra["run_identity"]
            for field in ("repository_commit", "github_run_id", "github_run_attempt"):
                if identity.get(field) != primary["run_identity"].get(field):
                    raise ValueError(f"mismatched {field}")
            source = {"path": str(path), "run_identity": identity,
                      "runner_python": extra.get("runner_python"),
                      "runner_hardware": extra.get("runner_hardware"),
                      "oracle_environment": extra.get("oracle_environment")}
            environment = extra.get("oracle_environment", {})
            label = f"torch={environment.get('torch_version_requested')} {environment.get('lane')}"
            errors.extend(f"{path}: {problem}" for problem in execution_errors(extra))
            for row in extra["results"]:
                row["name"] += f" [{label}]"
                row["oracle_report_source"] = source
                row["execution_args"] = list(row.get("execution_args", [])) + [label]
                rows.append(row)
                primary.setdefault("selection", {}).setdefault("expected_executions", []).append({
                    "kind": row.get("execution_kind", ""), "id": row.get("execution_id", ""),
                    "args": row["execution_args"]})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{path}: {exc}")
    for error in errors:
        rows.append(asdict(TestResult(name="Oracle environment report integration",
                    category="kernels", status="fail", duration_sec=0., error_msg=error)))
    summary = primary["summary"]
    summary.update(total=len(rows), **{
        key: sum(row["status"] == status for row in rows)
        for key, status in (("passed", "pass"), ("failed", "fail"), ("skipped", "skip"), ("timeout", "timeout"))})
    sub_cases = [case for row in rows for case in row.get("sub_tests", [])]
    summary.update(sub_tests_total=len(sub_cases),
                   sub_tests_passed=sum(case["status"] == "pass" for case in sub_cases),
                   sub_tests_failed=sum(case["status"] == "fail" for case in sub_cases),
                   sub_tests_not_tested=sum(case["status"] == "not_tested" for case in sub_cases))
    primary["duration_sec"] = sum(row["duration_sec"] for row in rows)
    primary_path.parent.mkdir(parents=True, exist_ok=True)
    primary_path.write_text(json.dumps(primary, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return int(bool(summary["failed"] or summary["timeout"]))


def main():
    parser = argparse.ArgumentParser(description="C-Kernel-Engine Nightly Test Runner")
    parser.add_argument("--github-gaps", type=Path, help="List replayable gaps from a hosted nightly JSON")
    parser.add_argument("--replay-gap", help="Execute one listed registry key; requires --github-gaps and --json")
    parser.add_argument("--reviewed-oracles", action="store_true",
                        help="Run registered provider comparisons and audit exact cases against --json")
    parser.add_argument("--quick", action="store_true", help="Run quick subset only")
    parser.add_argument("--merge-reports", type=Path, help="Attach independent environment reports to --json")
    parser.add_argument("--expected-reports", type=int, help="Require this many environment reports")
    parser.add_argument("--tests", nargs="+", choices=sorted(TEST_SUITES),
                        help="Select registered Python suites; no make/performance targets")
    parser.add_argument("--oracle-providers", nargs="+",
                        help="Run registered comparison routes for named providers, for scoped audits")
    parser.add_argument("--kernel-map-tests", nargs="+",
                        help="Select registered unit files and reviewed comparison routes for maps")
    parser.add_argument(
        "--profile",
        choices=sorted(NIGHTLY_PROFILES),
        help="Run a named hardware/artifact profile",
    )
    parser.add_argument(
        "--xeon-sweep-cache",
        type=Path,
        help="Dedicated empty/sentinel-marked cache for disposable Xeon sweep downloads",
    )
    parser.add_argument(
        "--keep-sweep-cache",
        action="store_true",
        help="Retain disposable Xeon sweep downloads after each model lane",
    )
    parser.add_argument("--ci", action="store_true", help="CI mode: skip tests requiring full shared library")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Build the local engine before running tests (clean local worktrees)",
    )
    parser.add_argument("--category", type=str, help="Run specific category (kernels, bf16, quant, inference, training, parity, archive, bench)")
    parser.add_argument("--json", type=str, metavar="FILE", help="Save JSON report to file")
    parser.add_argument("--markdown", type=str, metavar="FILE", help="Save Markdown summary to file")
    parser.add_argument("--save-baseline", action="store_true", help="Save current perf as baseline")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--list", action="store_true", help="List all tests")
    parser.add_argument("--capability-components", action="store_true",
                        help="Run and require every named Python component in the v8 capability manifest")
    parser.add_argument("--require-executed", action="store_true", help="Fail selected required suites on SKIP, after saving reports")
    parser.add_argument("--no-fail", action="store_true", help="Always return exit code 0 (for CI warning mode)")
    parser.add_argument("--update-index", action="store_true", help="Update nightly results index (for CI)")
    parser.add_argument("--results-dir", type=str, help="Directory for nightly results (used with --update-index)")
    args = parser.parse_args()
    if args.oracle_providers and args.reviewed_oracles:
        parser.error("select the full oracle inventory or a provider subset")
    if args.reviewed_oracles or args.oracle_providers:
        if not args.json or any((args.tests, args.quick, args.category, args.profile,
                                 args.kernel_map_tests, args.ci, args.no_fail, args.merge_reports,
                                 args.list, args.update_index, args.github_gaps, args.capability_components)):
            parser.error("oracle selection requires --json and a standalone selection")

    if args.capability_components:
        if not args.json or any((args.tests, args.quick, args.category, args.profile,
                                 args.kernel_map_tests, args.ci, args.no_fail, args.merge_reports,
                                 args.list, args.update_index, args.github_gaps)):
            parser.error("--capability-components needs --json and a standalone selection")
        manifest = json.loads((ROOT / "version/v8/testing/capability_cases.json").read_bytes())
        required = {case["id"]: case["entrypoint"]["target"] for case in manifest["cases"]
                    if case["entrypoint"]["kind"] == "python"}
        if not required or set(required.values()) - TEST_SUITES.keys():
            parser.error("empty or unknown capability selection, run make test-v8-capability-cases")
        args.tests = list(dict.fromkeys(required.values()))

    gap = None
    if args.replay_gap and not args.github_gaps:
        parser.error("--replay-gap requires --github-gaps")
    if args.github_gaps:
        if any((args.tests, args.quick, args.category, args.profile, args.kernel_map_tests,
                args.ci, args.no_fail, args.merge_reports, args.list, args.update_index)):
            parser.error("gap selection cannot be combined with an alternate run mode")
        try:
            hosted = json.loads(args.github_gaps.read_text())
            gaps, unselected = github_coverage_gaps(hosted)
        except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
            parser.error(str(exc))
        if not args.replay_gap:
            print(json.dumps({"source": hosted["run_identity"], "gaps": gaps,
                              "unselected_gaps": unselected}, indent=2))
            return 0
        if args.replay_gap not in gaps or not args.json:
            parser.error("select a listed gap and supply a local --json result path")
        if args.github_gaps.resolve() == Path(args.json).resolve():
            parser.error("local results require a separate path from the hosted report")
        gap = gaps[args.replay_gap]
        args.require_executed = True

    if args.merge_reports:
        if not args.json or args.expected_reports is None:
            parser.error("--merge-reports requires --json and --expected-reports")
        return merge_environment_reports(Path(args.json), args.merge_reports, args.expected_reports)

    # Handle --update-index (must be done before normal flow)
    if args.update_index:
        update_nightly_index(args.results_dir)
        return 0

    if args.list:
        print("\nAvailable tests:")
        print("-" * 50)
        for key, suite in sorted(TEST_SUITES.items()):
            exists = "✓" if suite.test_file.exists() else "✗"
            print(f"  {exists} {key:<25} [{suite.category}]")
        print("\nMake targets:")
        for key, info in sorted(MAKE_TARGETS.items()):
            print(f"    {key:<25} [{info['category']}]")
        print("\nBenchmarks:")
        for key, info in sorted(BENCH_TARGETS.items()):
            print(f"    {key:<25} [{info['category']}]")
        return 0

    if args.tests and args.kernel_map_tests:
        parser.error("select --tests or --kernel-map-tests, not both")

    # Determine which tests to run
    tests_to_run = []
    make_targets_to_run = []
    bench_targets_to_run = []

    if gap:
        if gap["kind"] == "python":
            tests_to_run = [args.replay_gap]
        else:
            make_targets_to_run = [args.replay_gap]
    elif args.reviewed_oracles or args.oracle_providers:
        try:
            inventory = ROOT / "version/v8/testing/kernel_oracles.json"
            contracts = json.loads(inventory.read_bytes())
            if args.oracle_providers:
                missing = set(args.oracle_providers) - contracts.keys()
                if missing:
                    parser.error(f"unregistered oracle providers: {sorted(missing)}")
                contracts = {name: contracts[name] for name in args.oracle_providers}
            tests_to_run, make_targets_to_run = select_reviewed_oracles(contracts)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif args.tests:
        tests_to_run = list(dict.fromkeys(args.tests))
    elif args.kernel_map_tests:
        try:
            tests_to_run, make_targets_to_run = select_kernel_map_tests(args.kernel_map_tests)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.profile:
        tests_to_run = list(NIGHTLY_PROFILE_TESTS.get(args.profile, []))
        make_targets_to_run = list(NIGHTLY_PROFILES[args.profile])
    elif args.quick:
        tests_to_run = [k for k in QUICK_TESTS if k in TEST_SUITES]
    elif args.category:
        tests_to_run = [k for k, v in TEST_SUITES.items() if v.category == args.category and not v.explicit_only]
        make_targets_to_run = _select_make_targets(category=args.category)
        bench_targets_to_run = [k for k, v in BENCH_TARGETS.items() if v["category"] == args.category]
    else:
        tests_to_run = [key for key, suite in TEST_SUITES.items() if not suite.explicit_only]
        make_targets_to_run = _select_make_targets()
        bench_targets_to_run = list(BENCH_TARGETS.keys())

    # In CI mode, skip tests that require the full shared library
    if args.ci:
        skipped_count = len([t for t in tests_to_run if t in CI_SKIP_TESTS])
        tests_to_run = [t for t in tests_to_run if t not in CI_SKIP_TESTS]
        make_targets_to_run = [t for t in make_targets_to_run if t not in CI_SKIP_TESTS]
        if skipped_count > 0:
            print(f"  [CI MODE] Skipping {skipped_count} tests requiring full shared library")

    if not (tests_to_run or make_targets_to_run or bench_targets_to_run or args.prepare):
        parser.error("selection contains no executable tests")
    xeon_sweep_cache = None
    if args.profile == "xeon-e2e":
        configured_cache = (
            args.xeon_sweep_cache
            or os.environ.get("CK_XEON_SWEEP_CACHE")
            or (ROOT / "build" / "xeon-e2e-managed-cache")
        )
        try:
            xeon_sweep_cache = _prepare_xeon_sweep_cache(Path(configured_cache))
        except (OSError, ValueError) as exc:
            print(f"ERROR: cannot prepare Xeon sweep cache: {exc}", file=sys.stderr)
            return 2

    print("\n" + "=" * 70)
    print("  C-KERNEL-ENGINE NIGHTLY TEST RUNNER")
    print("=" * 70)
    print(f"\n  Tests to run: {len(tests_to_run)} Python tests")
    print(f"                {len(make_targets_to_run)} Make targets")
    print(f"                {len(bench_targets_to_run)} Benchmarks")
    print()

    start_time = datetime.now()
    results = []
    baseline = load_baseline()
    selection = {
        "require_executed": args.require_executed,
        "mode": (
            f"profile:{args.profile}"
            if args.profile
            else "oracle-providers" if args.oracle_providers
            else "reviewed-oracles" if args.reviewed_oracles
            else "registered-tests" if args.tests else "kernel-map-tests" if args.kernel_map_tests
            else "quick" if args.quick else f"category:{args.category}" if args.category else "full"
        ),
        "expected_executions": _execution_inventory(
            prepare=args.prepare,
            tests=tests_to_run,
            make_targets=make_targets_to_run,
            benchmarks=bench_targets_to_run,
        ),
    }

    if gap:
        selection.update(mode="github-gap-replay", hosted_run_identity=hosted["run_identity"],
                         hosted_gap=gap)

    if args.prepare:
        preparation = prepare_local_build()
        results.append(preparation)
        print(
            f"  [prepare] Local engine build... "
            f"{'✓' if preparation.status == 'pass' else '✗'} ({preparation.duration_sec:.1f}s)"
        )

    # Run Python tests
    for i, test_key in enumerate(tests_to_run, 1):
        suite = TEST_SUITES[test_key]
        print(f"  [{i}/{len(tests_to_run)}] {suite.name}...", end=" ", flush=True)
        result = run_python_test(suite, verbose=args.verbose)
        result.execution_kind = "python"
        result.execution_id = test_key
        result.execution_args = list(suite.unittest_targets)
        if gap:
            check_replayed_cases(result, gap["case_ids"])
        results.append(result)

        status_icon = {"pass": "✓", "fail": "✗", "skip": "○", "timeout": "⏱"}[result.status]
        print(f"{status_icon} ({result.duration_sec:.1f}s)")

        if args.verbose and result.status == "fail":
            print(f"      Error: {result.error_msg[:100]}")

    # Run make targets
    for i, target_key in enumerate(make_targets_to_run, 1):
        info = dict(MAKE_TARGETS[target_key])
        print(f"  [make {i}/{len(make_targets_to_run)}] {info['name']}...", end=" ", flush=True)
        storage = info.get("sweep_storage")
        if xeon_sweep_cache is not None and storage:
            info["env"] = {
                **info.get("env", {}),
                "CK_CACHE_DIR": str(xeon_sweep_cache),
            }
            try:
                if not args.keep_sweep_cache:
                    _prune_xeon_sweep_cache(xeon_sweep_cache)
                required = _sweep_required_bytes(info)
                free = shutil.disk_usage(xeon_sweep_cache).free
                if required > free:
                    result = TestResult(
                        name=info["name"],
                        category=info["category"],
                        status="fail",
                        duration_sec=0.0,
                        error_msg=(
                            f"Insufficient disk for managed model lane: "
                            f"required={required / (1 << 30):.1f} GiB "
                            f"free={free / (1 << 30):.1f} GiB "
                            f"cache={xeon_sweep_cache}"
                        ),
                    )
                else:
                    result = run_make_target(info, verbose=args.verbose)
            except (OSError, ValueError) as exc:
                result = TestResult(
                    name=info["name"],
                    category=info["category"],
                    status="fail",
                    duration_sec=0.0,
                    error_msg=f"Xeon sweep cache safety failure: {exc}",
                )
            finally:
                if not args.keep_sweep_cache:
                    try:
                        freed = _prune_xeon_sweep_cache(xeon_sweep_cache)
                        result.stdout += (
                            f"\n[storage] pruned sweep-managed cache; "
                            f"freed={freed / (1 << 30):.2f} GiB"
                        )
                    except (OSError, ValueError) as exc:
                        result.status = "fail"
                        result.error_msg = (
                            f"{result.error_msg}\n" if result.error_msg else ""
                        ) + f"Post-lane cache cleanup failed: {exc}"
        else:
            result = run_make_target(info, verbose=args.verbose, prior_results=results)
        result.execution_kind = "make"
        result.execution_id = info["target"]
        result.execution_args = [str(arg) for arg in info.get("args", [])]
        if gap:
            check_replayed_cases(result, gap["case_ids"])
        results.append(result)

        status_icon = {"pass": "✓", "fail": "✗", "skip": "○", "timeout": "⏱"}[result.status]
        print(f"{status_icon} ({result.duration_sec:.1f}s)")

    # Run benchmarks
    for i, bench_key in enumerate(bench_targets_to_run, 1):
        info = BENCH_TARGETS[bench_key]
        print(f"  [bench {i}/{len(bench_targets_to_run)}] {info['name']}...", end=" ", flush=True)
        result = run_make_target(info, verbose=args.verbose)
        result.execution_kind = "make"
        result.execution_id = info["target"]
        result.execution_args = [str(arg) for arg in info.get("args", [])]
        results.append(result)

        status_icon = {"pass": "✓", "fail": "✗", "skip": "○", "timeout": "⏱"}[result.status]
        perf_str = f" {result.perf_metric:.1f} {result.perf_unit}" if result.perf_metric else ""
        print(f"{status_icon} ({result.duration_sec:.1f}s){perf_str}")

    # Compare with baseline
    compare_with_baseline(results, baseline)

    # Print summary
    exit_code = print_summary(results, start_time)

    # Save JSON if requested
    if args.json:
        evidence = save_json_report(results, Path(args.json), start_time, selection=selection)
        if args.reviewed_oracles:
            report = Path(args.json).resolve()
            audit = subprocess.run([
                sys.executable, str(ROOT / "scripts/audit_kernel_oracles.py"),
                "--report", str(report), "--require-reviewed",
                "--out", str(report.with_suffix(".audit.json")),
            ], cwd=ROOT, check=False)
            if audit.returncode:
                exit_code = 1
        if args.capability_components:
            passed = {case["id"] for case in evidence["cases"] if case["status"] == "pass"}
            missing = required.keys() - passed
            if missing or evidence["errors"]:
                print("Unproven capabilities:", sorted(missing), evidence["errors"])
                exit_code = 1
    if args.markdown:
        save_markdown_report(results, Path(args.markdown), start_time)

    missing_execution = args.require_executed and any(
        r.status == "skip" or any(c.status == "not_tested" and c.evidence_kind == "test_execution"
                                  for c in r.sub_tests) for r in results)
    if args.save_baseline:
        try:
            if missing_execution:
                raise ValueError("missing required execution")
            save_baseline(results)
        except (OSError, ValueError) as exc:
            print(f"Baseline unchanged: {exc}", file=sys.stderr)
            return 1

    # --no-fail: always return 0 for CI warning mode
    if args.no_fail:
        return 0
    return 1 if missing_execution else exit_code


if __name__ == "__main__":
    sys.exit(main())
