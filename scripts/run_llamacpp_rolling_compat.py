#!/usr/bin/env python3
"""Probe current llama.cpp HEAD without changing CK's pinned parity oracle."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[1]
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def run(
    command: list[str],
    *,
    cwd: pathlib.Path = ROOT,
    check: bool = True,
    stdout: Any = subprocess.PIPE,
    stderr: Any = subprocess.STDOUT,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=check,
        text=True,
        stdout=stdout,
        stderr=stderr,
        env=env,
    )


def git_output(args: list[str], *, cwd: pathlib.Path = ROOT) -> str:
    return run(["git", *args], cwd=cwd).stdout.strip()


def pinned_commit() -> str:
    row = git_output(["ls-tree", "HEAD", "third_party/oracles/llama.cpp"])
    fields = row.split()
    if len(fields) < 3:
        raise RuntimeError("HEAD does not contain a llama.cpp gitlink")
    return fields[2]


def remote_commit(ref: str) -> str:
    if re.fullmatch(r"[0-9a-fA-F]{40}", ref):
        # git ls-remote lists refs, not arbitrary reachable commits. The
        # fetch in clone_for_probe verifies an explicitly pinned object.
        return ref.lower()
    rows = git_output(["ls-remote", LLAMA_REPO, ref]).splitlines()
    if not rows:
        raise RuntimeError(f"llama.cpp ref not found: {ref}")
    return rows[0].split()[0]


def clone_for_probe(path: pathlib.Path, rolling: str, pinned: str) -> None:
    if (path / ".git").exists():
        current = git_output(["rev-parse", "HEAD"], cwd=path)
        has_pin = run(["git", "cat-file", "-e", pinned], cwd=path, check=False).returncode == 0
        if current == rolling and has_pin:
            return
    shutil.rmtree(path, ignore_errors=True)
    run(["git", "clone", "--filter=blob:none", "--no-checkout", LLAMA_REPO, str(path)])
    run(["git", "fetch", "origin", rolling, pinned], cwd=path)
    run(["git", "checkout", "--detach", rolling], cwd=path)


def patch_status(probe: pathlib.Path, relative_path: str) -> dict[str, Any]:
    patch = ROOT / relative_path
    if not patch.exists():
        return {"path": relative_path, "status": "missing"}
    result = run(
        ["git", "apply", "--check", str(patch)],
        cwd=probe,
        check=False,
    )
    return {
        "path": relative_path,
        "status": "applies" if result.returncode == 0 else "incompatible",
        "detail": result.stdout.strip()[-2000:],
    }


def compatibility_status(phases: dict[str, Any]) -> str:
    """Require both numerical and executable capture compatibility."""
    required = ("quantizer_profile", "ck_build", "quick_parity", "fp16_attention", "fp16_gemm", "production_graph_parity", "mtmd_adapter_build", "xray_callback")
    for phase_name in required:
        status = phases.get(phase_name, {}).get("status")
        if status in {"fail", "error"}:
            return "fail"
    if any(phases.get(phase_name, {}).get("status") != "pass" for phase_name in required):
        return "incomplete"
    return "pass"


def upstream_delta(probe: pathlib.Path, pinned: str, rolling: str, limit: int) -> tuple[int, list[dict[str, str]]]:
    count = int(git_output(["rev-list", "--count", f"{pinned}..{rolling}"], cwd=probe))
    lines = git_output(
        ["log", f"--max-count={limit}", "--format=%H%x09%s", f"{pinned}..{rolling}"],
        cwd=probe,
    ).splitlines()
    commits = []
    for line in lines:
        sha, _, subject = line.partition("\t")
        commits.append({"commit": sha, "subject": subject})
    return count, commits


def write_report(path: pathlib.Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantizer_profile(probe: pathlib.Path) -> dict[str, Any]:
    """Reject missing evidence or a stale build with implicit contraction."""
    path = probe / "build" / "compile_commands.json"
    if not path.is_file():
        return {"status": "fail", "reason": "missing compile_commands.json"}
    entries = [row for row in json.loads(path.read_text(encoding="utf-8"))
               if pathlib.Path(row["file"]).name == "ggml-quants.c"]
    if len(entries) != 1:
        return {"status": "fail", "reason": f"expected one ggml-quants.c entry, found {len(entries)}"}
    argv = shlex.split(entries[0]["command"])
    flags = [flag for flag in argv if flag.startswith("-ffp-contract=")]
    return {"status": "pass" if flags and flags[-1] == "-ffp-contract=off" else "fail",
            "source": "ggml-quants.c", "command": entries[0]["command"]}


def parse_quick_log(path: pathlib.Path) -> dict[str, Any]:
    text = ANSI_RE.sub("", path.read_text(encoding="utf-8", errors="replace"))
    summaries = re.findall(r"Passed:\s+(\d+)\s+Failed:\s+(\d+)\s+Skipped:\s+(\d+)", text)
    performance = []
    for speedup, ck_gflops, llama_gflops in re.findall(
        r"Average CK/llama\.cpp speedup:\s+([0-9.]+)x.*?"
        r"Average CK GFLOPS:\s+([0-9.]+).*?"
        r"Average llama\.cpp GFLOPS:\s+([0-9.]+)",
        text,
        flags=re.DOTALL,
    ):
        performance.append(
            {
                "ck_over_llama_speedup": float(speedup),
                "ck_gflops": float(ck_gflops),
                "llama_gflops": float(llama_gflops),
            }
        )
    result: dict[str, Any] = {"performance_summaries": performance}
    if summaries:
        passed, failed, skipped = summaries[-1]
        result["smoketest"] = {"passed": int(passed), "failed": int(failed), "skipped": int(skipped)}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="Rolling llama.cpp ref to probe")
    parser.add_argument("--output-dir", type=pathlib.Path, default=ROOT / "build" / "llamacpp_rolling")
    parser.add_argument("--commit-limit", type=int, default=50)
    parser.add_argument("--resolve-only", action="store_true", help="Resolve and inspect upstream without building")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    probe = output_dir / "llama.cpp"
    report_path = output_dir / "report.json"
    pinned = pinned_commit()
    rolling = remote_commit(args.ref)
    report: dict[str, Any] = {
        "schema_version": 2,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cke_commit": git_output(["rev-parse", "HEAD"]),
        "llama_cpp": {"repository": LLAMA_REPO, "pinned_commit": pinned, "rolling_commit": rolling},
        "authoritative_oracle_changed": False,
        "status": "running",
        "phases": {},
    }

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        clone_for_probe(probe, rolling, pinned)
        count, commits = upstream_delta(probe, pinned, rolling, args.commit_limit)
        report["llama_cpp"]["commits_ahead_of_pin"] = count
        report["llama_cpp"]["recent_delta"] = commits
        patches = [
            patch_status(probe, "third_party/diagnostics/llama.cpp/ggml-cpu-trace.patch"),
        ]
        patch_drift = any(item["status"] != "applies" for item in patches)
        report["phases"]["patch_compatibility"] = {
            "status": "warn" if patch_drift else "pass",
            "blocking": False,
            "reason": (
                "Optional CPU trace patch drifted; public callback "
                "execution is checked separately."
                if patch_drift
                else "Optional patches still apply cleanly."
            ),
            "patches": patches,
        }

        if args.resolve_only:
            report["phases"]["quick_parity"] = {"status": "skip", "reason": "resolve-only"}
            report["status"] = "incomplete"
            write_report(report_path, report)
            print(report_path)
            return 0

        log_path = output_dir / "quick-parity.log"
        build_log_path = output_dir / "ck-build.log"
        environment = os.environ.copy()
        environment["LLAMA_CPP_COMMIT"] = rolling
        environment["LLAMA_CPP_DIR"] = str(probe)
        environment["Q4Q6_LLAMA_CPP_DIR"] = str(probe)
        environment["CK_LLAMA_CPP_ROOT"] = str(probe)
        environment["V8_QWEN3VL_ENCODER_PARITY_LLAMA_CPP_ROOT"] = str(probe)
        environment["LD_LIBRARY_PATH"] = str(probe / "build/bin") + os.pathsep + environment.get("LD_LIBRARY_PATH", "")
        environment.setdefault("PYTHON_BIN", str(ROOT / ".venv" / "bin" / "python"))
        with build_log_path.open("w", encoding="utf-8") as log:
            build_result = run(
                ["make", "build/libckernel_engine.so", "build/libck_parity.so"],
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        report["phases"]["ck_build"] = {
            "status": "pass" if build_result.returncode == 0 else "fail",
            "returncode": build_result.returncode,
            "log": str(build_log_path),
        }
        if build_result.returncode != 0:
            report["phases"]["quick_parity"] = {"status": "skip", "reason": "CK build failed"}
            report["status"] = "fail"
            write_report(report_path, report)
            print(report_path)
            return 1
        with log_path.open("w", encoding="utf-8") as log:
            result = run(
                [str(ROOT / "scripts" / "run_parity_smoketest.sh"), "--quick", "--require-kernel-parity",
                 "--reference-quantization"],
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        report["phases"]["quantizer_profile"] = quantizer_profile(probe)
        report["phases"]["quick_parity"] = {
            "status": "pass" if result.returncode == 0 else "fail",
            "returncode": result.returncode,
            "log": str(log_path),
            "summary": parse_quick_log(log_path),
        }
        graph_log_path = output_dir / "production-graph-parity.log"
        with graph_log_path.open("w", encoding="utf-8") as log:
            graph = run(
                ["make", "test-q4q6-llama-production-native"],
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        report["phases"]["production_graph_parity"] = {
            "status": "pass" if graph.returncode == 0 else "fail",
            "returncode": graph.returncode,
            "log": str(graph_log_path),
        }
        for phase, target in (("fp16_attention", "test-fp32-input-attention"),
                              ("fp16_gemm", "test-fp32-input-gemm")):
            path = output_dir / f"{phase}.log"
            with path.open("w", encoding="utf-8") as log:
                result = run(["make", target], check=False, stdout=log,
                             stderr=subprocess.STDOUT, env=environment)
            report["phases"][phase] = {
                "status": "pass" if result.returncode == 0 else "fail",
                "returncode": result.returncode,
                "log": str(path),
            }
        adapter_log_path = output_dir / "mtmd-adapter.log"
        with adapter_log_path.open("w", encoding="utf-8") as log:
            adapter = run(
                [environment["PYTHON_BIN"], "tests/test_v8_mtmd_clip_shim_build.py"],
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        report["phases"]["mtmd_adapter_build"] = {
            "status": "pass" if adapter.returncode == 0 else "fail",
            "returncode": adapter.returncode,
            "log": str(adapter_log_path),
        }
        capture_model = environment.get("CK_LLAMA_ROLLING_CAPTURE_MODEL", "")
        if capture_model and pathlib.Path(capture_model).is_file():
            capture_log_path = output_dir / "xray-callback.log"
            with capture_log_path.open("w", encoding="utf-8") as log:
                capture = run(
                    [
                        environment["PYTHON_BIN"], "scripts/test_llamacpp_xray_callback_v8.py",
                        "--model", capture_model,
                        "--llama-root", str(probe),
                        "--expected-commit", rolling,
                        "--output-dir", str(output_dir / "xray-callback"),
                    ],
                    check=False,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                )
            report["phases"]["xray_callback"] = {
                "status": "pass" if capture.returncode == 0 else "fail",
                "returncode": capture.returncode,
                "log": str(capture_log_path),
                "report": str(output_dir / "xray-callback" / "report.json"),
            }
        else:
            report["phases"]["xray_callback"] = {
                "status": "incomplete",
                "reason": "CK_LLAMA_ROLLING_CAPTURE_MODEL is missing or unavailable",
            }
        report["status"] = compatibility_status(report["phases"])
    except Exception as exc:  # Preserve diagnostics even when upstream changes break setup.
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"

    write_report(report_path, report)
    print(report_path)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
