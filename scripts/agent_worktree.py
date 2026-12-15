#!/usr/bin/env python3
"""Run a foreground validation in a disposable detached checkout."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from idle_nightly_coordinator import ROOT, atomic_json, git_output, retire_worktree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--scratch-root", type=Path, default=Path.home() / ".cache/cke/worktrees")
    parser.add_argument("--evidence-root", type=Path,
                        default=Path.home() / ".local/state/cke/validation")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a command after --")
    commit = git_output(ROOT, "rev-parse", "--verify", "--end-of-options", args.ref + "^{commit}")
    args.evidence_root.mkdir(parents=True, exist_ok=True)
    evidence = Path(tempfile.mkdtemp(prefix=commit[:12] + "-", dir=args.evidence_root)).resolve()
    args.scratch_root.mkdir(parents=True, exist_ok=True)
    parent = Path(tempfile.mkdtemp(prefix="cke-validation-", dir=args.scratch_root)).resolve()
    checkout = parent / "src"
    record = {"commit": commit, "checkout": str(checkout), "cleanup": "pending"}
    print(f"Evidence in {evidence}", file=sys.stderr, flush=True)
    atomic_json(evidence / "run.json", record)
    try:
        subprocess.run(["git", "worktree", "add", "--detach", str(checkout), commit],
                       cwd=ROOT, check=True)
        with (evidence / "output.log").open("wb") as log:
            result = subprocess.run(command, cwd=checkout, env=dict(os.environ, CK_EVIDENCE_DIR=str(evidence)),
                                    stdout=log, stderr=subprocess.STDOUT)
        record["exit_code"] = result.returncode
        return result.returncode if result.returncode >= 0 else 128 - result.returncode
    finally:
        if (checkout / ".git").is_file():
            record["cleanup"] = retire_worktree(ROOT, checkout, commit)
        if not checkout.exists() and record["cleanup"] == "pending":
            record["cleanup"] = "checkout unavailable"
        if not any(parent.iterdir()):
            parent.rmdir()
        atomic_json(evidence / "run.json", record)
        print(f"{checkout} {record['cleanup']}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
