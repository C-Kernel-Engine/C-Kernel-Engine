"""Check a Linux executable and a declared data-only payload in an empty root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time


# Undefined wrappers make a live plugin lookup a link error. Unused provider
# sections are discarded, never replaced with stubs or fallback arithmetic.
STATIC_LINK_FLAGS = ["-static", "-Wl,--gc-sections",
                     "-Wl,--wrap=dlopen,--wrap=dlsym,--wrap=dlclose,--wrap=dlmopen"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_static(executable):
    # Inspect program headers even when the ELF section table has been stripped.
    report = subprocess.run(["readelf", "-Wld", str(executable.absolute())],
                            capture_output=True, text=True, env={"LC_ALL": "C"}, check=True)
    if (report.stderr or not re.search(r"^\s*LOAD\s", report.stdout, re.M) or
            re.search(r"^\s*(INTERP|DYNAMIC)\s|\(NEEDED\)", report.stdout, re.M)):
        raise ValueError("expected a static ELF without interpreter or dynamic segment")


def certify(executable, assets, stdin, expected, *, timeout=600):
    """Run exact byte comparisons twice with fresh namespaces and no host mounts."""
    if not expected or not stdin:
        raise ValueError("nonempty input and independent expected output required")
    if executable.is_symlink() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("expected a regular executable")
    check_static(executable)
    files = [executable, *assets]
    if len({p.name for p in files}) != len(files):
        raise ValueError("duplicate deployment filename")
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--cap-drop", "ALL"]
    hashes = {}
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise ValueError("deployment files must be regular files")
        if path != executable:
            with path.open("rb") as f:
                if f.read(4).startswith((b"\x7fELF", b"#!")):
                    raise ValueError("only data assets may accompany the executable")
        hashes[path.name] = digest(path)
        # Relocate the files without duplicating multi-GB arenas. Do not mount
        # the source directory, /proc, /sys, /dev, the toolchain or host libraries.
        cmd += ["--ro-bind", str(path.absolute()), "/bundle/" + path.name]
    cmd += ["--chdir", "/bundle", "--remount-ro", "/", "--", "/bundle/" + executable.name]
    elapsed = []
    for run in (1, 2):
        start = time.monotonic()
        result = subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout, env={})
        elapsed.append(time.monotonic() - start)
        if result.returncode:
            raise RuntimeError(f"isolated run {run} failed ({result.returncode}): "
                               + result.stderr[-1024:].decode(errors="replace"))
        if result.stdout != expected:
            raise ValueError(f"output mismatch on isolated run {run}")
    return {"schema": "cke.independent-deployment.v1", "status": "pass",
            "machine": platform.machine(), "kernel": platform.release(),
            "executable": executable.name, "files_sha256": hashes,
            "stdin_sha256": hashlib.sha256(stdin).hexdigest(),
            "stdout_sha256": hashlib.sha256(expected).hexdigest(),
            "isolated_seconds": elapsed}


def check_deployment(name, deployment):
    if deployment is None:
        return {"status": "unverified", "reason": "no deployment package and reference supplied"}
    packages, references = deployment
    directory = packages / name
    reference = references / name
    try:
        return certify(directory / "run", sorted((directory / "assets").glob("*")),
                       (reference / "stdin").read_bytes(), (reference / "stdout").read_bytes())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return {"status": "fail", "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--asset", type=Path, action="append", default=[])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    # Never leave an old pass in place. Refuse to overwrite any prior evidence.
    with args.report.open("x") as out:
        try:
            report = certify(args.executable, args.asset, args.input.read_bytes(),
                             args.expected.read_bytes(), timeout=args.timeout)
        except Exception:
            json.dump({"schema": "cke.independent-deployment.v1", "status": "fail"}, out)
            raise
        json.dump(report, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
