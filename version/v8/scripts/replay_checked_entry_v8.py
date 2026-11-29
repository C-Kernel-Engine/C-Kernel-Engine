#!/usr/bin/env python3
"""Replay one checked entry in an isolated native process and compare named buffers."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from audit_checked_entry_v8 import audit

ROOT = Path(__file__).resolve().parents[3]


def isolated_request(bundle, arena, pinned_identity, work):
    identity_file = bundle / "build-identity.json"
    identity = json.loads(identity_file.read_bytes())
    receipt = audit(bundle, pinned_identity)
    graph = json.loads((bundle / "circuit.json").read_bytes())
    entry = graph["native_entry"]
    if [p["c_type"] for p in entry["params"]] != ["uint8_t *", "size_t"]:
        raise ValueError("replay requires (uint8_t *, size_t) entry")
    if len(arena) != json.loads((bundle / "layout.json").read_bytes())["memory"]["arena"]["total_size"]:
        raise ValueError("input arena length disagrees with layout")
    root = work / "deploy"
    root.mkdir()
    library = root / "generated.so"
    shutil.copyfile(bundle / "generated.so", library)
    if hashlib.sha256(library.read_bytes()).hexdigest() != receipt["library_sha256"]:
        raise ValueError("deployment library hash mismatch")
    subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", f"-DENTRY={entry['function']}",
                    f"-DARENA_BYTES={len(arena)}", '-DEXPECTED_ID="' + identity["build_identity_sha256"] + '"',
                    ROOT / "version/v8/testing/checked_arena_probe.c", "-L.", "-Wl,-rpath,/", "-l:generated.so",
                    "-o", "probe"], cwd=root, check=True)
    # Copy only the loader and system math/C runtimes. No shell, Python or site packages.
    for binary in (root / "probe", library):
        deps = subprocess.check_output(["ldd", binary], text=True, env={"LD_LIBRARY_PATH": str(root)})
        for line in deps.splitlines():
            if line.strip() == "statically linked":
                continue
            name = line.strip().split()[0]
            if name in ("linux-vdso.so.1", "generated.so"):
                continue
            path = Path(line.split("=>")[-1].strip().split()[0])
            if not path.is_absolute() or not re.fullmatch(r"(ld-linux[^/]*|lib(c|m|pthread|dl|gcc_s)\.so\.\d+)", path.name):
                raise ValueError(f"unexpected native dependency: {line}")
            dest = root / path.relative_to("/")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            dest.chmod(0o755)
    trace = work / "native.strace"
    result = subprocess.run(["strace", "-f", "-e", "trace=process,openat", "-o", trace,
                             "/usr/bin/env", "-i", shutil.which("bwrap"), "--unshare-all", "--ro-bind", root, "/",
                             "--chdir", "/", "--", "/probe"], input=bytes(arena),
                            stdout=subprocess.PIPE, check=True)
    log = trace.read_text()
    executions = re.findall(r'^([0-9]+)\s+execve\("/probe",', log, re.M)
    if len(executions) != 1:
        raise ValueError("missing native process trace")
    lines = log.split('execve("/probe",', 1)[1].splitlines()[1:]
    child = re.compile(rf"^{executions[0]}\s+(?:execve|clone|fork|vfork)")
    if any(child.match(line) for line in lines):
        raise ValueError("unexpected process during native replay")
    if len(result.stdout) != len(arena):
        raise ValueError("native output arena size mismatch")
    return result.stdout, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--identity-sha256", required=True)
    parser.add_argument("--arena", required=True, type=Path, help="prepared native arena bytes")
    parser.add_argument("--expect", required=True, nargs=2, action="append",
                        metavar=("BUFFER", "RAW_REFERENCE"))
    parser.add_argument("--output", required=True, type=Path, help="new directory for trace and receipt")
    args = parser.parse_args()
    layout = json.loads((args.bundle / "layout.json").read_bytes())["memory"]
    arena = args.arena.read_bytes()
    if len(arena) != layout["arena"]["total_size"]:
        parser.error("input arena length disagrees with layout")
    args.output.mkdir(parents=True, exist_ok=False)
    out, receipt = isolated_request(args.bundle, arena, args.identity_sha256, args.output)
    buffers = {b["name"]: b for b in layout["activations"]["buffers"]}
    comparisons = {}
    for name, file in args.expect:
        b = buffers[name]
        ref = Path(file).read_bytes()
        if len(ref) != b["size"] or out[b["abs_offset"]:b["abs_offset"] + len(ref)] != ref:
            raise ValueError(f"{name}: output disagrees with reference")
        comparisons[name] = hashlib.sha256(ref).hexdigest()
    receipt.update(arena_sha256=hashlib.sha256(arena).hexdigest(), reference_sha256=comparisons,
                   native_replay="matched")
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
