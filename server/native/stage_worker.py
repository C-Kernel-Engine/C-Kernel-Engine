"""Stage a Linux scratch image from a trusted, locally built CKE text host."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def check_native_payload(root, *, model_bundle=False):
    """Check staged files before running even the loader probe."""
    for path in root.rglob("*"):
        if path.is_symlink():
            # The compiler also emits this compatibility name for libmodel.
            # Its sibling target must itself pass the complete scan.
            if (model_bundle and path == root / "ck-kernel-inference.so"
                    and path.readlink() == Path("libmodel.so")
                    and (root / "libmodel.so").is_file()
                    and not (root / "libmodel.so").is_symlink()):
                continue
            raise ValueError(f"linked worker asset: {path.name}")
        if path.is_dir():
            if path.name.lower() in {"__pycache__", "site-packages", "dist-packages"}:
                raise ValueError(f"Python runtime directory: {path.name}")
            continue
        if (not path.is_file() or path.suffix.lower() in {".py", ".pyc", ".pyo", ".pyz", ".whl", ".egg", ".pyd"}
                or re.match(r"^(libpython|python(?:[0-9.]+)?$)", path.name, re.I)):
            raise ValueError(f"non-native worker asset: {path.name}")
        with path.open("rb") as handle:
            magic = handle.read(4)
        if magic == b"\x7fELF":
            dynamic = subprocess.check_output(["readelf", "-dW", path])
            symbols = subprocess.check_output(["readelf", "--dyn-syms", "--wide", path])
            if b"libpython" in dynamic.lower() or re.search(rb"\b(?:PyInit_|_?Py_|_?Py[A-Z]\w*_)", symbols):
                raise ValueError(f"Python dependency: {path.name}")
        elif magic.startswith(b"#!") or path.stat().st_mode & 0o111:
            raise ValueError(f"non-native executable: {path.name}")


def dependencies(output):
    """Collect the ELF loader and named libraries, rejecting unresolved entries."""
    result = {}
    for line in output.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith(("linux-vdso.", "linux-gate.")):
            continue
        if len(fields) == 2 and fields[0].startswith(("/lib/", "/lib64/")):
            source = Path(fields[0])
            dest = source.relative_to("/")
        elif len(fields) == 4 and fields[1] == "=>" and fields[2].startswith("/"):
            if "/" in fields[0]:
                raise ValueError(f"invalid library name: {fields[0]}")
            if fields[0] == "libckernel_tokenizer.so":
                continue  # Load the model's tokenizer from the verified bundle.
            source = Path(fields[2])
            dest = Path("runtime") / fields[0]
        else:
            raise ValueError(f"unresolved or unsupported dependency: {line}")
        if dest.is_absolute() or ".." in dest.parts or dest in result:
            raise ValueError(f"invalid dependency destination: {dest}")
        result[dest] = source
    if not any(name.parts[0] in ("lib", "lib64") for name in result):
        raise ValueError("missing Linux dynamic loader")
    return result


def stage(host, output, *, control=False, report=None):
    # Only inspect our own host executable. Never invoke ldd on a supplied model.
    libraries = dependencies(subprocess.check_output(["ldd", str(host.resolve(strict=True))], text=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        context = Path(tmp) / "context"
        root = context / "root"
        root.mkdir(parents=True)
        executable = root / ("node-adapter" if control else "ck-host-v8")
        shutil.copyfile(host, executable)
        executable.chmod(0o555)
        if report is not None:
            shutil.copyfile(report, root / "ir_report.html")
        for name, source in libraries.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            target.chmod(0o555)
        shutil.copyfile(Path(__file__).with_name("Dockerfile.control" if control else "Dockerfile"), context / "Dockerfile")
        check_native_payload(root)
        context.rename(output)


def stage_release(host, adapter, bundle):
    """Package two trusted builder binaries beside a completed model run."""
    output = bundle / "deployment"
    if output.exists():
        raise FileExistsError(output)
    report = bundle / "ir_report.html"
    if not report.stat().st_size:
        raise ValueError("empty IR visualizer")
    if host.read_bytes() != (bundle / "ck-host-v8").read_bytes():
        raise ValueError("host differs from the one in the model release")
    check_native_payload(bundle, model_bundle=True)
    with tempfile.TemporaryDirectory(dir=bundle) as tmp:
        release = Path(tmp) / "release"
        stage(host, release / "worker", report=report)
        stage(adapter, release / "control", control=True)
        contract = Path(__file__).resolve().parents[1] / "control/contract.json"
        shutil.copyfile(contract, release / "contract.json")
        manifest = {
            "schema": "cke.deployment.v1",
            "worker": {"executable": "worker/root/ck-host-v8",
                       "report": "worker/root/ir_report.html",
                       "bundle_mount": "/bundle", "transport": "http-loopback"},
            "control": {"executable": "control/root/node-adapter",
                        "contract": "contract.json", "transport": "zmq-loopback",
                        "read_only": True},
            "bundle_checksums_sha256": hashlib.sha256((bundle / "SHA256SUMS").read_bytes()).hexdigest(),
        }
        (release / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        paths = sorted(p for p in release.rglob("*") if p.is_file())
        with (release / "SHA256SUMS").open("w") as f:
            for path in paths:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                f.write(f"{digest}  {path.relative_to(release)}\n")
        release.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, default=Path("build/ck-host-v8"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="generic worker context only")
    mode.add_argument("--bundle", type=Path, help="stage a model release with report and control adapter")
    parser.add_argument("--adapter", type=Path, default=Path("server/control/node-adapter"))
    args = parser.parse_args()
    if args.bundle:
        stage_release(args.host, args.adapter, args.bundle)
    else:
        stage(args.host, args.out)
