"""Stage a Linux scratch image from a trusted, locally built CKE text host."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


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


def stage(host, output):
    # Only inspect our own host executable. Never invoke ldd on a supplied model.
    libraries = dependencies(subprocess.check_output(["ldd", str(host.resolve())], text=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        context = Path(tmp) / "context"
        root = context / "root"
        root.mkdir(parents=True)
        shutil.copyfile(host, root / "ck-host-v8")
        (root / "ck-host-v8").chmod(0o555)
        for name, source in libraries.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            target.chmod(0o555)
        shutil.copyfile(Path(__file__).with_name("Dockerfile"), context / "Dockerfile")
        context.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, default=Path("build/ck-host-v8"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stage(args.host, args.out)
