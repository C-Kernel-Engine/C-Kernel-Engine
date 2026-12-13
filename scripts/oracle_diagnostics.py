"""Check a pinned runtime and stage its diagnostic patches outside the gitlink."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True,
                                   stderr=subprocess.PIPE).strip()


def prepare(root, runtime, stage=False, require_patch=False):
    if not runtime or Path(runtime).name != runtime or runtime == "..":
        raise ValueError("expected a single oracle name")
    path = f"third_party/oracles/{runtime}"
    repo = root / path
    if not (repo / ".git").exists():
        raise ValueError(f"run git submodule update --init -- {path}")
    entry = git(root, "ls-tree", "HEAD", "--", path).split()
    if entry[:2] != ["160000", "commit"] or git(repo, "rev-parse", "HEAD") != entry[2]:
        raise ValueError(f"{path} does not match the HEAD gitlink")
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"{path} has modified tracked sources")
    folder = root / "third_party/diagnostics" / runtime
    patches = sorted(folder.glob("*.patch"))
    if (stage or require_patch) and not patches:
        raise ValueError(f"no active patches in {folder}")
    if not patches:
        return repo
    # A local clone reads committed files only, even if upstream ignores build outputs.
    build = root / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as scratch:
        target = Path(scratch) / "checkout"
        git(root, "clone", "-q", "--local", "--no-checkout", str(repo), str(target))
        git(target, "checkout", "-q", "--detach", entry[2])
        hashes = {}
        for patch in patches:
            git(target, "apply", "--check", str(patch))
            git(target, "apply", str(patch))
            hashes[patch.name] = hashlib.sha256(patch.read_bytes()).hexdigest()
        if stage:
            (target / "cke-diagnostics.json").write_text(json.dumps(
                {"runtime": runtime, "commit": entry[2], "patches": hashes}, indent=2) + "\n")
            return target.rename(build / f"{runtime}-{entry[2][:10]}-{Path(scratch).name}")
    return repo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime")
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--require-patch", action="store_true")
    args = parser.parse_args()
    try:
        print(prepare(Path(__file__).resolve().parents[1], args.runtime, args.stage, args.require_patch))
    except subprocess.CalledProcessError as error:
        parser.error(f"{error}: {error.stderr.strip()}")
    except ValueError as error:
        parser.error(str(error))
