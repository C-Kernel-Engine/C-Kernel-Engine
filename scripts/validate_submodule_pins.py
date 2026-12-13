#!/usr/bin/env python3
"""Validate that submodule gitlinks are reachable on their configured remotes."""

from __future__ import annotations

import argparse
import configparser
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path


def clean_git_env() -> dict[str, str]:
    """Drop hook-local Git env so `git -C submodule` resolves that repo."""
    env = os.environ.copy()
    proc = subprocess.run(
        ["git", "rev-parse", "--local-env-vars"],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )
    if proc.returncode == 0:
        for name in proc.stdout.splitlines():
            env.pop(name.strip(), None)
    return env


GIT_ENV = clean_git_env()


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        check=check,
        text=True,
        capture_output=True,
        env=GIT_ENV,
    )


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run(["git", "-C", str(repo), *args], check=check)


def normalize_url(url: str) -> str:
    text = url.strip()
    if text.endswith(".git"):
        text = text[:-4]
    text = text.rstrip("/").replace("git@github.com:", "https://github.com/")
    return text.replace("github.com/ggerganov/llama.cpp", "github.com/ggml-org/llama.cpp")


def parse_gitmodules(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")
    rows: list[dict[str, str]] = []
    for section in parser.sections():
        if not section.startswith("submodule "):
            continue
        rows.append(
            {
                "name": section[len("submodule ") :].strip().strip('"'),
                "path": parser.get(section, "path"),
                "url": parser.get(section, "url"),
                "release": parser.get(section, "ckeRelease", fallback=""),
            }
        )
    return rows


def pinned_gitlink_sha(repo_root: Path, treeish: str, submodule_path: str) -> str:
    proc = git(repo_root, "ls-tree", treeish, submodule_path)
    line = proc.stdout.strip()
    if not line:
        raise RuntimeError(f"submodule path not present in HEAD: {submodule_path}")
    parts = line.split()
    if len(parts) < 3 or parts[1] != "commit":
        raise RuntimeError(f"path is not a gitlink in HEAD: {submodule_path}")
    return parts[2]


def resolve_remote_name(submodule_dir: Path, expected_url: str) -> str:
    remotes = [line.strip() for line in git(submodule_dir, "remote").stdout.splitlines() if line.strip()]
    if not remotes:
        raise RuntimeError(f"{submodule_dir}: no git remotes configured")
    expected = normalize_url(expected_url)
    for remote in remotes:
        url = git(submodule_dir, "remote", "get-url", remote).stdout.strip()
        if normalize_url(url) == expected:
            return remote
    raise RuntimeError(f"{submodule_dir}: no remote matches {expected_url}")


def fetch_remote_refs(submodule_dir: Path, remote: str) -> None:
    proc = git(submodule_dir, "fetch", "--quiet", "--tags", "--prune", remote, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"git fetch {remote} failed"
        raise RuntimeError(f"{submodule_dir}: {detail}")


def collect_containing_refs(submodule_dir: Path, sha: str, remote: str) -> list[str]:
    branch_proc = git(
        submodule_dir,
        "for-each-ref",
        f"--contains={sha}",
        f"refs/remotes/{remote}",
        "--format=%(refname:short)",
    )
    tag_proc = git(
        submodule_dir,
        "for-each-ref",
        f"--contains={sha}",
        "refs/tags",
        "--format=tag:%(refname:short)",
    )
    containing = [line.strip() for line in branch_proc.stdout.splitlines() if line.strip()]
    containing.extend(line.strip() for line in tag_proc.stdout.splitlines() if line.strip())
    return containing


def release_sha(url: str, release: str) -> str:
    if not re.fullmatch(r"v[0-9]+(?:[.][0-9]+){2}", release):
        raise ValueError(f"invalid oracle release {release!r}")
    ref = "refs/tags/" + release
    result = run(["git", "ls-remote", "--exit-code", "--", url, ref, ref + "^{}"])
    refs = {name: sha for sha, name in (line.split() for line in result.stdout.splitlines())}
    return refs.get(ref + "^{}") or refs[ref]


def runtime_pin(root: Path, runtime: str) -> dict[str, str]:
    """Require a checked-out, clean source matching the committed gitlink."""
    if git(root, "diff", "HEAD", "--", ".gitmodules").stdout:
        raise ValueError("uncommitted runtime pin configuration")
    item = next(row for row in parse_gitmodules(root / ".gitmodules") if row["name"] == runtime)
    ok, message = validate_submodule(root, "HEAD", item, fetch=False)
    if not ok:
        raise ValueError(message)
    return {"source_sha": pinned_gitlink_sha(root, "HEAD", item["path"]),
            "release": item["release"], "url": item["url"]}


def validate_submodule(repo_root: Path, treeish: str, item: dict[str, str], fetch: bool) -> tuple[bool, str]:
    submodule_dir = repo_root / item["path"]
    sha = pinned_gitlink_sha(repo_root, treeish, item["path"])

    release = item.get("release")
    if release and fetch:
        actual = release_sha(item["url"], release)
        if actual != sha:
            return False, f"{item['path']}: {release} resolves to {actual}, expected {sha}"
        # Optional comparison sources need not be cloned for unrelated pushes.
        return True, f"{item['path']}: {release} points to {sha}"
    if not (submodule_dir / ".git").exists():
        return False, f"{item['path']}: run git submodule update --init -- {item['path']}"
    if release:
        resolve_remote_name(submodule_dir, item["url"])
        if git(submodule_dir, "rev-parse", "HEAD").stdout.strip() != sha:
            return False, f"{item['path']}: checkout differs from {sha}"
        if git(submodule_dir, "status", "--porcelain", "--ignore-submodules=none").stdout:
            return False, f"{item['path']}: dirty oracle source"
        return True, f"{item['path']}: clean checkout at {sha}"

    if git(submodule_dir, "cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode != 0:
        return False, f"{item['path']}: pinned commit {sha} is missing locally"

    remote = resolve_remote_name(submodule_dir, item["url"])
    if fetch:
        fetch_remote_refs(submodule_dir, remote)

    containing = collect_containing_refs(submodule_dir, sha, remote)
    if not containing:
        return False, (
            f"{item['path']}: pinned commit {sha} is not contained in any fetched ref from "
            f"{remote} ({item['url']})"
        )
    preview = ", ".join(containing[:3])
    if len(containing) > 3:
        preview += ", ..."
    return True, f"{item['path']}: {sha[:12]} reachable via {preview}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--treeish", default="HEAD", help="Commit/tree to validate (default: HEAD)")
    parser.add_argument("--no-fetch", action="store_true", help="Use existing remote-tracking refs without fetching")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    # Validate the configuration of the pushed commit even when another branch
    # is checked out locally.
    with TemporaryDirectory() as tmp:
        config = Path(tmp) / ".gitmodules"
        if git(repo_root, "ls-tree", args.treeish, ".gitmodules").stdout:
            config.write_text(git(repo_root, "show", f"{args.treeish}:.gitmodules").stdout)
        items = parse_gitmodules(config)
    if not items:
        print("No submodules configured.")
        return 0

    failures = 0
    for item in items:
        try:
            ok, message = validate_submodule(repo_root, args.treeish, item, fetch=not args.no_fetch)
        except Exception as exc:
            ok = False
            message = f"{item['path']}: {exc}"
        prefix = "OK" if ok else "FAIL"
        print(f"[{prefix}] {message}")
        if not ok:
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
