"""Reject newly introduced calls to legacy serving from non-test launchers."""
import argparse
from collections import Counter
from pathlib import PurePosixPath
import re
import subprocess


# The Python listener inventory checks definitions. Also check references from
# wrappers that can start an existing server without defining a new listener.
LEGACY = re.compile(
    r"\b(?:ck_serve_v8|ck_chat_completions_v8|uvicorn|gunicorn|hypercorn)\b"
    r"|@\w+\.(?:route|get|post|put|patch|delete|websocket)\s*\("
    r"|\bserver[./](?:main|live|decision[./]native_server)\b"
    r"|\bck_resident(?:\.py)?\b[^\n]*\bserve\b"
    r"|\bpython[0-9.]*\s+-m\s+http\.server\b"
)


def sites(path, source):
    file = PurePosixPath(path)
    if file.suffix not in {"", ".c", ".h", ".cpp", ".py", ".sh", ".bash", ".mk",
                           ".service", ".yaml", ".yml", ".toml"}:
        return Counter()
    if path.startswith(("tests/", "server/tests/", "unittest/")) or file.name.startswith("test_"):
        return Counter()
    hits = Counter()
    for line in source.splitlines():
        code = line.strip()
        if code.startswith(("# ", "//", "*")):
            continue
        # Native parity tools may compare private reference formatting helpers.
        if (path.startswith("server/native/") and
                re.fullmatch(r"from server\.live import _\w+", code)):
            continue
        for match in LEGACY.finditer(code):
            hits[match.group()] += 1
    return hits


def git(*args):
    return subprocess.check_output(["git", *args])


def audit(base, head):
    entries = git("diff", "--raw", "--no-abbrev", "--no-renames", "--diff-filter=AMT",
                  "-z", base, head).decode().split("\0")
    fields = iter(entries[:-1])
    for meta, path in zip(fields, fields, strict=True):
        old_mode, mode, before, after, _ = meta.split()
        if not mode.startswith("100"):
            continue
        def read(oid):
            return git("cat-file", "blob", oid).decode(errors="replace")
        previous = sites(path, read(before)) if old_mode.startswith(":100") else Counter()
        for name in sites(path, read(after)) - previous:
            yield f"{path!r} adds a Python serving reference {name!r}. Use ck-host-v8."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head")
    args = parser.parse_args()
    errors = list(audit(args.base, args.head))
    if errors:
        raise SystemExit("\n".join(errors))
