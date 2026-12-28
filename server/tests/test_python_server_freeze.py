"""Freeze legacy Python serving while C replaces the compatibility runtime."""

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
LEDGER = "server/python-serving-freeze.json"
# These are development tools and tests. Never put request handling in them.
TOOLS = {"examples", "native", "control", "training"}
CLIENTS = {"harness_repeatability.py", "session_image_audit.py"}


def imports_server(path):
    frameworks = {"fastapi", "uvicorn", "starlette", "flask", "http.server", "wsgiref.simple_server"}
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        names = [name for name in names if name != "fastapi.testclient"]
        if any(name == f or name.startswith(f + ".") for name in names for f in frameworks):
            return True
    return False


def inventory(root):
    paths = []
    for path in (root / "server").rglob("*.py"):
        rel = path.relative_to(root / "server")
        if rel.parts[0] == "tests" or (rel.parts[0] == "control" and path.name.startswith("test_")):
            continue
        tool = len(rel.parts) > 1 and rel.parts[0] in TOOLS
        client = len(rel.parts) == 1 and (path.name.endswith("_acceptance.py") or path.name in CLIENTS)
        if (tool or client) and not imports_server(path):
            continue
        paths.append(path)
    scripts = root / "version/v8/scripts"
    for pattern in ("ck_serve*.py", "ck_chat_completions*.py"):
        paths.extend(p for p in scripts.glob(pattern) if p.name != "ck_serve_runtime_v8.py")
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def changes(expected, current):
    return sorted(path for path in expected.keys() | current.keys()
                  if expected.get(path) != current.get(path))


class PythonServingFreeze(unittest.TestCase):
    def test_legacy_server_is_frozen(self):
        expected = json.loads((ROOT / LEDGER).read_text())
        self.assertEqual(changes(expected, inventory(ROOT)), [],
                         "Python serving is frozen for decommissioning. Implement "
                         "request handling in version/v8/src/ck_http_v8.c and native "
                         "providers. Do not refresh hashes. Remove retired files "
                         "and their entries together.")
        base = os.environ.get("CK_SERVING_BASE_SHA")
        if base:
            previous = subprocess.check_output(
                ["git", "show", f"{base}:{LEDGER}"], cwd=ROOT)
            baseline = json.loads(previous)
            self.assertEqual(changes(baseline, baseline | expected), [],
                             "Only deletion of retired entries is allowed")

    def test_inventory_detects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "server/routes/chat.py"
            file.parent.mkdir(parents=True)
            file.write_text("x = 1")
            before = inventory(root)
            file.write_text("x = 2")
            self.assertEqual(changes(before, inventory(root)), ["server/routes/chat.py"])
            file.unlink()
            self.assertEqual(changes(before, inventory(root)), ["server/routes/chat.py"])
            new = root / "server/new.py"
            new.touch()
            (root / "server/tests").mkdir()
            (root / "server/tests/probe.py").touch()
            self.assertEqual(changes({}, inventory(root)), ["server/new.py"])
            new.unlink()
            client = root / "server/example_acceptance.py"
            client.write_text("from fastapi.testclient import TestClient")
            self.assertEqual(inventory(root), {})
            client.write_text("from fastapi import FastAPI")
            self.assertEqual(list(inventory(root)), ["server/example_acceptance.py"])
