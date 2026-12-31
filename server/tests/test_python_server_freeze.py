"""Freeze legacy Python serving while C replaces the compatibility runtime."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import io
from contextlib import redirect_stderr, redirect_stdout
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
LEDGER = "server/python-serving-freeze.json"
LISTENERS = "server/python-listener-sites.json"
# The first freeze lands on a branch without either inventory. Pin both
# snapshots from 773b65e4f so this comparison cannot accept a new allowance.
INITIAL_DIGESTS = {
    LEDGER: "39fd49948eff80ec4db821da7b5a0e89caad9e8696cc38a25cb950ea1ca9e40c",
    LISTENERS: "de6679cc2beb1e50446b21e68ba7f6591deeeb6f69d3f2855830edf737ea35de",
}
# These are development tools and tests. Never put request handling in them.
TOOLS = {"examples", "native", "control", "training"}
CLIENTS = {"harness_repeatability.py", "session_image_audit.py"}


def previous_inventory(base, ledger):
    paths = subprocess.check_output(
        ["git", "ls-tree", "--name-only", base, "--", LEDGER, LISTENERS], cwd=ROOT)
    if paths:
        # A partial inventory or an invalid base must fail closed.
        return json.loads(subprocess.check_output(["git", "show", f"{base}:{ledger}"], cwd=ROOT))
    data = (ROOT / ledger).read_bytes()
    if hashlib.sha256(data).hexdigest() != INITIAL_DIGESTS[ledger]:
        raise AssertionError(f"Unexpected initial serving inventory: {ledger}")
    return json.loads(data)


# The speech worker migration added exactly one startup message before imports.
# Compare every other byte against the original, immutable inventory. The
# offsets prevent moving the message into a request handler.
NOTICE_AT = {'server/asr_http.py': 78, 'server/whisper_http.py': 273, 'server/kokoro_http.py': 347}
NOTICE = b'''if __name__ == "__main__":
    import sys
    print("DEPRECATED Python speech server. For generated speech packages use "
          "./worker --server --port PORT. See docs/site/serving.html#speech-retirement.",
          file=sys.stderr)

'''


def frozen_digest(name, data):
    if name in NOTICE_AT:
        start = NOTICE_AT[name]
        if not data.startswith(NOTICE, start):
            raise AssertionError(f"Missing or modified retirement notice in {name}")
        data = data[:start] + data[start + len(NOTICE):]
    return hashlib.sha256(data).hexdigest()


def inventory(root):
    paths = []
    for path in (root / "server").rglob("*.py"):
        rel = path.relative_to(root / "server")
        if rel.parts[0] == "tests" or (rel.parts[0] == "control" and path.name.startswith("test_")):
            continue
        tool = len(rel.parts) > 1 and rel.parts[0] in TOOLS
        client = len(rel.parts) == 1 and (path.name.endswith("_acceptance.py") or path.name in CLIENTS)
        if tool or client:
            continue
        paths.append(path)
    scripts = root / "version/v8/scripts"
    for pattern in ("ck_serve*.py", "ck_chat_completions*.py"):
        paths.extend(p for p in scripts.glob(pattern) if p.name != "ck_serve_runtime_v8.py")
    return {p.relative_to(root).as_posix(): frozen_digest(p.relative_to(root).as_posix(), p.read_bytes())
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
            baseline = previous_inventory(base, LEDGER)
            self.assertEqual(changes(baseline, baseline | expected), [],
                             "Only deletion of retired entries is allowed")

    def test_retirement_notice_cannot_hide_other_edits(self):
        for name, start in NOTICE_AT.items():
            data = (ROOT / name).read_bytes()
            with self.assertRaises(AssertionError):
                frozen_digest(name, data[:start] + b"#" + data[start:])
            for edit in (NOTICE, b"\nprint('server changed')\n"):
                self.assertNotEqual(frozen_digest(name, data), frozen_digest(name, data + edit))

    def test_initial_freeze_rejects_edited_inventories(self):
        from unittest.mock import patch

        with patch.object(subprocess, "check_output", return_value=b""), \
                patch.object(Path, "read_bytes", return_value=b"{}"):
            for ledger in INITIAL_DIGESTS:
                with self.subTest(ledger=ledger), self.assertRaises(AssertionError):
                    previous_inventory("base", ledger)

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


    def test_repository_listener_policy(self):
        from server.tests.python_listener_policy import additions, scan

        ledger = LISTENERS
        allowed = json.loads((ROOT / ledger).read_text())
        actual, locations = scan(ROOT, json.loads((ROOT / LEDGER).read_text()))
        violations = [
            f"{path} lines {locations[path, site]}: {site}"
            for path, site in additions(allowed, actual)
        ]
        self.assertFalse(violations, "New Python serving code detected. Use the native "
                         "C worker. See server/README.md.\n" + "\n".join(violations))
        self.assertEqual(actual, allowed, "Remove retired Python listener entries")
        base = os.environ.get("CK_SERVING_BASE_SHA")
        if base:
            previous = previous_inventory(base, ledger)
            self.assertEqual(list(additions(previous, allowed)), [],
                             "New listener allowances are prohibited")

    def test_arbitrary_locations_and_aliases(self):
        from server.tests.python_listener_policy import additions, scan

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = {
                "scripts/new_server.py": "from fastapi import FastAPI as App\napp = App()",
                "server/native/socket.py": "import socket\ns = socket.socket()\ns.listen()",
                "server/tests/new.py": "import websockets as ws\nws.serve(handler, host, port)",
                "version/v8/scripts/new_server.py": "from asyncio import start_server as run\nrun(cb)",
                "other.py": "from http.server import HTTPServer as H\nH(addr, handler)",
                "bin/another": "#!/usr/bin/env python3\nimport socket\nsocket.socket().listen()",
                "server/example_acceptance.py": "from fastapi import FastAPI",
                "app.py": "import uvicorn as u\nu.run(app)",
                "client.py": "from websockets import serve as start\nstart(handler)",
            }
            for path, source in cases.items():
                file = root / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(source)
            (root / "control.py").write_text(
                "from fastapi.testclient import TestClient\nimport socket, websockets\n"
                "socket.create_connection(addr)\nwebsockets.connect(uri)\n# s.listen()")
            before, _ = scan(root, {})
            self.assertEqual(set(before), set(cases))
            (root / "server/native/socket.py").write_text("s.listen()\ns.listen()")
            after, _ = scan(root, {})
            self.assertEqual(list(additions(before, after)), [("server/native/socket.py", "s.listen()")])
            self.assertEqual(list(additions(after, before)), [])
            self.assertEqual(list(additions(after, {})), [])


class StartupNotice(unittest.TestCase):
    def test_compatibility_launch_warns_on_stderr_only(self):
        from server import warn_legacy_http

        out, err = io.StringIO(), io.StringIO()
        with redirect_stderr(err), redirect_stdout(out):
            for mode in ("text", "asr", "tts", "reader", "decision"):
                warn_legacy_http(mode)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue().count("scheduled for decommissioning"), 5)
        for route in ("audio/speech", "audio/transcriptions", "images/read", "responses", "decisions"):
            self.assertIn("/v1/" + route, err.getvalue())
