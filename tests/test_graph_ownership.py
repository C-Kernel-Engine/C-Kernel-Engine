"""Check independent graph ownership rules against source and committed trees."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_graph_ownership as gate


class Ownership(unittest.TestCase):
    def test_record_requires_a_real_circuit_even_when_partial(self):
        for record in ({"status": "partial"}, {"circuit": "../escape"}, {"circuit": "empty"}):
            with patch.object(gate, "document", side_effect=[record, {}]):
                with self.assertRaises(ValueError):
                    gate.check_record("HEAD", "model.json", {})
        with patch.object(gate, "document", side_effect=[{"circuit": "tiny"}, {"block_types": {"b": {}}}]):
            gate.check_record("HEAD", "model.json", {})
        with patch.object(gate, "document", return_value={"circuit": "tiny"}):
            gate.check_record("HEAD", "model.json", {"tiny": "scripts/build_tiny.py"})

    def test_pinned_generator_cannot_own_request(self):
        source = 'graph["native_entry"]["function"] = name'
        def run(path, text):
            def git(command, *args):
                if command == "diff":
                    return f":000000 100644 000 111 A\0{path}\0".encode()
                return text.encode()
            with patch.object(gate, "git", git), patch.object(
                    gate, "builders", return_value={"tiny": "version/v8/scripts/build_tiny.py"}):
                return list(gate.audit("base", "head"))
        path = "version/v8/scripts/build_tiny.py"
        self.assertFalse(run(path, source))
        self.assertFalse(run("version/v8/dsl_compiler/circuits.py", source))
        self.assertTrue(run("benchmarks/private.py", source))
        self.assertTrue(run(path, source + "\nwhile active: token = argmax(step(token))"))

    def test_unchanged_record_is_checked_when_claimed(self):
        with patch.object(gate, "builders", return_value={}), patch.object(
                gate, "git", return_value=b""), patch.object(gate, "document", return_value={}):
            self.assertTrue(list(gate.audit("base", "head", "Execution: partial tiny\r\n")))
            self.assertFalse(list(gate.audit("base", "head", "<!-- Execution: partial tiny -->")))

    def test_framework_hybrid(self):
        src = "import ctypes as c, torch\nlib = c.CDLL(path)\ny = torch.einsum(spec, x, w)"
        self.assertTrue(list(gate.python_issues(src)))
        self.assertFalse(list(gate.python_issues("import torch\ny = torch.einsum(spec, x, w)")))

    def test_private_graph(self):
        for src in (
            'graph["native_entry"]["function"] = name',
            'g["block_types"]["b"]["body"]["ops"] = []',
            'ops.append(dict(op=operation, kernel=k, returns_status=True))',
            'node = {"op": kind, "graph_slots": slots}',
        ):
            with self.subTest(src=src):
                self.assertTrue(list(gate.python_issues(src)))

    def test_private_request(self):
        for src in (
            'subprocess.run(["cc", host, "-l:generated.so"])',
            'view(f"l{i}_cache")[:] = view(f"l{i}_candidate")',
            'for i in range(n): token = int(np.argmax(model.step(ids)))',
            'while active: ids.append(logits.argmax()) ; step(ids)',
        ):
            with self.subTest(src=src):
                self.assertTrue(list(gate.python_issues(src)))

    def test_native_request(self):
        src = """extern int custom(uint8_t *data, size_t len);
        void run(void) {
            for (int token=0; token<n; token++) {
                custom(data, len);
                best = argmax(scores);
            }
        }"""
        self.assertTrue(list(gate.native_issues(src)))
        self.assertFalse(list(gate.native_issues("/* " + src + " */")))
        self.assertFalse(list(gate.native_issues("int run(void) {return checked(arena, size);}")))

    def test_data_and_measurement(self):
        src = '''
for node in graph["block_types"]["block"]["body"]["ops"]:
    report.append(dict(op=node["op"], kernel=node["kernel"]))
for row in logits:
    compare(row.argmax(), reference)
'''
        self.assertFalse(list(gate.python_issues(src)))

    def test_committed_blobs_and_moves(self):
        with tempfile.TemporaryDirectory() as folder:
            def git(*args):
                return subprocess.check_output(["git", *args], cwd=folder)

            def commit():
                git("add", ".")
                git("-c", "user.name=test", "-c", "user.email=test@example.org",
                    "-c", "core.hooksPath=/dev/null", "commit", "-qm", "fixture")
                return git("rev-parse", "HEAD").decode().strip()

            git("init", "-q")
            root = Path(folder)
            old = root / "old.txt"
            old.write_text('g["native_entry"]["function"] = name')
            base = commit()
            (root / "benchmarks").mkdir()
            new = root / "benchmarks" / "neutral.py"
            old.rename(new)
            (root / "helper.py").symlink_to(new.name)
            (root / "circuit.json").write_text('{}')
            head = commit()
            new.write_text("pass")
            with patch.object(gate, "git", git):
                issues = list(gate.audit(base, head))
                self.assertEqual(len(issues), 2)
                self.assertIn("neutral.py", issues[0])
                self.assertIn("symlink", issues[1])
                self.assertFalse(list(gate.audit(head, base)))

    def test_native_feedback_cannot_delegate_steps_to_python(self):
        for cb in ("decoder.step", "lambda token: decoder.step([token])", "callback=model.forward"):
            self.assertTrue(list(gate.python_issues(f"greedy_replay(runtime, seed, n, {cb})")))
        self.assertFalse(list(gate.python_issues("greedy_replay(runtime, seed, n, observe)")))

    def test_validate_related_and_unmodified_records(self):
        for related in ("tiny", ["tiny"], ["../escape"], ["missing"], ["ok", "ok"]):
            with patch.object(gate, "document", return_value={"circuit": "tiny", "related_circuits": related}):
                with self.assertRaises(ValueError):
                    gate.check_record("HEAD", "record.json", {"tiny": "a", "ok": "b"})
        record = gate.RECORDS + "old.json"
        def committed(command, *args):
            if command == "ls-tree" and args[-1] == gate.RECORDS:
                return (record + "\0").encode()
            return b""
        with patch.object(gate, "git", committed), patch.object(gate, "document", side_effect=[
            {"circuit": "tiny", "related_circuits": ["removed"]}, {"block_types": {"b": {}}}, {}
        ]):
            self.assertIn("removed", list(gate.audit("base", "head"))[0])
