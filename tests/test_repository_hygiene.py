"""Catch ambiguous v8 declarations and silently shadowed Python regressions."""
import ast
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


def shadowed_tests(source, path):
    module = ast.parse(source, filename=str(path))
    failures = []
    for scope in [module, *(node for node in module.body if isinstance(node, ast.ClassDef))]:
        seen = {}
        for node in scope.body:
            if isinstance(node, ast.ClassDef) and scope is module:
                if not any(getattr(child, "name", "").startswith("test") for child in node.body):
                    continue
            elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test"):
                continue
            if node.name in seen:
                failures.append(f"{path}:{node.lineno}: {node.name} shadows line {seen[node.name]}")
            seen[node.name] = node.lineno
    return failures


class RepositoryHygieneTests(unittest.TestCase):
    def test_python_regression_definitions_are_unique(self):
        copies = defaultdict(list)
        failures = []
        for folder in ("tests", "unittest", "server/tests"):
            paths = sorted((ROOT / folder).rglob("test_*.py"))
            self.assertTrue(paths, f"missing test inventory: {folder}")
            for path in paths:
                source = path.read_bytes()
                relative = path.relative_to(ROOT)
                copies[sha256(source).digest()].append(str(relative))
                failures.extend(shadowed_tests(source, relative))
        failures.extend("identical test files: " + ", ".join(group)
                        for group in copies.values() if len(group) > 1)
        self.assertFalse(failures, "\n".join(failures))

    def test_v8_provider_and_circuit_identities_are_unique(self):
        for folder, key in (("circuits", "name"), ("kernel_maps", "id")):
            with self.subTest(folder=folder):
                by_id = defaultdict(list)
                for path in sorted((ROOT / "version/v8" / folder).glob("*.json")):
                    identity = json.loads(path.read_bytes()).get(key)
                    if identity:
                        by_id[identity].append(path.name)
                self.assertTrue(by_id, f"missing {folder} inventory")
                duplicates = {name: files for name, files in by_id.items() if len(files) > 1}
                self.assertFalse(duplicates, f"duplicate {folder} identities: {duplicates}")

    def test_registered_nightly_suites_have_source_files(self):
        from scripts.nightly_runner import TEST_SUITES

        missing = [f"{key}: {suite.test_file.relative_to(ROOT)}"
                   for key, suite in TEST_SUITES.items() if not suite.test_file.is_file()]
        self.assertFalse(missing, "missing registered nightly suites: " + ", ".join(missing))

    def test_test_link_audit_rejects_new_gaps_without_erasing_legacy_debt(self):
        from scripts.test_coverage import coverage_losses, kernel_test_inventory

        files = {"tests/kernel.py", "tests/consumer.py", "bench.py"}
        maps = {"a.json": {"tests": {"unit": ["tests/kernel.py::test_shape"],
                                     "parity": [{"command": "python bench.py --test"}]}},
                "b.json": {"tests": {"unit": ["old.py"]}}}
        def inventory(paths):
            return kernel_test_inventory(paths, maps, {"tests/consumer.py::test": ["a.json"]}, set())
        before = inventory(files)
        self.assertEqual(coverage_losses(before, inventory(files)), [])
        for path in files:
            self.assertTrue(coverage_losses(before, inventory(files - {path})), path)
        maps["a.json"]["tests"]["parity"].append({"command":"make parity-test"})
        resolved = kernel_test_inventory(files, maps, {}, set(), "parity-test: lib")
        self.assertIn("a.json: unresolved_make_targets parity-test", coverage_losses(resolved,inventory(files)))
        maps["new.json"] = {"tests": {"oracle": "planned"}}
        self.assertTrue(any("new.json" in e for e in coverage_losses(before, inventory(files))))

    def test_shadow_detection_respects_class_scopes(self):
        source = ("class A:\n def test_call(self): pass\n async def test_call(self): pass\n"
                  "class B:\n def test_call(self): pass\n")
        self.assertEqual(shadowed_tests(source, "example.py"),
                         ["example.py:3: test_call shadows line 2"])


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    unittest.main()
