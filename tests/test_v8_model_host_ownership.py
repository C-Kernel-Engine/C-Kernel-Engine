import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from version.v8.scripts import export_diagnostic_circuit_v8 as exports
from version.v8.scripts import report_model_host_ownership_v8 as ownership
from version.v8.scripts.report_model_host_ownership_v8 import evidence, explicit_kernels, inventory


class OwnershipReportTests(unittest.TestCase):
    def test_review_tracks_implementation_and_survives_line_movement(self):
        before = "class Host:\n    def run(self):\n        return step()\n"
        original = evidence(before, "Host.run")
        self.assertIsNotNone(original)
        self.assertEqual(original, evidence("\n" + before, "Host.run"))
        self.assertNotEqual(original, evidence(before.replace("step()", "fallback()"), "Host.run"))
        self.assertIsNone(evidence(before, "Host.removed"))

    def test_nested_explicit_kernels_and_unassessed_families(self):
        self.assertEqual(list(explicit_kernels({"body": [{"op": "add", "kernel": "unknown"}],
                                                "comment": {"kernel": "example"}})), ["unknown"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {
                "reports/model_host_reviews.json": {},
                "circuits/future_model.json": {"tensor_blocks_version": 1,
                    "variants": {"other": {"providers": {"unknown": "unregistered"}}},
                    "block_types": {
                    "x": {"op": "x", "kernel": "unknown"},
                    "y": {"instructions": [
                        {"use": "x", "bind": {}},
                        ["result", "unmapped", [8], ["source"], []],
                    ]},
                }},
                "kernel_maps/KERNEL_REGISTRY.json": {"kernels": []},
                "regression/long_context_models.json": {"models": []},
            }
            for name, data in files.items():
                path = root / "version/v8" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data))
            group = inventory(root)["families"]["future_model"]
            self.assertEqual(group["reviews"], [])
            self.assertEqual(group["unresolved_kernel_ids"], {"future_model": ["unknown", "unmapped", "unregistered"]})
            with patch.object(ownership, "inventory", return_value=inventory(root)), patch(
                "sys.argv", ["report_model_host_ownership_v8.py", "--check"]
            ), self.assertRaisesRegex(SystemExit, "future_model: unresolved explicit kernel unknown"):
                ownership.main()

    def test_pinned_exports_reproduce_and_resolve_their_explicit_kernels(self):
        registry = json.loads((exports.V8 / "kernel_maps/KERNEL_REGISTRY.json").read_bytes())
        mapped = {kernel["id"] for kernel in registry["kernels"]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "export.json"
            for name, recipe in exports.catalog().items():
                with self.subTest(name=name):
                    self.assertFalse((exports.CIRCUITS / f"{name}.json").exists())
                    subprocess.run(
                        [sys.executable, str(exports.V8 / recipe["builder"]), "--output", str(path)],
                        check=True,
                    )
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), recipe["sha256"])
                    graph = json.loads(path.read_bytes())
                    self.assertEqual(set(explicit_kernels(graph["block_types"])) - mapped, set())
                    path.unlink()
