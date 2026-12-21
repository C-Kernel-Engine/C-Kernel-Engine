"""The discovery surface stays usable without the numerical backends."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from version.v8.scripts.discover_xray_v8 import ROOT, SCRIPTS, inventory


class Discovery(unittest.TestCase):
    def test_surface_and_examples(self):
        rows = inventory()
        entries = {e["id"]: e for e in rows}
        self.assertEqual(len(entries), len(rows))
        paths = {r["path"] for r in rows}
        for p in (ROOT / SCRIPTS).glob("*xray*_v8.py"):
            if p.name != "discover_xray_v8.py":
                self.assertIn(str(p.relative_to(ROOT)), paths)
        for r in rows:
            if "example" in r:
                for flag in r["example"].split():
                    if flag.startswith("--"):
                        self.assertIn(flag, r["declared_flags"])
        self.assertIn("ActivationTrace", entries["train_activations"]["symbols"])
        self.assertIn("--require-parity", entries["performance_attribution"]["declared_flags"])
        self.assertEqual(entries["aot-inspection"]["kind"], "guide")

    def test_new_tool_is_discovered_without_importing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / SCRIPTS).mkdir(parents=True)
            (root / "Makefile").write_text("")
            tool = root / SCRIPTS / "xray_future_v8.py"
            tool.write_text('"""Future replay."""\nraise RuntimeError("never import")\n')
            self.assertEqual(inventory(root)[0]["kind"], "library")
            self.assertEqual(len(inventory(root)), 2)
            (root / "Makefile").write_text("xray-prefix:\n")
            self.assertEqual(inventory(root)[1]["id"], "xray-prefix")
            (root / "tests").mkdir()
            (root / "tests/xray_oracle_v8.py").write_text("raise RuntimeError()")
            self.assertEqual(inventory(root)[1]["id"], "oracle")

    def test_machine_readable_make_and_no_match(self):
        cmd = ["make", "--no-print-directory", "xray-discover", "PYTHON=" + sys.executable,
               "XRAY_FORMAT=json"]
        raw = subprocess.check_output(cmd + ["XRAY_QUERY=generic pytorch"], cwd=ROOT)
        self.assertIn("decoder_pytorch", {r["id"] for r in json.loads(raw)["entries"]})
        policy = json.loads(raw)["reduction_policy"]
        self.assertIn("Preserve every numerically valid reduction", policy[0])
        self.assertIn("actual dispatch", policy[1])
        self.assertIn("higher-precision", policy[2])
        geometry = subprocess.check_output(cmd + ["XRAY_QUERY=geometry"], cwd=ROOT)
        self.assertIn("reduction-policy", {e["id"] for e in json.loads(geometry)["entries"]})
        result = subprocess.run(cmd + ["XRAY_QUERY=nosuchtool"], cwd=ROOT, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["entries"], [])
