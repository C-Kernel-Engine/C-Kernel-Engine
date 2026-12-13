import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from scripts.oracle_diagnostics import git, prepare


class OracleDiagnostics(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "third_party/oracles/demo"
        self.repo.mkdir(parents=True)
        self.folder = self.root / "third_party/diagnostics/demo"
        self.folder.mkdir(parents=True)
        for repo in (self.root, self.repo):
            git(repo, "init", "-q")
            git(repo, "config", "user.name", "fixture")
            git(repo, "config", "user.email", "fixture@example.org")
            git(repo, "config", "commit.gpgsign", "false")
        self.source = self.repo / "sample"
        self.source.write_text("first\n")
        git(self.repo, "add", "sample")
        git(self.repo, "commit", "-qm", "source")
        self.sha = git(self.repo, "rev-parse", "HEAD")
        git(self.root, "update-index", "--add", "--cacheinfo",
            "160000," + self.sha + ",third_party/oracles/demo")
        git(self.root, "commit", "-qm", "pin")

    def test_series_is_isolated_and_ordered(self):
        for name, before, after in [("02", "second", "last"), ("01", "first", "second")]:
            (self.folder / (name + ".patch")).write_text(
                f"--- a/sample\n+++ b/sample\n@@ -1 +1 @@\n-{before}\n+{after}\n")
        out = prepare(self.root, "demo", stage=True)
        self.assertEqual((out / "sample").read_text(), "last\n")
        self.assertEqual(self.source.read_text(), "first\n")
        manifest = json.loads((out / "cke-diagnostics.json").read_text())
        self.assertEqual(manifest["commit"], self.sha)
        self.assertEqual(list(manifest["patches"]), ["01.patch", "02.patch"])
        (self.folder / "01.patch").unlink()
        with self.assertRaises(subprocess.CalledProcessError):
            prepare(self.root, "demo")

    def test_missing_patch_dirty_sources_and_wrong_pin(self):
        self.assertEqual(prepare(self.root, "demo"), self.repo)
        with self.assertRaises(ValueError):
            prepare(self.root, "demo", stage=True)
        self.source.write_text("changed\n")
        with self.assertRaises(ValueError):
            prepare(self.root, "demo")
        git(self.repo, "commit", "-qam", "drift")
        with self.assertRaises(ValueError):
            prepare(self.root, "demo")
