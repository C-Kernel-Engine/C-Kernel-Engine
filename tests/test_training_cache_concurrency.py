"""Concurrent v8 training runs can use one writable cache directory."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "version/v8/scripts"


class CacheProbeTest(unittest.TestCase):
    def test_parallel_startup(self):
        can_write = runpy.run_path(str(SCRIPTS / "ck_run_v8.py"))["_can_write_dir"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with ThreadPoolExecutor(max_workers=8) as workers:
                results = list(workers.map(can_write, [root] * 128))
            self.assertEqual(results, [True] * 128)
            self.assertEqual(list(root.glob(".ck_write_probe*")), [])

    def test_default_probes_leave_other_process_files_alone(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, CK_CACHE_DIR=""):
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            existing_probe = models / ".ck_write_probe"
            existing_probe.write_text("another process")
            get_cache = runpy.run_path(str(SCRIPTS / "ck_run_v8.py"))["_get_cache_dir"]
            with patch.dict(get_cache.__globals__, DEFAULT_CACHE_DIR=models):
                self.assertEqual(get_cache(), models)
            cache_root = runpy.run_path(str(SCRIPTS / "run_regression_v8.py"))["_cache_root"]
            with patch.dict(cache_root.__globals__, DEFAULT_CACHE_ROOT=root):
                self.assertEqual(cache_root(), root)
            self.assertEqual(existing_probe.read_text(), "another process")
            self.assertFalse(list(models.glob(".ck_write_probe.*")))

    def test_invalid_root(self):
        script = SCRIPTS / "ck_run_v8.py"
        can_write = runpy.run_path(str(script))["_can_write_dir"]
        self.assertFalse(can_write(script))


if __name__ == "__main__":
    unittest.main()
