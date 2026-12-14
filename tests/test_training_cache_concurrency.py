"""Concurrent training runs can use one writable CK_CACHE_DIR."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'version/v7/scripts/ck_run_v7.py'


class CacheProbeTest(unittest.TestCase):
    def test_parallel_startup(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, CK_CACHE_DIR=directory):
            root = Path(directory)
            get_cache = runpy.run_path(str(SCRIPT))['_get_cache_dir']
            with ThreadPoolExecutor(max_workers=8) as workers:
                results = list(workers.map(lambda _: get_cache(), range(128)))
            self.assertEqual(results, [root] * 128)
            self.assertEqual(list(root.glob(".ck_write_probe*")), [])

    def test_default_probes_leave_other_process_files_alone(self):
        versions = SCRIPT.parents[2]
        with TemporaryDirectory() as home, patch.dict(os.environ, HOME=home, CK_CACHE_DIR=""):
            v7 = Path(home) / ".cache/ck-engine-v7/models"
            v8 = Path(home) / "v8/models"
            for root in (v7, v8):
                root.mkdir(parents=True)
                (root / ".ck_write_probe").write_text("another process")
            self.assertEqual(runpy.run_path(str(SCRIPT))["_get_cache_dir"](), v7)
            matrix = runpy.run_path(str(SCRIPT.with_name("validate_model_matrix_v7.py")))
            self.assertEqual(matrix["_cache_dir"](), v7)
            scripts = versions / "v8/scripts"
            runner = runpy.run_path(str(scripts / "ck_run_v8.py"))
            self.assertTrue(runner["_can_write_dir"](v8))
            regression = runpy.run_path(str(scripts / "run_regression_v8.py"))
            cache_root = regression["_cache_root"]
            with patch.dict(cache_root.__globals__, DEFAULT_CACHE_ROOT=v8.parent):
                self.assertEqual(cache_root(), v8.parent)
            for root in (v7, v8):
                self.assertEqual((root / ".ck_write_probe").read_text(), "another process")
                self.assertFalse(list(root.glob(".ck_write_probe.*")))

    def test_invalid_root(self):
        with patch.dict(os.environ, CK_CACHE_DIR=str(SCRIPT)):
            with self.assertRaisesRegex(RuntimeError, 'cache root must be writable'):
                runpy.run_path(str(SCRIPT))


if __name__ == '__main__':
    unittest.main()
