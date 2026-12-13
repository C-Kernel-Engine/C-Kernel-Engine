"""Compatibility entry points must load the shared implementation and their own defaults."""
import importlib.util
from pathlib import Path
import unittest
import subprocess

VERSION = Path(__file__).resolve().parents[1] / "version"


class TrainingOwnership(unittest.TestCase):
    def test_active_training_sources_use_local_dependencies(self):
        scripts = VERSION / "v8/scripts"
        paths = [scripts / (name + "_v8.py") for name in (
            "train_runtime", "build_ir_train", "train_config",
            "run_training_certification", "run_training_workflow", "run_training_composition",
            "lower_circuit_training", "train_bpe",
            "test_visualizer_health", "test_visualizer_js_units",
        )]
        test_fixtures = [VERSION.parent / "tests" / f"{name}_v8.py"
                         for name in ("init_tiny_train_model", "oracle_snapshot_torch")]
        paths.extend((VERSION / "v8/ckernel_engine").rglob("*.py"))
        paths.extend((VERSION / "v8/training").glob("*.py"))
        for path in paths + test_fixtures:
            with self.subTest(source=path.name):
                expected_root = VERSION.parent / "tests" if path in test_fixtures else VERSION / "v8"
                self.assertTrue(path.resolve().is_relative_to(expected_root))
                self.assertNotRegex(path.read_text(), r"""version/v7/|["']version["'] / ["']v7["']|from version[.]v7|import [a-z_]+_v7\b""")

    def test_clean_bpe_build_uses_v8_sources(self):
        plan = subprocess.check_output(
            ["make", "--no-print-directory", "-Bn", "ck-bpe-train"],
            cwd=VERSION.parent, text=True,
        )
        self.assertIn("version/v8/src/ck_bpe_train.c", plan)
        self.assertNotIn("version/v7/", plan)

    def test_entry_points(self):
        for name in ("lower_ir2_backward", "generate_train_layout", "codegen_train_runtime"):
            for lane in (("v7", "v8") if (VERSION / "v7").exists() else ("v8",)):
                path = VERSION / lane / "scripts" / f"{name}_{lane}.py"
                self.assertEqual(path.resolve(), VERSION / "v8/scripts" / f"{name}_v8.py")
                spec = importlib.util.spec_from_file_location("training_compat", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                expected = VERSION / lane / "kernel_maps/KERNEL_REGISTRY.json"
                if name == "lower_ir2_backward":
                    self.assertEqual(module.KERNEL_REGISTRY_PATH, expected)
                    self.assertEqual(module.DEFAULT_GRAD_RULES_PATH, path.with_name(f"grad_rules_{lane}.json"))
                if name == "codegen_train_runtime":
                    self.assertEqual(module.DEFAULT_REGISTRY, expected)
