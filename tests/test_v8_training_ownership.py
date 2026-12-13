"""Compatibility entry points must load the shared implementation and their own defaults."""
import importlib.util
from pathlib import Path
import unittest

VERSION = Path(__file__).resolve().parents[1] / "version"


class TrainingOwnership(unittest.TestCase):
    def test_entry_points(self):
        for name in ("lower_ir2_backward", "generate_train_layout", "codegen_train_runtime"):
            for lane in ("v7", "v8"):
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
