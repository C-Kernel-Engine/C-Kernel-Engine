"""Exercise the optional operator surface without importing archived scripts."""
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "version/v8"


class OptionalTools(unittest.TestCase):
    def test_native_parity_recipes(self):
        targets = ["v8-parity-1tok", "v8-train-parity-3", "v8-train-parity-5",
                   "v8-train-parity-drift-smoke", "v8-train-parity-long-horizon"]
        plan = subprocess.check_output(["make", "-n", *targets], cwd=ROOT, text=True)
        self.assertNotIn("version/v7/", plan)
        self.assertIn("tests/run_parity_1token_v8.py", plan)
        self.assertEqual(plan.count("tests/train_parity_epochs_v8.py"), 4)

    def test_parity_helpers_exist(self):
        scripts = V8 / "scripts"
        for script, helper in (
            (ROOT / "tests/run_parity_1token_v8.py", "QK_NORM_PARITY_SCRIPT"),
            (scripts / "run_training_parity_regimen_v8.py", "INIT_MODEL"),
            (scripts / "run_training_parity_regimen_v8.py", "TRAIN_PARITY"),
            (scripts / "check_replay_determinism_v8.py", "TRAIN_PARITY"),
        ):
            with self.subTest(script=script.name, helper=helper):
                path = runpy.run_path(str(script))[helper]
                self.assertEqual(path.parent, ROOT / "tests")
                self.assertTrue(path.is_file(), path)

    def test_operator_commands_import(self):
        for name in ("scripts/eval_stage_v8", "scripts/build_probe_report_v8",
                     "scripts/build_svg_training_report_card_v8", "scripts/run_training_parity_regimen_v8",
                     "scripts/promote_latest_checkpoint_v8", "scripts/dataset/normalize_svg_assets_v8",
                     "scripts/dataset/classify_svg_assets_v8", "test/ck_test_runner",
                     "test/comprehensive_debug", "test/trace_divergence", "test/advanced_memory_validator",
                     "test/test_layer_by_layer", "test/test_kv_cache", "test/test_memory_planner",
                     "test/test_numerical_parity"):
            with self.subTest(command=name):
                subprocess.run([sys.executable, str(V8 / (name + ".py")), "--help"],
                               cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

    def test_probe_adapters(self):
        subprocess.run([sys.executable, "-c", """
from probe_report_adapters_v8 import apply_output_adapter
assert apply_output_adapter("plain_text", " text ")["parsed_output"] == "text"
assert apply_output_adapter("svg_xml", "<svg><path/></svg>")["valid_materialized_output"]
"""], cwd=V8 / "scripts", check=True)
