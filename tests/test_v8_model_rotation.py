"""Offline schedule, evidence and failure semantics for checkpoint certification."""

from datetime import date, timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.bienenelfe_replay import certify as c


class RotationTests(unittest.TestCase):
    def test_gemma4_paired_decode_maps(self):
        from tests.bienenelfe_replay.gemma4_decode import specialize

        v8 = c.ROOT / "version/v8"
        for mode, kind in (("auto", "online"), ("disabled", "regular")):
            template = c.read(v8 / "circuits/gemma4.json")
            original = dict(template["kernels"])
            specialize(template, mode)
            changed = {k for k, v in original.items() if template["kernels"][k] != v}
            self.assertEqual(changed, {
                "attn_decode", "attn_sliding_decode",
                "attn_shared_kv_decode", "attn_sliding_shared_kv_decode",
            })
            for op in changed:
                name = template["kernels"][op]
                kernel = c.read(v8 / "kernel_maps" / (name + ".json"))
                self.assertEqual(kernel["impl"]["function"], original[op])
                self.assertEqual(kernel["impl"]["variants"][0]["compile_flags"],
                                 ["-DCK_F16_FP32_INPUT"])
                self.assertEqual(kernel["call_abi"]["params"][-1]["source"],
                                 f"const:CK_ATTN_REDUCTION_F16_{kind.upper()}_FP32_INPUT_NOSCALE")
            with self.assertRaises(ValueError):
                specialize(template, mode)

    def test_each_week_covers_every_model_equally(self):
        for week in range(12):
            monday = date(2026, 12, 14) + timedelta(weeks=week)
            for count in (5, 6, 7):
                days = [c.select(monday + timedelta(days=d), count) for d in range(7)]
                self.assertEqual(days[0], c.select(monday, count))
                for day in days:
                    self.assertEqual(len(set(day)), count)
                for model in c.MODELS:
                    self.assertEqual(sum(model in row for row in days), count)
                for a, b in zip(days, days[1:]):
                    self.assertEqual(set(a + b), set(c.MODELS))
                    if count < 7:
                        self.assertNotEqual(set(a), set(b))

    def test_bad_count(self):
        for size in (0, 4, 8):
            with self.assertRaises(ValueError):
                c.select(date.today(), size)

    def test_history_counts_distinct_dates_and_keeps_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            today = date(2026, 12, 14)
            for i, (age, status) in enumerate(
                ((0, "partial"), (0, "fail"), (13, "partial"), (14, "fail"))
            ):
                folder = root / str(i)
                folder.mkdir()
                c.write(
                    folder / "result.json",
                    dict(
                        day=str(today - timedelta(days=age)),
                        models={c.INK: dict(status=status)},
                    ),
                )
            row = c.coverage(root, today)[c.INK]
            self.assertEqual(row, dict(days_run=2, failed_days=1, last_run=str(today)))

    def test_incomplete_is_never_certified(self):
        gates = c.initial()
        for key in c.required("bienenelfe-mini"):
            gates[key] = dict(status="pass")
        self.assertEqual(c.summarize(gates), "partial")
        for key in c.GATES:
            gates[key] = dict(status="pass")
        self.assertEqual(c.summarize(gates), "certified")
        gates["training"]["status"] = "fail"
        self.assertEqual(c.summarize(gates), "fail")

    def test_empty_inventory_variable_is_explicit_skip_only_for_nightly(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            "os.environ", CK_MODEL_INVENTORY=""
        ), patch("sys.argv", ["certify", "--nightly", "--output", tmp]):
            self.assertEqual(c.main(), 0)
            self.assertEqual(c.read(Path(tmp) / "summary.json")["status"], "skip")

    def test_missing_checkpoint_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                c.summarize(c.execute(c.INK, None, Path(tmp) / "run")), "fail"
            )

    def test_successful_process_without_required_checks_fails(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            c.subprocess, "run"
        ) as run:
            folder = Path(tmp) / "model"

            def incomplete(*args, **kwargs):
                c.write(folder / "gates.json", c.initial())
                return c.subprocess.CompletedProcess([], 0)

            run.side_effect = incomplete
            gates = c.execute("qwen3.5-4b", tmp, folder)
            self.assertIn("memory_planning", gates["execution"]["reason"])
            self.assertEqual(c.summarize(gates), "fail")

    def test_all_model_check_distinguishes_partial_from_certified(self):
        with tempfile.TemporaryDirectory() as tmp:
            inventory = Path(tmp) / "inventory.json"
            c.write(inventory, {name: tmp for name in c.MODELS})
            args = ["certify", "--inventory", str(inventory), "--output", tmp]

            def sample(key, path, folder):
                gates = c.initial()
                for name in c.required(key):
                    gates[name] = {"status": "pass"}
                return gates

            with patch.object(c, "execute", sample), patch("builtins.print"):
                with patch("sys.argv", args + ["--strict"]):
                    self.assertEqual(c.main(), 1)
                report = c.read(Path(tmp) / "summary.json")
                self.assertEqual(len(report["models"]), 7)
                self.assertEqual(report["gate_counts"]["training"]["unverified"], 7)
                self.assertEqual(report["certified"], 0)
                with patch("sys.argv", args + ["--nightly"]):
                    self.assertEqual(c.main(), 0)
                report = c.read(Path(tmp) / "summary.json")
                self.assertEqual(len(report["models"]), 5)
                self.assertEqual(report["certified"], 0)
