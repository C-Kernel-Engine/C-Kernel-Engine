from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "version" / "v8" / "scripts" / "run_training_workflow_v8.py"
VISUALIZER = ROOT / "version" / "v8" / "tools" / "open_ir_visualizer_v8.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_training_workflow_v8_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_visualizer():
    spec = importlib.util.spec_from_file_location("open_ir_visualizer_v8_training_test", VISUALIZER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class V8TrainingWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.workflow = _load()

    def test_gradient_health_tracks_scale_without_rejecting_matching_zeros(self):
        result = self.workflow._compare_named_snapshot(
            np.array([0, 0, 1e-4, 1e4]), np.array([0, 1, 1, 1]),
            ["inactive", "lost", "tiny", "large"], [1] * 4, atol=1e-6, gradient=True)
        self.assertFalse(result["passed"])
        self.assertTrue(result["tensors"][0]["passed"])
        self.assertEqual([t["gradient_health"]["signal"] for t in result["tensors"]],
                         ["BOTH_ZERO", "ZERO_VS_NONZERO", "SMALL_VS_REFERENCE", "LARGE_VS_REFERENCE"])

    def test_named_update_comparison_reports_gradient_ownership_and_rejects_routing(self) -> None:
        expected = np.array([1000.0, 0.0, 2.0], dtype=np.float32)
        actual = np.array([1000.0, 1.0, 2.0], dtype=np.float32)
        result = self.workflow._compare_named_snapshot(
            actual, expected, ["layer.0.weight", "layer.1.weight"], [2, 1], atol=0.005)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_tensors"], ["layer.0.weight"])
        self.assertEqual((result["worst_tensor"], result["worst_index"]), ("layer.0.weight", 1))
        self.assertEqual(result["tensor_count"], 2)
        self.assertTrue(self.workflow._gradient_routing_negative_control(
            ["layer.0.weight", "layer.1.weight"], [2, 1])["passed"])
        nonfinite = self.workflow._compare_named_snapshot(
            np.array([np.nan, 0.0, 2.0], dtype=np.float32), expected,
            ["layer.0.weight", "layer.1.weight"], [2, 1], atol=0.005)
        self.assertFalse(nonfinite["passed"])
        self.assertEqual(nonfinite["tensors"][0]["status"], "NONFINITE")
        with self.assertRaisesRegex(RuntimeError, "unique named tensor slots"):
            self.workflow._compare_named_snapshot(actual, expected, ["same", "same"], [2, 1], atol=0.005)

    def test_nonboundary_nonfinite_logits_remain_failed_at_finite_update_boundary(self) -> None:
        state = self.workflow._new_microstep_parity_state()
        good = self.workflow._compare_named_snapshot(
            np.array([1.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
            ["logits"], [1], atol=0.0)
        bad = self.workflow._compare_named_snapshot(
            np.array([np.nan], dtype=np.float32), np.array([1.0], dtype=np.float32),
            ["logits"], [1], atol=0.0)
        for microstep, comparison in ((1, good), (2, bad), (3, good), (4, good)):
            self.workflow._observe_microstep_parity(
                state, microstep, comparison, 1.0, 1.0, loss_tol=0.0)
        window = self.workflow._close_microstep_parity_window(state)
        for microstep in range(5, 9):
            self.workflow._observe_microstep_parity(
                state, microstep, good, 1.0, 1.0, loss_tol=0.0)
        next_window = self.workflow._close_microstep_parity_window(state)
        self.assertTrue(good["passed"])
        self.assertFalse(window["passed"])
        self.assertTrue(next_window["passed"])
        self.assertFalse(state["passed"])
        self.assertFalse(self.workflow._trajectory_passed(
            state, [{"passed": True}, {"passed": True}], {"passed": True}))
        self.assertIsNone(state["max_logits_abs_diff"])
        self.assertEqual(state["first_failed_microstep"]["microstep"], 2)
        self.assertEqual(window["first_failed_microstep"]["logits"]["tensors"][0]["status"], "NONFINITE")
        self.assertTrue(self.workflow._microstep_sticky_negative_control()["passed"])

    def test_nonfinite_loss_is_recorded_without_zero_error(self) -> None:
        state = self.workflow._new_microstep_parity_state()
        good = self.workflow._compare_named_snapshot(
            np.array([1.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
            ["logits"], [1], atol=0.0)
        result = self.workflow._observe_microstep_parity(
            state, 1, good, float("nan"), 1.0, loss_tol=0.0)
        self.assertFalse(result["passed"])
        self.assertIsNone(result["loss_abs_diff"])
        self.assertIsNone(state["max_loss_abs_diff"])
        self.assertEqual(state["first_failed_microstep"]["loss_status"], "NONFINITE")

    def test_svg_sample_quality_is_separate_from_training_certification(self) -> None:
        complete = '<svg xmlns="http://www.w3.org/2000/svg"><rect width="2" height="3"/></svg>'
        self.assertTrue(self.workflow._svg_sample_quality(complete)["well_formed_svg"])
        self.assertFalse(self.workflow._svg_sample_quality("<svg")["well_formed_svg"])
        self.assertFalse(self.workflow._svg_sample_quality("\x00")["well_formed_svg"])
        probe = {"new_tokens_requested": 48, "new_tokens_generated": 48,
                 "budget_exhausted": True, "stop_reason": "token_budget_exhausted"}
        quality = self.workflow._svg_sample_quality("<svg", probe)
        self.assertFalse(quality["well_formed_svg"])
        self.assertTrue(quality["budget_exhausted"])

    def test_corpus_sources_are_pinned_and_split_before_tokenization(self) -> None:
        spec = json.loads(self.workflow.CORPUS_SPEC.read_text(encoding="utf-8"))
        self.assertNotEqual(spec["train"]["path"], spec["validation"]["path"])
        for split in ("train", "validation"):
            source = ROOT / spec[split]["path"]
            self.assertEqual(self.workflow._git_blob(source), spec[split]["git_blob"])
            self.assertEqual(len(spec[split]["source_revision"]), 40)
            self.assertEqual(len(spec[split]["source_blob"]), 40)
            self.assertEqual(source.stat().st_size, spec[split]["token_count"])
        self.assertEqual(spec["tokenizer"]["vocab_size"], 256)

    def test_frozen_svg_documents_are_complete_separate_and_byte_exact(self) -> None:
        spec_path = ROOT / "version/v8/training/svg_single_document_v1.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = argparse.Namespace(
                corpus=spec_path, tokenizer="byte", vocab_size=256,
                max_train_tokens=0, max_validation_tokens=0,
            )
            train, validation, corpus = self.workflow._load_corpus(args, root / "tokens", "python3")
            self.assertEqual(corpus["domain"], "svg_xml")
            self.assertEqual(len(train), spec["train"]["token_count"])
            self.assertEqual(len(validation), spec["validation"]["token_count"])
            self.assertNotEqual(corpus["splits"]["train"]["git_blob"], corpus["splits"]["validation"]["git_blob"])
            self.assertTrue(all(row["source_complete_document"] and row["consumed_complete_document"]
                                and row["tokenized_tokens"] == row["consumed_tokens"]
                                for row in corpus["svg_documents"].values()))
            for split, field in (("train", "max_train_tokens"), ("validation", "max_validation_tokens")):
                setattr(args, field, 16)
                with self.assertRaisesRegex(RuntimeError, f"{split} SVG token limit 16 truncates"):
                    self.workflow._load_corpus(args, root / f"{split}_limited_tokens", "python3")
                setattr(args, field, int(spec[split]["token_count"]))
                _, _, exact_corpus = self.workflow._load_corpus(
                    args, root / f"{split}_exact_tokens", "python3"
                )
                self.assertTrue(exact_corpus["svg_documents"][split]["consumed_complete_document"])
                setattr(args, field, 0)

            duplicate = copy.deepcopy(spec)
            duplicate["validation"]["git_blob"] = duplicate["train"]["git_blob"]
            duplicate_path = root / "duplicate.json"
            duplicate_path.write_text(json.dumps(duplicate))
            args.corpus = duplicate_path
            with self.assertRaisesRegex(RuntimeError, "separate complete documents"):
                self.workflow._load_corpus(args, root / "duplicate_tokens", "python3")

            invalid_source = root / "invalid.svg"
            invalid_source.write_text('<svg xmlns="http://www.w3.org/2000/svg"><script/></svg>')
            invalid = copy.deepcopy(spec)
            invalid["train"].update({
                "path": str(invalid_source), "git_blob": self.workflow._git_blob(invalid_source),
                "token_count": invalid_source.stat().st_size,
            })
            invalid_path = root / "invalid.json"
            invalid_path.write_text(json.dumps(invalid))
            args.corpus = invalid_path
            with self.assertRaisesRegex(RuntimeError, "unsupported element"):
                self.workflow._load_corpus(args, root / "invalid_tokens", "python3")

            truncated = copy.deepcopy(spec)
            truncated["train"]["token_count"] -= 1
            truncated_path = root / "truncated.json"
            truncated_path.write_text(json.dumps(truncated))
            args.corpus = truncated_path
            with self.assertRaisesRegex(RuntimeError, "one complete source document"):
                self.workflow._load_corpus(args, root / "truncated_tokens", "python3")

    def test_final_short_batch_preserves_exact_token_presentations(self) -> None:
        batches = self.workflow._batches(np.arange(10, dtype=np.int32), seq_len=4, epochs=3)
        self.assertEqual(sum(row[2] for row in batches), 30)
        self.assertEqual([row[2] for row in batches[:3]], [4, 4, 2])
        self.assertTrue(all(row[0].shape == (4,) and row[1].shape == (4,) for row in batches))

    def test_training_configuration_records_requested_circuit_and_tokenizer(self) -> None:
        args = argparse.Namespace(
            layers=10, d_model=64, hidden=128, num_heads=8, num_kv_heads=2,
            vocab_size=384, tokenizer="bpe", seq_len=64, epochs=3, grad_accum=4,
            lr=3e-4, beta1=.9, beta2=.999, eps=1e-8, weight_decay=.01,
        )
        config = self.workflow._training_config(args)
        self.assertEqual((config["layers"], config["heads"], config["kv_heads"]), (10, 8, 2))
        self.assertEqual((config["tokenizer"], config["vocab_size"]), ("bpe", 384))

    def test_v8_export_adds_loader_header_and_rebases_file_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); raw = root / "raw"; out = root / "out"; raw.mkdir()
            (raw / "weights.bump").write_bytes(b"abcdefgh")
            (raw / "weights_manifest.json").write_text(json.dumps({"entries": [{"name": "w", "offset": 4}]}) + "\n")
            config = root / "config.json"; config.write_text("{}\n")
            self.workflow._export_v8_bundle(raw, config, out)
            self.assertEqual((out / "weights.bump").read_bytes()[:8], b"BUMPWGT4")
            manifest = json.loads((out / "weights_manifest.json").read_text())
            self.assertEqual(manifest["entries"][0]["offset"], 132)
            self.assertEqual((out / "weights.bump").read_bytes()[128:], b"abcdefgh")

    def test_workflow_does_not_delegate_training_to_v7_cli(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn('"train-e2e"', source)
        self.assertNotIn('"train", "--run"', source)
        self.assertIn('"v7_training_cli_invoked": False', source)

    def test_generated_runtime_persists_token_weighted_accumulation_count(self) -> None:
        source = (ROOT / "version" / "v8" / "scripts" / "codegen_train_runtime_v8.py").read_text(encoding="utf-8")
        self.assertIn("g_accum_tokens", source)
        self.assertIn("ck_train_get_accum_tokens", source)
        self.assertIn("total_tokens = g_accum_tokens", source)
        self.assertNotIn("int accum_denom = (g_accum_step > 0)", source)

    def test_checkpoint_identity_binds_runtime_dataset_config_and_cursor(self) -> None:
        config = {"seq_len": 32, "epochs": 10, "grad_accum": 8, "lr": 3e-4}
        doc = {
            "schema": "cke.v8.training_checkpoint.v1", "complete": True,
            "runtime_contract_sha256": "a" * 64,
            "training_config_sha256": self.workflow._json_sha256(config),
            "training_config": config, "dataset_sha256": "b" * 64,
            "next_microstep": 11, "total_microsteps": 100,
            "optimizer_step": 1, "accum_counter": 3, "accum_tokens": 96,
            "files": {name: {"file": name, "numel": 1, "sha256": "c" * 64}
                      for name in ("weight", "optimizer_state", "accum")},
        }
        doc["checkpoint_identity_sha256"] = self.workflow._checkpoint_identity(doc)
        expected = {"runtime_contract_sha256": "a" * 64,
                    "training_config_sha256": self.workflow._json_sha256(config),
                    "dataset_sha256": "b" * 64, "total_microsteps": 100, "grad_accum": 8}
        self.workflow._validate_checkpoint_document(doc, expected)
        for field in ("runtime_contract_sha256", "dataset_sha256"):
            altered = dict(expected); altered[field] = "0" * 64
            with self.assertRaises(RuntimeError):
                self.workflow._validate_checkpoint_document(doc, altered)
        altered_doc = copy.deepcopy(doc); altered_doc["next_microstep"] += 1
        with self.assertRaises(RuntimeError):
            self.workflow._validate_checkpoint_document(altered_doc, expected)

    def test_workflow_emits_visualizer_trajectory_and_scoped_performance_evidence(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("open_ir_visualizer_v8.py", source)
        self.assertIn("training_pipeline_latest.json", source)
        self.assertIn("final_partial_flush_wrong_lr", source)
        self.assertIn("generated_c_tokens_per_second", source)
        self.assertIn("generation_tokens_match", source)
        self.assertNotIn('"start_microstep": int(', source)

    def test_training_manifest_detects_hash_missing_and_run_identity_failures(self) -> None:
        visualizer = _load_visualizer()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            identity = {
                "run_id": "run-1", "case_id": "case-1", "repository_commit": "a" * 40,
                "training_config_sha256": "b" * 64, "corpus_spec_sha256": "c" * 64,
                "train_token_ids_sha256": "d" * 64,
            }
            artifact = root / "parity.json"
            artifact.write_text(json.dumps({"experiment_identity": identity, "steps": []}) + "\n")
            manifest = {
                "schema": "cke.v8.training_experiment_manifest.v1", "identity": identity,
                "verdict": {"status": "PASS", "passed": True},
                "artifacts": [{
                    "role": "pytorch_parity", "path": artifact.name, "required": True,
                    "sha256": self.workflow._sha256(artifact),
                }],
            }
            manifest_path = root / "training_experiment_manifest.json"
            manifest_path.write_text(json.dumps(manifest) + "\n")
            result = visualizer.validate_training_experiment_manifest(manifest, manifest_path)
            self.assertEqual(result["status"], "MATCHED")
            self.assertEqual(result["certification_status"], "PASS")

            artifact.write_text(json.dumps({
                "experiment_identity": {**identity, "run_id": "wrong-run"}, "steps": [],
            }) + "\n")
            manifest["artifacts"][0]["sha256"] = self.workflow._sha256(artifact)
            mismatch = visualizer.validate_training_experiment_manifest(manifest, manifest_path)
            self.assertEqual(mismatch["status"], "MISMATCH")
            self.assertTrue(any(row["reason"] == "artifact_identity" for row in mismatch["failures"]))

            artifact.unlink()
            missing = visualizer.validate_training_experiment_manifest(manifest, manifest_path)
            self.assertEqual(missing["status"], "MISMATCH")
            self.assertTrue(any(row.get("status") == "MISSING" for row in missing["failures"]))

    def test_v8_runbook_exposes_bounded_training_workflow(self) -> None:
        required = (
            'id="certified-fp32-training"',
            "make v8-training-certify-fp32",
            "make v8-training-workflow-fp32",
            "training_workflow_latest.json",
            "checkpoints/latest.json",
            "ir_report.html",
            "backprop_stitch_runtime_latest.json",
            "open_ir_visualizer_v8.py",
            "v8 training IR builder",
            "LoRA/QLoRA",
        )
        for path in (ROOT / "docs/site/_pages/v8-runbook.html", ROOT / "docs/site/v8-runbook.html"):
            runbook = path.read_text(encoding="utf-8")
            for marker in required:
                with self.subTest(path=path.name, marker=marker):
                    self.assertIn(marker, runbook)
            self.assertNotIn("Training workflows remain in <code>v7</code>.", runbook)
            self.assertNotIn("v7 still owns the promoted training/backprop visualizer lane", runbook)


if __name__ == "__main__":
    unittest.main()
