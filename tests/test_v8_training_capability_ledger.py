from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "version/v8/scripts/build_training_capability_ledger_v8.py"
REPORT = ROOT / "docs/site/_pages/v8-training-capability-ledger.html"


class TrainingCapabilityLedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("training_capability_ledger_v8_test", SCRIPT)
        assert spec is not None and spec.loader is not None
        cls.ledger = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ledger)

    def test_ledger_is_derived_and_does_not_claim_execution(self) -> None:
        document = self.ledger.inventory()
        self.assertGreater(document["provider_count"], 100)
        self.assertEqual(document["execution_evidence"], "NOT_MEASURED_BY_MAP_INVENTORY")
        self.assertEqual(REPORT.read_text(encoding="utf-8"), self.ledger.render_html(document))
        self.assertTrue(any(row["declared_backward"] for row in document["providers"] if row["family"] == "fp32-tagged"))
        self.assertIn("packed_projection_backward", {row["id"] for row in document["providers"] if row["family"] == "quantized" and row["declared_backward"]})

    def test_dtype_tags_and_missing_backward_mode_are_distinct(self) -> None:
        family = self.ledger._family
        self.assertEqual(family({"id": "gemm_q4_k", "quant": {"weight": "q4_k"}}, Path("gemm_q4_k.json")), "quantized")
        self.assertEqual(family({"id": "rmsnorm_bf16_storage", "quant": {"output": "fp32"}}, Path("rmsnorm_bf16_storage.json")), "bf16-tagged")
        self.assertEqual(family({"id": "gemm_backward_f32", "quant": {"output": "fp32"}}, Path("gemm_backward_f32.json")), "fp32-tagged")
        document = self.ledger.inventory()
        uncertain = [row for row in document["providers"] if row["backward_named_without_mode"]]
        self.assertEqual(uncertain, [])
        for name in ("routed_relu2_experts_checked_iq4_nl", "affine_qdq_u8_f32", "gemm_q4k"):
            self.assertEqual(family({"id": name}, Path(name + ".json")), "quantized")
        self.assertNotEqual(family({"id": "mask_u8"}, Path("mask_u8.json")), "quantized")

    def test_packed_formats_match_training_and_direct_providers(self):
        from version.v8.training.packed_projection import FORMATS
        ledger = self.ledger.inventory()
        formats = ledger["frozen_backward_formats"]
        self.assertEqual(set(ledger["quantized_backward_formats"]), set(FORMATS) - {"bf16"})
        for fmt in ("int8", "fp8_e4m3fn"):
            self.assertIn("packed_projection_backward", ledger["quantized_backward_formats"][fmt])
        self.assertIn("nf4", ledger["quantized_backward_formats"])
        self.assertEqual(set(formats), set(FORMATS))
        self.assertEqual(set(ledger["integer_activation_backward"]), {"int4", "int8"})
        for name, providers in formats.items():
            self.assertIn("packed_projection_backward", providers)
        for name in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q4_k"):
            for op in ("gemm", "gemv"):
                self.assertIn(f"{op}_{name}_backward", formats[name])
        rows = {row["id"]: row for row in ledger["providers"]}
        self.assertEqual(rows["latent_mxfp4_checked"]["family"], "quantized")
        self.assertEqual(rows["packed_projection_forward"]["gradient_rules"], ["packed_projection_backward"])
        self.assertNotIn("gradient_rules", rows["latent_mxfp4_checked"])

    def test_shared_backward_counts_sources_once_and_preserves_roles(self):
        ledger = self.ledger.inventory()
        groups = {g["backward"]: g for g in ledger["shared_adjoints"]}
        for family, bindings in ledger["inference_bindings"].items():
            sources = {r["forward"] for g in groups.values() for r in g["routes"]
                       if r["family"] == family and r["inference"]}
            self.assertEqual(sources, set(bindings["paired"]))
        linear = groups["linear_rows_backward_train_f32"]
        roles = {r["forward"]: r["weights"] for r in linear["routes"]}
        self.assertEqual(roles["linear_rows_checked_f32"], ["weight", "bias?"])
        for kid in ("linear_rows_checked_no_bias_f32", "linear_rows_checked_no_bias_lanes8_f32"):
            self.assertEqual(roles[kid], ["weight"])
        packed = groups["packed_projection_backward"]["routes"]
        self.assertTrue(all(r["inputs"] == ["input"] and not r["weights"] for r in packed))

    def test_shared_reduction_is_counted_once_across_source_families(self):
        rows = self.ledger.inventory()["shared_adjoints"]
        groups = [r for r in rows if r["backward"] == "indexed_rows_backward_train_f32"]
        self.assertEqual(len(groups), 1)
        sources = set(groups[0]["inference"])
        self.assertTrue({"broadcast_add_rows_bf16_checked",
                         "broadcast_add_rows_checked_f32"} <= sources)
        for group in rows:
            self.assertEqual(group["inference"], sorted(set(group["inference"])))
            self.assertLessEqual(set(group["inference"]), set(group["forward"]))

    def test_shared_backward_distinguishes_variants_and_composition(self):
        groups = {g["backward"]: g for g in self.ledger.inventory()["shared_adjoints"]}
        erf = "gelu_rows_erf_checked_f32"
        self.assertIn(erf, groups["activation_train_bf16_backward"]["inference"])
        self.assertIn(erf, groups["gelu_erf_backward_checked_f32"]["inference"])
        self.assertNotIn(erf, groups["activation_train_f32_backward"]["inference"])
        source = "broadcast_add_rows_bf16_checked"
        self.assertIn(source, groups["binary_bf16_train_backward"]["inference"])
        reduction = groups["indexed_rows_backward_train_f32"]
        self.assertEqual(reduction["inference"].count(source), 1)
        self.assertEqual({r["path"] for r in reduction["routes"] if r["forward"] == source},
                         {"reduce shared input", "reduce shared parameter"})

    def test_inference_binding_partition_requires_explicit_rule_or_rewrite(self):
        ledger = self.ledger.inventory()
        for family, groups in ledger["inference_bindings"].items():
            paired, unpaired = set(groups["paired"]), set(groups["unpaired"])
            ids = {r["id"] for r in ledger["providers"]
                   if r["declared_inference"] and r["family"] == family}
            self.assertFalse(paired & unpaired)
            self.assertEqual(paired | unpaired, ids)
        self.assertIn("silu_flat_f32_checked", ledger["inference_bindings"]["fp32-tagged"]["paired"])
        for name in ("add_rows_checked_f32", "add_weight_vector_checked_f32", "broadcast_add_rows_checked_f32"):
            self.assertIn(name, ledger["inference_bindings"]["fp32-tagged"]["paired"])
        for name in ("broadcast_add_rows_bf16_checked", "linear_rows_bf16_checked", "linear_rows_bias_bf16_checked"):
            self.assertIn(name, ledger["inference_bindings"]["bf16-tagged"]["paired"])
        self.assertIn("silu_bf16_checked", ledger["inference_bindings"]["bf16-tagged"]["paired"])

    def test_decoder_exclusion_requires_a_frozen_external_boundary(self):
        name = "decoder_features_sequence_checked_f32"
        inventory = self.ledger.inventory()
        row = next(r for r in inventory["providers"] if r["id"] == name)
        self.assertIn("stop-gradient", row["gradient_exclusion"])
        import json
        provider = json.loads((self.ledger.ROOT / row["map"]).read_text())
        self.assertEqual(provider["training_contract"]["frozen_forward"], {
            "inputs": "nondifferentiable", "outputs": "stop_gradient", "parameters": "external_frozen",
        })
        self.assertEqual([p["dtype"] for p in provider["inputs"]], ["i32"])
        self.assertFalse(provider.get("weights"))

    def test_missing_provider_mode_and_test_path_are_rejected(self):
        validate = self.ledger.validate_training_references
        row = dict(id="dx", declared_backward=False, test_paths=[])
        rules = {"linear": dict(status="ready", backward_ops=[],
                                frozen_input_only={"operation": {"kernel_id": "dx"}})}
        for providers in ([], [row]):
            with self.assertRaisesRegex(ValueError, "requires backward provider dx"):
                validate(providers, rules)
        row.update(declared_backward=True, test_paths=["tests/nonexistent_vjp.py"])
        with self.assertRaisesRegex(ValueError, "missing test"):
            validate([row], rules)

    def test_authoring_and_map_operations_do_not_infer_compiler_certification(self) -> None:
        document = self.ledger.inventory()
        modules = {row["name"]: row for row in document["authoring_modules"]}
        self.assertIn("Linear", modules)
        self.assertIn("RMSNorm", modules)
        self.assertIn("TransformerBlock", modules)
        self.assertEqual(modules["Linear"]["lowering_evidence"], "NOT_ASSESSED_BY_MAP_INVENTORY")
        self.assertEqual(modules["Linear"]["backward_evidence"], "NOT_ASSESSED_BY_MAP_INVENTORY")
        self.assertTrue(document["authoring_source_sha256"])
        self.assertTrue(document["operations"])
        for operation in document["operations"]:
            self.assertEqual(operation["semantic_operation"], "NOT_MAPPED_BY_MAP_INVENTORY")
            self.assertEqual(operation["authoring_module"], "NOT_MAPPED_BY_MAP_INVENTORY")
            self.assertEqual(operation["generated_training_evidence"], "NOT_MEASURED_BY_MAP_INVENTORY")
            matching = [row for row in document["providers"]
                        if (row["family"], row["op"]) == (operation["family"], operation["map_op"])]
            self.assertEqual(operation["provider_ids"], [row["id"] for row in matching])
            self.assertEqual(operation["declared_backward_ids"],
                             [row["id"] for row in matching if row["declared_backward"]])


if __name__ == "__main__":
    unittest.main()
