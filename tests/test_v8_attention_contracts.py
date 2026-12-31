#!/usr/bin/env python3

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
V8_ROOT = REPO_ROOT / "version" / "v8"
SCRIPT = V8_ROOT / "scripts" / "resolve_attention_contracts_v8.py"
SPEC = importlib.util.spec_from_file_location("resolve_attention_contracts_v8", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
resolver = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = resolver
SPEC.loader.exec_module(resolver)

QWEN3VL_FP16_ATTENTION = "decoder.attention.fp16_cache"


sys.path.insert(0, str(V8_ROOT / "scripts"))
import build_ir_v8 as builder


class AttentionGeometryTests(unittest.TestCase):
    def test_bias_ownership_and_per_layer_widths(self):
        from itertools import product

        config = {"embed_dim": 12, "head_dim": 4, "num_heads": 4, "num_kv_heads": 2,
                  "layer_q_head_dim": [3], "layer_k_head_dim": [3], "layer_v_head_dim": [5]}
        for mask in product((False, True), repeat=3):
            for mode in ("prefill", "decode"):
                with self.subTest(mask=mask, mode=mode):
                    ops, entries, expected = [], [], {}
                    for port, width, biased in zip("qkv", (12, 6, 10), mask):
                        name = port + "_proj"
                        weights = {"w" + port: name}
                        entries.append({"name": name, "shape": [width, 12]})
                        if biased:
                            weights["b" + port] = port + "_bias"
                            entries.append({"name": port + "_bias", "shape": [width]})
                            expected[name] = width
                        ops.append({"op": name, "layer": 0, "weights": weights, "kernel": "fixture_linear"})
                    manifest = {"config": config, "entries": entries}
                    registry = {"kernels": [{"id": "bias_add"}, {"id": "fixture_linear",
                                            "inputs": [{"name": "bias"}]}]}
                    result = builder.insert_bias_add_ops(ops, registry, manifest, mode)
                    explicit = {op["bias_for"]: op["params"]["_output_dim"]
                                for op in result if op["op"] == "bias_add"}
                    self.assertEqual(explicit, expected if mode == "decode" else {})
                    for port, op in zip("qkv", ops):
                        self.assertEqual("b" + port in op["weights"], mode == "prefill" and op["op"] in expected)

    def test_bad_projection_or_bias_is_named_even_with_matching_element_count(self):
        config = {"num_heads": 4, "num_kv_heads": 2, "head_dim": 3, "embed_dim": 12}
        op = {"op": "k_proj", "layer": 0, "weights": {"wk": "keys", "bk": "bias"}}
        for name, shape in (("keys", [12, 6]), ("bias", [2, 3])):
            manifest = {"config": config, "entries": [{"name": name, "shape": shape}]}
            with self.assertRaisesRegex(builder.BuildDiagnosticError, f"layer=0 op=k_proj tensor={name}"):
                builder._validate_attention_projection_shapes([op], manifest)
        packed = {"op": "qkv_packed_proj", "layer": 0, "weights": {"attn_qkv": "packed"}}
        with self.assertRaisesRegex(builder.BuildDiagnosticError, "packed.*expected=\\[24, 12"):
            builder._validate_attention_projection_shapes([packed], {
                "config": config, "entries": [{"name": "packed", "shape": [12, 24]}]})
        with self.assertRaisesRegex(RuntimeError, "requires bias_add"):
            builder.insert_bias_add_ops([op], {}, {"config": config}, "decode")

    def test_missing_projection_evidence_is_reported_or_rejected(self):
        base = {"num_heads": 4, "num_kv_heads": 2, "head_dim": 3, "embed_dim": 12}
        for reason, weights, entries, dims in (
            ("missing weight binding", {}, [], base),
            ("absent from manifest", {"wk": "keys"}, [], base),
            ("missing logical tensor shape", {"wk": "keys"}, [{"name": "keys"}], base),
            ("missing circuit dimensions", {"wk": "keys"}, [{"name": "keys", "shape": [6, 12]}], {}),
            ("absent from manifest", {"wk": "keys", "bk": "offset"},
             [{"name": "keys", "shape": [6, 12]}], base),
        ):
            with self.subTest(reason=reason, weights=weights):
                op = {"op": "k_proj", "layer": 3, "weights": weights}
                manifest = {"entries": entries, "config": dict(dims)}
                builder._validate_attention_projection_shapes([op], manifest, "prefill")
                evidence, = op["incomplete_projection_evidence"]
                self.assertIn(reason, evidence["summary"])
                self.assertEqual(evidence["location"]["phase"], "prefill")
                manifest["config"]["numerical_contract_mode"] = "production"
                with self.assertRaises(builder.BuildDiagnosticError) as caught:
                    builder._validate_attention_projection_shapes([op], manifest, "prefill")
                self.assertEqual(caught.exception.diagnostic, evidence)

    def test_duplicate_explicit_projection_bias_rejected(self):
        projection = {"op": "k_proj", "kernel": "gemv", "layer": 2, "weights": {"bk": "offset"}}
        extra = {"op": "bias_add", "bias_for": "k_proj", "layer": 2, "weights": {"bk": "offset"}}
        with self.assertRaisesRegex(builder.BuildDiagnosticError, "ATTENTION BIAS FAULT"):
            builder.insert_bias_add_ops([projection, extra], {"kernels": [{"id": "bias_add"}]}, {}, "decode")

    def test_unknown_storage_dtype_cannot_be_overridden_by_a_valid_provider(self):
        with self.assertRaisesRegex(RuntimeError, "unsupported persistent KV dtype 'int8'"):
            builder._hydrate_manifest_template({"config": {"model": "qwen35", "decode_kv_cache_dtype": "int8"}})

    def test_group_count_uses_resolved_cache_source(self):
        with self.assertRaisesRegex(ValueError, "query_width=13"):
            builder.apply_layer_attention_dims("attn", {}, 0, {
                "num_heads": 3, "head_dim": 4, "layer_q_dim": [13]})
        with self.assertRaisesRegex(ValueError, "kv_heads=0"):
            builder.apply_layer_attention_dims("attn", {}, 0, {"num_heads": 3, "num_kv_heads": 0})
        for heads in (1, 2, 6):
            builder.apply_layer_attention_dims("attn", {}, 0, {"num_heads": 6, "num_kv_heads": heads})
        with self.assertRaisesRegex(ValueError, "query_heads=6.*kv_heads=4"):
            builder.apply_layer_attention_dims("attn_sliding_shared_kv", {}, 1, {
                "num_heads": 6, "layer_num_kv_heads": [4, 2], "layer_kv_source": [0, 0]})

    def test_partial_overlap_wrong_owner_and_valid_reuse(self):
        config = {"num_layers": 3, "layer_kv_policy": ["produce", "produce", "reuse"],
                  "layer_kv_source": [0, 1, 0], "num_kv_heads": 2, "head_dim": 4}
        builder._materialize_compact_kv_layout(config)
        self.assertEqual(config["kv_cache_token_stride_total"], 32)
        builder._materialize_compact_kv_layout(config)
        for layer, offset in ((0, 1), (1, 7), (2, 16)):
            bad = copy.deepcopy(config)
            bad["layer_v_cache_offset"][layer] = offset
            with self.assertRaisesRegex(RuntimeError, "compact KV overlap"):
                builder._materialize_compact_kv_layout(bad)


class AttentionContractV8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.circuit_path = V8_ROOT / "circuits" / "qwen3vl.json"
        cls.circuit = resolver.load_json(cls.circuit_path)
        cls.qwen35_circuit_path = V8_ROOT / "circuits" / "qwen35.json"
        cls.qwen35_circuit = resolver.load_json(cls.qwen35_circuit_path)
        cls.vision_circuit_path = V8_ROOT / "circuits" / "qwen3_vl_vision.json"
        cls.vision_circuit = resolver.load_json(cls.vision_circuit_path)
        cls.contracts = resolver.load_json(resolver.DEFAULT_CONTRACTS)
        cls.linear_contracts = resolver.load_json(resolver.DEFAULT_LINEAR_CONTRACTS)
        cls.kernels = resolver.load_kernel_capabilities()

    def resolve(self, phase: str, mode: str = "bringup"):
        return resolver.resolve_contract(
            copy.deepcopy(self.circuit),
            copy.deepcopy(self.contracts),
            copy.deepcopy(self.kernels),
            operation=QWEN3VL_FP16_ATTENTION,
            phase=phase,
            mode=mode,
            source_circuit_path=self.circuit_path,
        )

    def resolve_qwen35(self, phase: str, mode: str = "bringup"):
        return resolver.resolve_contract(
            copy.deepcopy(self.qwen35_circuit),
            copy.deepcopy(self.contracts),
            copy.deepcopy(self.kernels),
            operation="decoder.attention",
            phase=phase,
            mode=mode,
            source_circuit_path=self.qwen35_circuit_path,
        )

    def test_registry_defines_complete_semantics(self) -> None:
        resolver.validate_contract_registry(copy.deepcopy(self.contracts))

    def test_shape_dispatch_rejects_missing_reduction_contract(self) -> None:
        contracts = copy.deepcopy(self.contracts)
        contracts["contracts"]["f16_flash_auto_qtile64"]["partition"][
            "below_threshold"
        ] = "missing_short_query_contract"
        with self.assertRaisesRegex(
            resolver.ContractError,
            "(?s)HARD CONTRACT FAULT.*references missing below_threshold",
        ):
            resolver.validate_contract_registry(contracts)

    def test_shape_dispatch_rejects_unvalidated_reduction_contract(self) -> None:
        contracts = copy.deepcopy(self.contracts)
        contracts["contracts"]["f16_online_single_range"]["status"] = "observed"
        with self.assertRaisesRegex(
            resolver.ContractError,
            "(?s)HARD CONTRACT FAULT.*references unvalidated below_threshold",
        ):
            resolver.validate_contract_registry(contracts)

    def test_f16_split_contract_declares_valid_rounded_scheduling_extent(self) -> None:
        contract = self.contracts["contracts"]["f16_online_fp32_merge"]
        self.assertEqual(contract["partition"]["kind"], "kv_chunks_by_workers")
        self.assertEqual(contract["partition"]["threshold"], 512)
        self.assertEqual(contract["partition"]["extent_source"], "valid_kv_rounded")
        self.assertEqual(contract["partition"]["extent_alignment"], 256)

    def test_kernel_overlay_matches_v8_kernel_maps(self) -> None:
        resolver.validate_kernel_overlay(copy.deepcopy(self.kernels))

    def test_gemma_fp16_q_probability_candidate_is_explicit_and_not_production(self) -> None:
        circuit_path = V8_ROOT / "circuits" / "gemma4.json"
        selector = "CK_ATTN_REDUCTION_F16_Q_PROB_ROUND_QTILE64_REGULAR_TAIL_NOSCALE"
        for operation, map_id in (
            ("decoder.attention.gemma4_full",
             "attention_forward_causal_head_major_gqa_prefill_append_f16cache_gemma4_fp16_q_prob"),
            ("decoder.attention.gemma4_sliding",
             "attention_forward_causal_head_major_gqa_prefill_append_f16cache_sliding_gemma4_fp16_q_prob"),
        ):
            circuit = resolver.load_json(circuit_path)
            request = circuit["required_contracts"][operation]["phases"]["prefill"]
            request["requires"]["numerics.attention_reduction"] = (
                "f16_q_prob_round_qtile64_regular_tail_noscale"
            )
            result = resolver.resolve_contract(
                circuit, copy.deepcopy(self.contracts), copy.deepcopy(self.kernels),
                operation=operation, phase="prefill", mode="bringup",
                source_circuit_path=circuit_path,
            )
            self.assertEqual(result["kernel"]["id"], map_id)
            self.assertEqual(result["kernel"]["selector"], selector)
            candidate_map = resolver.load_json(V8_ROOT / "kernel_maps" / f"{map_id}.json")
            reduction_arg = next(
                arg for arg in candidate_map["call_abi"]["params"]
                if arg["name"] == "reduction"
            )
            self.assertEqual(reduction_arg["source"], f"const:{selector}")
            with self.assertRaisesRegex(resolver.ContractError, "kernel implementation is observed"):
                resolver.resolve_contract(
                    circuit, copy.deepcopy(self.contracts), copy.deepcopy(self.kernels),
                    operation=operation, phase="prefill", mode="production",
                    source_circuit_path=circuit_path,
                )

    def test_decode_providers_do_not_alias_distinct_reduction_math(self) -> None:
        legacy = self.kernels["kernels"][
            "attention_forward_decode_head_major_gqa_flash_f16cache"
        ]
        explicit = self.kernels["kernels"][
            "attention_forward_decode_head_major_gqa_flash_f16cache_contract"
        ]
        self.assertEqual(set(legacy["supported_reductions"]), {"fp32_online"})
        self.assertEqual(
            set(explicit["supported_reductions"]),
            {"f16_online_fp32_merge"},
        )
        self.assertNotEqual(
            legacy["supported_reductions"]["fp32_online"]["function"],
            explicit["supported_reductions"]["f16_online_fp32_merge"]["function"],
        )

    def test_kernel_overlay_rejects_function_drift(self) -> None:
        kernels = copy.deepcopy(self.kernels)
        kernels["kernels"]["attention_forward_decode_head_major_gqa_flash_f16cache_contract"][
            "supported_reductions"
        ]["f16_online_fp32_merge"]["function"] = "wrong_function"
        with self.assertRaisesRegex(resolver.ContractError, "kernel map names"):
            resolver.validate_kernel_overlay(kernels)

    def test_topology_route_rejects_call_abi_drift(self) -> None:
        kernel_id = (
            "attention_forward_causal_head_major_gqa_prefill_append_"
            "f16cache_flash_auto_qtile64"
        )
        kernels = copy.deepcopy(self.kernels)
        kernel_map = resolver.load_json(
            V8_ROOT / "kernel_maps" / f"{kernel_id}.json"
        )
        route_workers = next(
            param
            for param in kernel_map["call_abi"]["params"]
            if param["name"] == "route_workers"
        )
        route_workers["source"] = "const:8"
        with tempfile.TemporaryDirectory(prefix="cke-v8-attention-route-") as tmp:
            map_path = Path(tmp) / f"{kernel_id}.json"
            map_path.write_text(json.dumps(kernel_map), encoding="utf-8")
            kernels["kernels"][kernel_id]["base_kernel_map"] = str(map_path)
            with self.assertRaisesRegex(
                resolver.ContractError,
                "runtime route is not ABI-owned by its map",
            ):
                resolver.validate_kernel_overlay(kernels)

    def test_decode_bringup_resolves_requested_contract(self) -> None:
        result = self.resolve("decode")
        self.assertEqual(result["reduction"]["id"], "f16_online_fp32_merge")
        self.assertEqual(
            result["kernel"]["id"],
            "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
        )
        self.assertTrue(result["kernel"]["explicit_selector"])
        self.assertNotIn("kernel uses legacy implicit selection", result["production_blockers"])

    def test_qwen35_decode_resolves_valid_rounded_extent_contract(self) -> None:
        result = self.resolve_qwen35("decode")
        self.assertEqual(
            result["reduction"]["id"],
            "f16_online_fp32_merge",
        )
        self.assertEqual(
            result["kernel"]["selector"],
            "CK_ATTN_REDUCTION_F16_ONLINE_FP32_MERGE",
        )
        self.assertEqual(
            result["reduction"]["semantics"]["partition"]["extent_source"],
            "valid_kv_rounded",
        )
        kernel_map = resolver.load_json(
            V8_ROOT
            / "kernel_maps"
            / "attention_forward_decode_head_major_gqa_flash_f16cache_contract.json"
        )
        reduction_arg = next(
            arg
            for arg in kernel_map["call_abi"]["params"]
            if arg["name"] == "reduction"
        )
        self.assertEqual(reduction_arg["source"], "resolved:kernel_selector")

    def test_prefill_bringup_resolves_separately(self) -> None:
        result = resolver.resolve_contract(
            copy.deepcopy(self.vision_circuit),
            copy.deepcopy(self.contracts),
            copy.deepcopy(self.kernels),
            operation="vision_encoder.attention",
            phase="prefill",
            mode="bringup",
            source_circuit_path=self.vision_circuit_path,
        )
        self.assertEqual(
            result["reduction"]["id"],
            "f16_kv_tiled64_fp32_softmax_fp64_sum_update",
        )
        self.assertEqual(
            result["kernel"]["id"],
            "attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided",
        )
        self.assertEqual(result["production_blockers"], [])
        self.assertEqual(result["phase"], "prefill")
        query_tiling = result["implementation"]["query_tiling"]
        self.assertEqual(query_tiling["selection"], "token_threshold")
        self.assertEqual(query_tiling["numerical_effect"], "none")
        self.assertEqual(query_tiling["key_tile_size"], 64)
        self.assertEqual(
            [(route["min_tokens"], route["max_tokens"], route["query_tile_size"])
             for route in query_tiling["routes"]],
            [(1, 1535, 64), (1536, None, 336)],
        )

    def test_query_tiling_rejects_shape_coverage_gap(self) -> None:
        kernels = copy.deepcopy(self.kernels)
        implementation = kernels["kernels"][
            "attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided"
        ]["implementation"]
        implementation["query_tiling"]["routes"][1]["min_tokens"] = 1537
        with self.assertRaisesRegex(
            resolver.ContractError,
            "HARD CONTRACT FAULT:.*query-tile coverage gap or overlap",
        ):
            resolver.validate_kernel_overlay(kernels)

    def test_qwen3vl_prefill_resolves_segmented_append_provider(self) -> None:
        result = self.resolve("prefill")
        self.assertEqual(
            result["kernel"]["id"],
            "attention_forward_causal_head_major_gqa_prefill_append_f16cache_flash_auto_qtile64",
        )
        self.assertEqual(
            result["requirements"]["execution.prefill_batching"],
            "segmented_append",
        )
        self.assertEqual(result["requirements"]["tensor.kv.dtype"], "fp16")
        self.assertEqual(
            result["reduction"]["id"],
            "f16_flash_auto_qtile64",
        )
        self.assertEqual(
            result["kernel"]["selector"],
            "CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED",
        )
        threading = self.kernels["kernels"][result["kernel"]["id"]][
            "implementation"
        ]["threading"]
        self.assertEqual(threading["runtime"], "ck_threadpool")
        self.assertEqual(
            threading["work_partition"],
            ["independent_query_blocks", "cooperative_kv_groups"],
        )
        routing = self.kernels["kernels"][result["kernel"]["id"]][
            "implementation"
        ]["work_partition_routing"]
        self.assertEqual(routing["selection"], "runtime_shape_topology")
        self.assertEqual(
            routing["routes"][0]["predicate"],
            {
                "num_heads": 24,
                "num_kv_heads": 4,
                "head_dim": 256,
                "query_tokens": 4096,
                "min_kv_tokens": 8192,
                "workers": 16,
            },
        )
        self.assertEqual(
            routing["routes"][0]["configuration"],
            {"query_tile_size": 128, "concurrent_query_tiles": 4},
        )
        self.assertEqual(threading["dispatch"], ["ck_threadpool_dispatch_n"])

    def test_qwen3vl_decode_keeps_worker_split_reduction(self) -> None:
        result = self.resolve("decode")
        self.assertEqual(result["reduction"]["id"], "f16_online_fp32_merge")
        self.assertEqual(
            result["kernel"]["selector"],
            "CK_ATTN_REDUCTION_F16_ONLINE_FP32_MERGE",
        )

    def test_production_rejects_unvalidated_circuit_request(self) -> None:
        self.circuit = copy.deepcopy(self.circuit)
        self.circuit["required_contracts"][QWEN3VL_FP16_ATTENTION]["phases"]["decode"]["validation"] = "observed"
        with self.assertRaisesRegex(resolver.ContractError, "Production contract resolution rejected"):
            self.resolve("decode", mode="production")

    def test_plain_dtype_is_not_a_reduction_contract(self) -> None:
        circuit = copy.deepcopy(self.circuit)
        circuit["required_contracts"][QWEN3VL_FP16_ATTENTION]["phases"]["decode"]["requires"][
            "numerics.attention_reduction"
        ] = "fp32"
        with self.assertRaisesRegex(resolver.ContractError, "ambiguous reduction"):
            resolver.resolve_contract(
                circuit,
                copy.deepcopy(self.contracts),
                copy.deepcopy(self.kernels),
                operation=QWEN3VL_FP16_ATTENTION,
                phase="decode",
                mode="bringup",
            )

    def test_unsupported_kernel_reduction_fails_without_fallback(self) -> None:
        circuit = copy.deepcopy(self.circuit)
        kernels = copy.deepcopy(self.kernels)
        circuit["required_contracts"][QWEN3VL_FP16_ATTENTION]["phases"]["decode"]["requires"][
            "numerics.attention_reduction"
        ] = "fp32_online"
        del kernels["kernels"]["attention_forward_decode_head_major_gqa_flash_f16cache"]
        with self.assertRaisesRegex(resolver.ContractError, "HARD CONTRACT FAULT: no kernel provides"):
            resolver.resolve_contract(
                circuit,
                copy.deepcopy(self.contracts),
                kernels,
                operation=QWEN3VL_FP16_ATTENTION,
                phase="decode",
                mode="bringup",
            )

    def test_production_accepts_only_fully_validated_explicit_route(self) -> None:
        circuit = copy.deepcopy(self.circuit)
        contracts = copy.deepcopy(self.contracts)
        kernels = copy.deepcopy(self.kernels)
        circuit["required_contracts"][QWEN3VL_FP16_ATTENTION]["phases"]["decode"]["validation"] = "validated"
        contracts["contracts"]["f16_online_fp32_merge"]["status"] = "validated"
        implementation = kernels["kernels"][
            "attention_forward_decode_head_major_gqa_flash_f16cache_contract"
        ]["supported_reductions"]["f16_online_fp32_merge"]
        implementation["status"] = "validated"
        implementation["explicit_selector"] = True
        result = resolver.resolve_contract(
            circuit,
            contracts,
            kernels,
            operation=QWEN3VL_FP16_ATTENTION,
            phase="decode",
            mode="production",
        )
        self.assertEqual(result["production_blockers"], [])

    def test_multiple_matching_kernels_fail_deterministically(self) -> None:
        kernels = copy.deepcopy(self.kernels)
        duplicate = copy.deepcopy(
            kernels["kernels"]["attention_forward_decode_head_major_gqa_flash_f16cache_contract"]
        )
        with tempfile.TemporaryDirectory(prefix="cke_v8_kernel_map_") as tmp:
            map_path = Path(tmp) / "attention_decode_duplicate.json"
            base_map = resolver.load_json(
                V8_ROOT
                / "kernel_maps"
                / "attention_forward_decode_head_major_gqa_flash_f16cache_contract.json"
            )
            base_map["id"] = "attention_decode_duplicate"
            map_path.write_text(json.dumps(base_map), encoding="utf-8")
            duplicate["base_kernel_map"] = str(map_path)
            kernels["kernels"]["attention_decode_duplicate"] = duplicate
            with self.assertRaisesRegex(resolver.ContractError, "HARD CONTRACT FAULT: multiple kernels provide"):
                resolver.resolve_contract(
                    copy.deepcopy(self.circuit),
                    copy.deepcopy(self.contracts),
                    kernels,
                    operation=QWEN3VL_FP16_ATTENTION,
                    phase="decode",
                    mode="bringup",
                )

    def test_pinned_provider_cannot_override_storage_contract(self) -> None:
        circuit = copy.deepcopy(self.circuit)
        request = circuit["required_contracts"][QWEN3VL_FP16_ATTENTION]["phases"]["decode"]
        request["provider_id"] = "attention_forward_decode_head_major_gqa_flash_f16cache_contract"
        request["requires"]["tensor.kv.dtype"] = "fp32"
        with self.assertRaisesRegex(resolver.ContractError, "no kernel provides"):
            resolver.resolve_contract(circuit, self.contracts, self.kernels,
                                      operation=QWEN3VL_FP16_ATTENTION, phase="decode", mode="bringup")

    def test_unknown_circuit_contract_field_is_a_hard_fault(self) -> None:
        circuit = copy.deepcopy(self.circuit)
        circuit["required_contracts"][QWEN3VL_FP16_ATTENTION]["phases"]["decode"]["fallback"] = "fp32"
        with self.assertRaisesRegex(resolver.ContractError, "(?s)HARD CONTRACT FAULT.*fallback"):
            resolver.resolve_contract(
                circuit,
                copy.deepcopy(self.contracts),
                copy.deepcopy(self.kernels),
                operation=QWEN3VL_FP16_ATTENTION,
                phase="decode",
                mode="bringup",
            )

    def test_missing_template_op_binding_is_a_hard_fault(self) -> None:
        circuit = copy.deepcopy(self.circuit)
        del circuit["required_contracts"][QWEN3VL_FP16_ATTENTION]["template_ops"]
        with self.assertRaisesRegex(resolver.ContractError, "(?s)HARD CONTRACT FAULT.*template_ops"):
            resolver.resolve_contract(
                circuit,
                copy.deepcopy(self.contracts),
                copy.deepcopy(self.kernels),
                operation=QWEN3VL_FP16_ATTENTION,
                phase="decode",
                mode="bringup",
            )

    def test_unknown_reduction_semantic_is_a_hard_fault(self) -> None:
        contracts = copy.deepcopy(self.contracts)
        contracts["contracts"]["fp32_online"]["magic_accumulator"] = "fast"
        with self.assertRaisesRegex(resolver.ContractError, "(?s)HARD CONTRACT FAULT.*magic_accumulator"):
            resolver.validate_contract_registry(contracts)

    def test_unknown_kernel_capability_field_is_a_hard_fault(self) -> None:
        kernels = copy.deepcopy(self.kernels)
        kernels["kernels"]["attention_forward_decode_head_major_gqa_flash_f16cache_contract"][
            "supported_reductions"
        ]["f16_online_fp32_merge"]["allow_fallback"] = True
        with self.assertRaisesRegex(resolver.ContractError, "(?s)HARD CONTRACT FAULT.*allow_fallback"):
            resolver.validate_kernel_overlay(kernels)

    def test_hard_fault_instructs_agents_not_to_bypass(self) -> None:
        circuit = copy.deepcopy(self.circuit)
        circuit["required_contracts"][QWEN3VL_FP16_ATTENTION]["phases"]["decode"]["requires"][
            "numerics.attention_reduction"
        ] = "fp32_online"
        kernels = copy.deepcopy(self.kernels)
        del kernels["kernels"]["attention_forward_decode_head_major_gqa_flash_f16cache"]
        with self.assertRaises(resolver.ContractError) as raised:
            resolver.resolve_contract(
                circuit,
                copy.deepcopy(self.contracts),
                kernels,
                operation=QWEN3VL_FP16_ATTENTION,
                phase="decode",
                mode="bringup",
            )
        self.assertIn("Do not add a fallback", str(raised.exception))

    def test_supported_v8_circuits_resolve_without_legacy_attention(self) -> None:
        cases = (
            ("laguna", "decoder.attention", "prefill", "attention_forward_causal_head_major_gqa_flash_strided"),
            ("laguna", "decoder.attention", "decode", "attention_forward_decode_head_major_gqa_regular"),
            ("gemma3", "decoder.sliding_attention", "prefill", "attention_forward_causal_head_major_gqa_llama_regular_strided_sliding"),
            ("gemma3", "decoder.sliding_attention", "decode", "attention_forward_decode_head_major_gqa_llama_regular_sliding"),
            ("gemma4", "decoder.attention.gemma4_full", "prefill", "attention_forward_causal_head_major_gqa_prefill_append_f16cache_gemma4"),
            ("gemma4", "decoder.attention.gemma4_full", "decode", "attention_forward_decode_head_major_gqa_f16cache_gemma4_contract"),
            ("gemma4", "decoder.attention.gemma4_sliding", "prefill", "attention_forward_causal_head_major_gqa_prefill_append_f16cache_sliding_gemma4"),
            ("gemma4", "decoder.attention.gemma4_sliding", "decode", "attention_forward_decode_head_major_gqa_f16cache_sliding_gemma4_contract"),
            ("qwen2", "decoder.attention", "prefill", "attention_forward_causal_head_major_gqa_flash_strided"),
            ("qwen2", "decoder.attention", "decode", "attention_forward_decode_head_major_gqa_flash"),
            ("qwen3", "decoder.attention", "prefill", "attention_forward_causal_head_major_gqa_flash_strided"),
            ("qwen3", "decoder.attention", "decode", "attention_forward_decode_head_major_gqa_flash"),
            ("qwen35", "decoder.attention", "prefill", "attention_forward_causal_head_major_gqa_prefill_append_f16cache_flash_auto_qtile64"),
            ("qwen35", "decoder.attention", "decode", "attention_forward_decode_head_major_gqa_flash_f16cache_contract"),
            ("qwen35", "decoder.attention_bf16_pytorch", "prefill", "attention_forward_causal_head_major_gqa_prefill_full_bf16cache_pytorch_contract"),
            ("qwen35", "decoder.attention_bf16_pytorch", "decode", "attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract"),
            ("qwen4_exp", "decoder.attention", "prefill", "attention_forward_causal_head_major_gqa_prefill_append_f16cache_flash_auto_qtile64"),
            ("qwen4_exp", "decoder.attention", "decode", "attention_forward_decode_head_major_gqa_flash_f16cache_contract"),
            ("glm4", "decoder.attention", "prefill", "attention_forward_causal_head_major_gqa_prefill_append_f16cache_single_range"),
            ("glm4", "decoder.attention", "decode", "attention_forward_decode_head_major_gqa_flash_f16cache_contract"),
            ("nemotron_h", "decoder.attention", "prefill", "attention_forward_causal_head_major_gqa_flash_strided"),
            ("nemotron_h", "decoder.attention", "decode", "attention_forward_decode_head_major_gqa_flash"),
            ("llama", "decoder.attention", "prefill", "attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32"),
            ("phi3", "decoder.attention", "prefill", "attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_prescale"),
            ("llama", "decoder.attention", "decode", "attention_forward_decode_head_major_gqa_flash_f16kv_fp32"),
            ("phi3", "decoder.attention", "decode", "attention_forward_decode_head_major_gqa_flash_f16kv_fp32_prescale"),
            ("qwen3vl", QWEN3VL_FP16_ATTENTION, "prefill", "attention_forward_causal_head_major_gqa_prefill_append_f16cache_flash_auto_qtile64"),
            ("qwen3vl", QWEN3VL_FP16_ATTENTION, "decode", "attention_forward_decode_head_major_gqa_flash_f16cache_contract"),
            ("qwen3vl", "decoder.attention.bf16_pytorch", "prefill", "attention_forward_causal_head_major_gqa_prefill_full_bf16cache_pytorch_contract"),
            ("qwen3vl", "decoder.attention.bf16_pytorch", "decode", "attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract"),
            ("qwen3_vl_vision", "vision_encoder.attention", "prefill", "attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided"),
        )
        for circuit_name, operation, phase, expected in cases:
            with self.subTest(circuit=circuit_name, phase=phase):
                path = V8_ROOT / "circuits" / f"{circuit_name}.json"
                result = resolver.resolve_contract(
                    resolver.load_json(path),
                    copy.deepcopy(self.contracts),
                    copy.deepcopy(self.kernels),
                    operation=operation,
                    phase=phase,
                    mode="bringup",
                    source_circuit_path=path,
                )
                self.assertEqual(result["kernel"]["id"], expected)
                threading = result["implementation"]["threading"]
                if expected == "attention_forward_decode_head_major_gqa_regular":
                    self.assertEqual(threading["runtime"], "openmp")
                    self.assertEqual(threading["dispatch"], ["openmp_parallel_for"])
                    self.assertEqual(threading["work_partition"], ["independent_heads"])
                else:
                    self.assertIn(threading["runtime"], {"serial", "ck_threadpool", "external_blas"})
                self.assertTrue(result["implementation"]["threading"]["work_partition"])

    def test_gemma4_prefill_tiled_reduction_is_circuit_and_call_owned(self) -> None:
        circuit = resolver.load_json(V8_ROOT / "circuits" / "gemma4.json")
        for name in ("decoder.attention.gemma4_full", "decoder.attention.gemma4_sliding"):
            with self.subTest(name=name):
                phases = circuit["required_contracts"][name]["phases"]
                self.assertEqual(
                    phases["prefill"]["requires"]["numerics.attention_reduction"],
                    "f16_flash_auto_qtile64_regular_tail_noscale",
                )
                self.assertEqual(
                    phases["decode"]["requires"]["numerics.attention_reduction"],
                    "f16_regular_fp32_noscale",
                )
                result = resolver.resolve_contract(
                    circuit, copy.deepcopy(self.contracts), copy.deepcopy(self.kernels),
                    operation=name, phase="prefill", mode="bringup",
                    source_circuit_path=V8_ROOT / "circuits" / "gemma4.json",
                )
                kernel_map = resolver.load_json(
                    V8_ROOT / "kernel_maps" / f"{result['kernel']['id']}.json"
                )
                self.assertEqual(
                    next(arg["source"] for arg in kernel_map["call_abi"]["params"]
                         if arg["name"] == "reduction"),
                    "const:CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_REGULAR_TAIL_NOSCALE",
                )
                decode = resolver.resolve_contract(
                    circuit, copy.deepcopy(self.contracts), copy.deepcopy(self.kernels),
                    operation=name, phase="decode", mode="bringup",
                    source_circuit_path=V8_ROOT / "circuits" / "gemma4.json",
                )
                decode_map = resolver.load_json(
                    V8_ROOT / "kernel_maps" / f"{decode['kernel']['id']}.json"
                )
                self.assertEqual(
                    next(arg["source"] for arg in decode_map["call_abi"]["params"]
                         if arg["name"] == "reduction"),
                    "const:CK_ATTN_REDUCTION_F16_REGULAR_NOSCALE",
                )

    def test_f16kv_prefill_provider_owns_head_parallel_selection(self) -> None:
        kernel = resolver.load_json(
            V8_ROOT
            / "kernel_maps"
            / "attention_forward_causal_head_major_gqa_flash_strided_f16kv.json"
        )
        self.assertEqual(kernel["operation_interface"],
                         "attention.causal_gqa.fp32_f16_rounding.v1")
        self.assertEqual(kernel["selection"]["status"], "production")
        self.assertEqual(kernel["selection"]["phases"], ["prefill"])
        self.assertEqual(kernel["implementation"]["threading"]["runtime"],
                         "ck_threadpool")
        self.assertEqual(
            kernel["implementation"]["threading"]["work_partition"],
            ["independent_heads"],
        )
        self.assertEqual(
            kernel["production"]["function"],
            "attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace",
        )
        self.assertEqual(
            kernel["reference"]["function"],
            "attention_forward_causal_head_major_gqa_flash_strided_f16kv_serial",
        )
        self.assertEqual(
            [port["name"] for port in kernel["inputs"]],
            ["q", "k_cache", "v_cache"],
        )
        ports = {port["name"]: port for port in kernel["inputs"]}
        self.assertEqual(ports["k_cache"]["layout"], "head_major_contiguous")
        self.assertEqual(ports["v_cache"]["layout"], "head_major_contiguous")
        abi = {param["name"]: param for param in kernel["call_abi"]["params"]}
        self.assertEqual(abi["kv_stride_tokens"]["source"], "dim:seq_len")
        self.assertEqual(
            kernel["supported_reductions"]["f16_online_single_range"]["status"],
            "validated",
        )

    def test_gemma3_regular_prefill_declares_bounded_parallel_workspace(self) -> None:
        kernel = resolver.load_json(
            V8_ROOT
            / "kernel_maps"
            / "attention_forward_causal_head_major_gqa_llama_regular_strided_sliding.json"
        )
        threading = kernel["implementation"]["threading"]
        self.assertEqual(threading["runtime"], "ck_threadpool")
        self.assertEqual(
            threading["work_partition"],
            ["independent_heads", "independent_query_blocks"],
        )
        self.assertEqual(threading["dispatch"], ["ck_threadpool_dispatch_n"])
        self.assertEqual(threading["reduction_order_effect"], "none")
        self.assertEqual(
            {item["name"]: item["shape"] for item in kernel["scratch"]},
            {
                "scores": [16, "S"],
                "value_columns": ["KV", "D", "S"],
                "scaled_scores": [16, "S"],
            },
        )

    def test_qwen35_attention_storage_selectors_use_kv_contract_metadata(self) -> None:
        circuit = resolver.load_json(V8_ROOT / "circuits" / "qwen35.json")
        contracts = circuit["required_contracts"]
        self.assertEqual(
            contracts["decoder.attention"]["selector"],
            {"config_not_equals": {"decode_kv_cache_dtype": "bf16"}},
        )
        self.assertEqual(
            contracts["decoder.attention_bf16_pytorch"]["selector"],
            {"config_equals": {"decode_kv_cache_dtype": "bf16"}},
        )

    def test_execution_schema_is_operator_generic(self) -> None:
        resolver.validate_schema(
            {
                "id": "gemm_nt_q4_k_q8_k",
                "op": "gemm",
                "contract_schema_version": 1,
                "implementation": {
                    "isa_dispatch": "runtime",
                    "threading": {
                        "runtime": "ck_threadpool",
                        "work_partition": ["output_tiles"],
                        "dispatch": ["ck_threadpool_dispatch_n"],
                        "reduction_order_effect": "none",
                    },
                },
            },
            resolver.KERNEL_EXECUTION_SCHEMA,
            "synthetic GEMM execution capability",
        )

    def test_hot_quant_gemm_and_gemv_maps_declare_threading(self) -> None:
        capabilities = resolver.load_kernel_execution_capabilities()["kernels"]
        for kernel_id in (
            "gemm_nt_q4_k_q8_k",
            "gemm_nt_q6_k_q8_k",
            "gemv_q4_k_q8_k",
            "gemv_q6_k_q8_k",
        ):
            with self.subTest(kernel=kernel_id):
                threading = capabilities[kernel_id]["implementation"]["threading"]
                self.assertEqual(threading["runtime"], "ck_threadpool")
                self.assertIn("ck_threadpool_dispatch_n", threading["dispatch"])
                self.assertEqual(threading["reduction_order_effect"], "none")
                self.assertIn(capabilities[kernel_id]["numerical_contract"], self.linear_contracts["contracts"])
                reference = capabilities[kernel_id]["reference"]
                if reference["kind"] == "scalar_contract_oracle":
                    self.assertTrue(reference["function"].endswith("_ref"))
                else:
                    self.assertEqual(reference["kind"], "llama_repacked_graph_oracle")
                    self.assertEqual(
                        capabilities[kernel_id]["production"]["reference_comparison"]["requirement"],
                        "bit_exact",
                    )
                    self.assertTrue(any(
                        item["backend"] == "llama.cpp_ggml_cpu_graph"
                        and item["status"] == "validated"
                        for item in reference["validation"]["external_oracles"]
                    ))
                self.assertTrue(capabilities[kernel_id]["production"]["threaded_function"].endswith("_parallel_dispatch"))

    def test_quantized_linear_registry_defines_complete_semantics(self) -> None:
        resolver.validate_quantized_linear_contract_registry(copy.deepcopy(self.linear_contracts))

    def test_quantized_linear_production_function_drift_is_a_hard_fault(self) -> None:
        kernel = resolver.load_json(V8_ROOT / "kernel_maps" / "gemm_nt_q4_k_q8_k.json")
        kernel["production"]["function"] = "wrong_function"
        with self.assertRaisesRegex(resolver.ContractError, "production function drifts"):
            resolver.validate_quantized_linear_kernel_capability(kernel, self.linear_contracts)

    def test_quantized_linear_missing_scalar_reference_is_a_hard_fault(self) -> None:
        kernel = resolver.load_json(V8_ROOT / "kernel_maps" / "gemv_q6_k_q8_k.json")
        del kernel["reference"]["function"]
        capability = {
            key: kernel[key]
            for key in (
                "id", "op", "contract_schema_version", "numerical_contract",
                "reference", "production", "implementation", "impl",
            )
        }
        with self.assertRaisesRegex(resolver.ContractError, "(?s)HARD CONTRACT FAULT.*At reference.*function"):
            resolver.validate_schema(
                capability,
                resolver.LINEAR_KERNEL_CAPABILITY_SCHEMA,
                "mutated Q6 GEMV capability",
            )

    def test_quantized_linear_threading_must_match_reduction_contract(self) -> None:
        kernel = resolver.load_json(V8_ROOT / "kernel_maps" / "gemv_q4_k_q8_k.json")
        kernel["implementation"]["threading"]["reduction_order_effect"] = "contract_defined"
        with self.assertRaisesRegex(resolver.ContractError, "threading contradicts"):
            resolver.validate_quantized_linear_kernel_capability(kernel, self.linear_contracts)

    def test_q6_prefill_declares_map_owned_work_partition_routes(self) -> None:
        kernel = resolver.load_json(V8_ROOT / "kernel_maps" / "gemm_nt_q6_k_q8_k.json")
        routing = kernel["implementation"]["work_partition_routing"]
        self.assertEqual(routing["selection"], "generated_runtime_dispatch")
        self.assertEqual(routing["numerical_effect"], "none")
        self.assertEqual(
            routing["dispatch_function"],
            kernel["production"]["threaded_function"],
        )
        self.assertEqual(routing["policy"], "prefill_schedule")
        resolver.validate_quantized_linear_kernel_capability(kernel, self.linear_contracts)

    def test_q6_prefill_runtime_implements_map_owned_shape_route(self) -> None:
        generated = (V8_ROOT / "src" / "ck_kernel_dispatch_policy_v8.inc").read_text(encoding="utf-8")
        source = (V8_ROOT / "src" / "ck_parallel_prefill_v8.c").read_text(encoding="utf-8")
        self.assertIn("{4, 63, 10240, 10240, 5120, 5120, 16, 64", generated)
        self.assertIn("ck_policy_gemm_nt_q6_k_q8_k_prefill_schedule", source)
        self.assertNotIn("qwen36_recurrent_qkv", source)
        self.assertNotIn("CK_ENABLE_Q6K_Q8K_2D_PREFILL", source)

    def test_q6_short_wide_prefill_uses_measured_m4_provider(self) -> None:
        generated = (V8_ROOT / "src" / "ck_kernel_dispatch_policy_v8.inc").read_text(encoding="utf-8")
        source = (V8_ROOT / "src" / "ck_parallel_prefill_v8.c").read_text(encoding="utf-8")
        self.assertIn("CK_GEMM_ROUTE_OUTPUT_TILES | CK_GEMM_ROUTE_COMPACT_M4", generated)
        self.assertIn("route->flags & CK_GEMM_ROUTE_COMPACT_M4", source)
        self.assertIn("schedule->tile_m", source)
        self.assertIn("schedule->tile_n", source)
        self.assertIn("gemm_nt_q6_k_q8_k_m4_tile", source)

    def test_q6_long_prefill_uses_measured_m4_provider(self) -> None:
        kernel = resolver.load_json(V8_ROOT / "kernel_maps" / "gemm_nt_q6_k_q8_k.json")
        routes = kernel["implementation"]["runtime_dispatch"]["policies"]["prefill_schedule"]["routes"]
        long_route = next(route for route in routes if route.get("min_m") == 64)
        self.assertEqual(long_route["min_n"], 1024)
        self.assertEqual(long_route["min_k"], 5120)
        self.assertIn("compact_m4", long_route["flags"])

        generated = (V8_ROOT / "src" / "ck_kernel_dispatch_policy_v8.inc").read_text(encoding="utf-8")
        self.assertIn(
            "{64, 2147483647, 1024, 2147483647, 5120, 2147483647, 16, 256, 0, "
            "CK_GEMM_ROUTE_OUTPUT_TILES | CK_GEMM_ROUTE_COMPACT_M4}",
            generated,
        )

    def test_q6_benchmark_defaults_to_gcc_provenance(self) -> None:
        bench_path = REPO_ROOT / "benchmarks" / "bench_q6k_prefill_tile.py"
        spec = importlib.util.spec_from_file_location("bench_q6k_prefill_tile", bench_path)
        assert spec is not None and spec.loader is not None
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        with mock.patch.dict("os.environ", {}, clear=True), mock.patch.object(
            bench.shutil, "which", return_value="/usr/bin/gcc"
        ):
            self.assertEqual(bench._compiler(), "/usr/bin/gcc")

    def test_q6_prefill_missing_fallback_is_a_hard_fault(self) -> None:
        kernel = resolver.load_json(V8_ROOT / "kernel_maps" / "gemm_nt_q6_k_q8_k.json")
        kernel["implementation"]["runtime_dispatch"]["policies"]["prefill_schedule"]["routes"].pop()
        with self.assertRaisesRegex(resolver.ContractError, "no final fallback"):
            resolver.validate_quantized_linear_kernel_capability(kernel, self.linear_contracts)

    def test_q6_prefill_mixed_exact_and_range_bounds_are_a_hard_fault(self) -> None:
        kernel = resolver.load_json(V8_ROOT / "kernel_maps" / "gemm_nt_q6_k_q8_k.json")
        route = kernel["implementation"]["runtime_dispatch"]["policies"]["prefill_schedule"]["routes"][0]
        route["min_n"] = route["n"]
        with self.assertRaisesRegex(resolver.ContractError, "mixes exact and ranged N bounds"):
            resolver.validate_quantized_linear_kernel_capability(kernel, self.linear_contracts)


if __name__ == "__main__":
    unittest.main(verbosity=2)
