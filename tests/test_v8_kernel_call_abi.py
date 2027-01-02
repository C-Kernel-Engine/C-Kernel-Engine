from __future__ import annotations

from collections import Counter
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
MAPS = ROOT / "version" / "v8" / "kernel_maps"
SCHEMA = ROOT / "version" / "v8" / "schemas" / "kernel_call_abi.schema.json"
REGISTRY = MAPS / "KERNEL_REGISTRY.json"
EXCLUDED = {"KERNEL_REGISTRY.json", "KERNEL_SOURCES.json", "kernel_bindings.json", "kernel_bindings.overlay.json"}
BUILD_IR = ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"
GLM4_PARITY_PROVIDERS = {
    "rope_forward_qk_pairwise_llama_cpu",
    "rope_precompute_cache_llama_cpu",
}
QWEN3VL_PARITY_PROVIDERS = {
    "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_flash_auto_qtile64",
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_single_range",
    "attention_forward_causal_head_major_gqa_prefill_full_bf16cache_pytorch_contract",
    "attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract",
    "mrope_qk_text_imrope_positions_bf16_pytorch_storage",
    "patch_projection_image_bf16_pytorch_onednn_conv3d_storage",
    "qk_norm_forward_fp64_sum",
    "rmsnorm_forward_fp64_sum",
    "recurrent_silu_forward_ggml",
    "swiglu_forward_ggml",
}


if str(BUILD_IR.parent) not in sys.path:
    sys.path.insert(0, str(BUILD_IR.parent))
SPEC = importlib.util.spec_from_file_location("build_ir_v8_call_abi_tests", BUILD_IR)
assert SPEC is not None and SPEC.loader is not None
build_ir_v8 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_ir_v8
SPEC.loader.exec_module(build_ir_v8)
from version.v8.dsl_compiler import configuration


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: Path) -> dict:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
    )


class V8KernelCallABITests(unittest.TestCase):
    def test_in_place_fp16_prior_cache_requires_exact_state_binding(self) -> None:
        kernel_id = "attention_forward_causal_head_major_gqa_prefill_append_f16cache_flash_auto_qtile64"
        provider = load_json(MAPS / f"{kernel_id}.json")
        registry = build_ir_v8.load_kernel_registry()
        self.assertEqual(provider["prefill_append_min_prefix"], 64)
        self.assertEqual(provider["prefill_append_alignment"], 64)
        self.assertEqual(provider["prefill_resident_alignment"], 1)
        self.assertEqual(build_ir_v8.load_kernel_call_abis()[kernel_id]
                         ["prefill_resident_alignment"], 1)
        self.assertEqual(build_ir_v8.load_kernel_call_abis()[kernel_id]
                         ["prefill_append_min_prefix"], 64)
        self.assertEqual(build_ir_v8.load_kernel_call_abis()[kernel_id]
                         ["prefill_append_alignment"], 64)
        for semantic in ("k", "v"):
            self.assertEqual(build_ir_v8._attention_input_port_name(
                registry, kernel_id, semantic), f"{semantic}_cache")
            broken = json.loads(json.dumps(provider))
            next(param for param in broken["call_abi"]["params"]
                 if param["name"] == f"{semantic}_cache")["source"] = (
                     f"runtime:kv_cache_{semantic}_layer")
            original_lookup = configuration._kernel_map_by_id
            try:
                configuration._kernel_map_by_id = lambda _registry, _id: broken
                with self.assertRaisesRegex(RuntimeError, "in-place FP16 cache binding"):
                    build_ir_v8._attention_input_port_name(
                        registry, kernel_id, semantic)
            finally:
                configuration._kernel_map_by_id = original_lookup
        broken = json.loads(json.dumps(provider))
        broken["prefill_append_min_prefix"] = "64"
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, f"{kernel_id}.json").write_text(json.dumps(broken))
            with self.assertRaisesRegex(RuntimeError, "prefill_append_min_prefix"):
                build_ir_v8.load_kernel_call_abis(Path(temp), legacy_bindings={})

    def test_decision_bf16_prior_cache_requires_bf16_store(self) -> None:
        kernel_id = "attention_forward_block_bidir_head_major_gqa_bf16cache"
        registry = build_ir_v8.load_kernel_registry()
        provider = load_json(MAPS / f"{kernel_id}.json")
        for semantic in ("k", "v"):
            self.assertEqual(build_ir_v8._attention_input_port_name(
                registry, kernel_id, semantic), f"{semantic}_cache")
        provider["prior_cache_binding"]["store_kernel"] = "kv_cache_store_batch_f16"
        with patch.object(configuration, "_kernel_map_by_id", return_value=provider):
            with self.assertRaisesRegex(RuntimeError, "in-place BF16 cache binding"):
                build_ir_v8._attention_input_port_name(registry, kernel_id, "k")

    def test_muse_prior_cache_ports_and_call_order(self) -> None:
        registry = build_ir_v8.load_kernel_registry()
        names = (
            "attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_append",
            "attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_sliding_append",
        )
        expected = [
            "q", "k_new", "v_new", "k_cache", "v_cache", "output",
            "num_heads", "num_kv_heads", "query_tokens", "past_tokens",
            "cache_capacity", "head_dim", "aligned_head_dim", "sliding_window",
            "scores", "scores_bytes", "key_rows", "key_rows_bytes",
            "value_columns", "value_columns_bytes", "gemm_rows", "gemm_rows_bytes",
            "gemm_scores", "gemm_scores_bytes",
        ]
        header = (ROOT / "include" / "ckernel_engine.h").read_text(encoding="utf-8")
        signature = re.search(
            r"void attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_append\((.*?)\);",
            header, re.S,
        )
        self.assertIsNotNone(signature)
        declared = [part.strip().split()[-1].lstrip("*") for part in signature.group(1).split(",")]
        self.assertEqual(declared, expected)
        for name in names:
            with self.subTest(name=name):
                provider = load_json(MAPS / f"{name}.json")
                self.assertEqual(provider["prefill_history_scope"], "prior_cache")
                self.assertEqual([entry["name"] for entry in provider["call_abi"]["params"]], expected)
                self.assertEqual(build_ir_v8._attention_input_port_name(registry, name, "k"), "k")
                self.assertEqual(build_ir_v8._attention_input_port_name(registry, name, "v"), "v")
                broken = dict(provider)
                broken["inputs"] = [dict(port) for port in provider["inputs"]]
                next(port for port in broken["inputs"] if port["name"] == "k_cache")["access"] = "write"
                original_lookup = configuration._kernel_map_by_id
                try:
                    configuration._kernel_map_by_id = lambda _registry, _id: broken
                    with self.assertRaisesRegex(RuntimeError, "read-only state"):
                        build_ir_v8._attention_input_port_name(registry, name, "k")
                finally:
                    configuration._kernel_map_by_id = original_lookup
                broken = dict(provider)
                broken["call_abi"] = dict(provider["call_abi"])
                broken["call_abi"]["params"] = [dict(param) for param in provider["call_abi"]["params"]]
                next(param for param in broken["call_abi"]["params"]
                     if param["name"] == "k_cache")["source"] = "scratch:k_scratch"
                try:
                    configuration._kernel_map_by_id = lambda _registry, _id: broken
                    with self.assertRaisesRegex(RuntimeError, "runtime:kv_cache_k_layer"):
                        build_ir_v8._attention_input_port_name(registry, name, "k")
                finally:
                    configuration._kernel_map_by_id = original_lookup

    def test_rwkv7_projection_metadata_matches_each_explicit_layer_graph(self) -> None:
        circuit = load_json(ROOT / "version/v8/circuits/rwkv7.json")
        kinds = circuit["block_types"]["decoder"]["body"]["ops_by_kind"]
        self.assertEqual(set(kinds), {"layer_0", "layer_gt0"})
        for kind, ops in kinds.items():
            for op, inputs in circuit["projection_inputs"].items():
                nodes = [node for node in ops if node["op"] == op]
                self.assertEqual(len(nodes), 1, (kind, op))
                for port, slot in inputs.items():
                    self.assertEqual(nodes[0]["graph_slots"]["inputs"][port], slot,
                                     (kind, op, port))
        for op in ("rwkv7_r_proj", "rwkv7_k_proj", "rwkv7_v_proj", "rwkv7_out_proj"):
            self.assertEqual(build_ir_v8.OP_DATAFLOW[op]["inputs"],
                             circuit["projection_inputs"][op])
            self.assertEqual(set(build_ir_v8.OP_DATAFLOW[op]["outputs"]), {"C"})
        self.assertEqual(circuit["projection_inputs"]["rwkv7_r_proj"]["A"], "xr_lane")
        self.assertEqual(circuit["projection_inputs"]["rwkv7_k_proj"]["A"], "xk_lane")
        self.assertEqual(circuit["projection_inputs"]["rwkv7_v_proj"]["A"], "xv_lane")

    def test_rwkv_world_trie_tokenizer_emits_native_longest_match_backend(self) -> None:
        generated = build_ir_v8._generate_tokenizer_c_code(
            "rwkv_world_trie",
            65536,
            0,
            special_tokens={
                "eos_token_id": 0,
                "unk_token_id": 0,
                "pad_token_id": 0,
            },
        )
        self.assertIsNotNone(generated)
        self.assertEqual(generated["type"], "rwkv_world_trie")
        self.assertEqual(
            generated["struct_field"], "CKTokenizer *tokenizer;    /* RWKV World trie tokenizer */"
        )
        init = str(generated["init"])
        self.assertIn("CK_TOKENIZER_RWKV_WORLD_TRIE", init)
        self.assertIn("ck_tokenizer_set_use_trie(g_model->tokenizer, true)", init)
        self.assertIn("ck_tokenizer_set_add_bos_eos(g_model->tokenizer, false, false)", init)
        self.assertIn("ck_tokenizer_load_binary(", init)
        self.assertIn("W_VOCAB_OFFSETS", init)
        self.assertIn("W_VOCAB_STRINGS", init)
        self.assertIn("ck_tokenizer_set_special_ids(", init)
        api = str(generated["api_functions"])
        self.assertIn("ck_tokenizer_encode(", api)
        self.assertIn("ck_tokenizer_decode(", api)
        self.assertIn("ck_model_encode_text", api)

    def test_lowered_scalar_booleans_are_valid_c_expressions(self) -> None:
        self.assertEqual(build_ir_v8._c_scalar_expr(True), "1")
        self.assertEqual(build_ir_v8._c_scalar_expr(False), "0")
        self.assertEqual(build_ir_v8._c_scalar_expr(8), "8")

    def test_kernel_maps_reject_duplicate_json_keys(self) -> None:
        for path in sorted(MAPS.glob("*.json")):
            if path.name in EXCLUDED:
                continue
            with self.subTest(path=path.name):
                load_json(path)

    def test_scalar_results_require_matching_diagnostic_output(self):
        doc = load_json(MAPS / "sigmoid_scalar.json")
        validator = Draft202012Validator(load_json(SCHEMA))
        self.assertTrue(validator.is_valid(doc["call_abi"]))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sigmoid_scalar.json"
            for invalid in (
                dict(doc, outputs=[]),
                dict(doc, selection={"status": "production"}),
                dict(doc, call_abi=dict(doc["call_abi"], scalar_result="int")),
                dict(doc, call_abi=dict(doc["call_abi"], scalar_result="void")),
            ):
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(RuntimeError, "invalid scalar result"):
                    build_ir_v8.load_kernel_call_abis(Path(temp), legacy_bindings={})

    def test_all_contract_governed_maps_own_valid_call_abi(self) -> None:
        validator = Draft202012Validator(load_json(SCHEMA))
        for path in sorted(MAPS.glob("*.json")):
            if path.name in EXCLUDED:
                continue
            doc = load_json(path)
            with self.subTest(kernel=doc.get("id")):
                errors = sorted(
                    validator.iter_errors(doc.get("call_abi")),
                    key=lambda error: tuple(str(part) for part in error.absolute_path),
                )
                self.assertEqual(errors, [])

    def test_map_owned_abis_do_not_exist_in_legacy_registries(self) -> None:
        call_abis = build_ir_v8.load_kernel_call_abis()
        legacy = build_ir_v8.load_kernel_bindings()
        self.assertIn("l2_normalize_rows_f32", call_abis)
        self.assertIn("prefix_mask_ranges_i32", call_abis)
        self.assertIn("clamped_swiglu_rows_checked_f32", call_abis)
        for op in ("block_e4m3_matvec", "channel_delta_step", "conv4_silu_step",
                   "mla_interleaved_step", "rms_prefix_f32", "weighted_residual"):
            self.assertIn(f"{op}_checked", call_abis)
        for stage in ("coefficients", "pre", "post"):
            self.assertIn(f"manifold_{stage}4_checked_f32", call_abis)
        self.assertIn("sqrtsoftplus_topk_router_checked_f32", call_abis)
        self.assertIn("sqrtsoftplus_table_router_checked_f32", call_abis)
        for dtype in ("iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "q2_k", "iq3_xxs", "iq3_s", "iq4_xs"):
            self.assertIn(f"linear_rows_{dtype}_checked_f32", call_abis)
        for op in ("axis", "binary", "constant", "conv", "expand", "join",
                   "mm", "pick", "pool", "select", "unary"):
            self.assertIn(f"tensor_{op}_f32_checked", call_abis)
        for provider in (
            "attention_ranges_checked_bf16_tree64",
            "full_softmax_topk_unrenormalized_lanes8_f32_checked",
            "linear_rows_checked_no_bias_lanes8_f32",
            "routed_swiglu_tree64_fp32_route_sum_bf16_checked",
        ):
            self.assertIn(provider, call_abis)
        self.assertIn("grouped_sigmoid_router_checked_f32", call_abis)
        self.assertIn("calibrated_prefix_softmax_rows_checked_f32", call_abis)
        self.assertIn("rope_split_yarn_position_f32_checked", call_abis)
        self.assertIn("diffusion_unit_guidance_checked", call_abis)
        self.assertIn("linear_rows_iq2_xs_q8_k_checked_f32", call_abis)
        self.assertIn("linear_rows_nvfp4_q8_0_checked_f32", call_abis)
        self.assertIn("embedding_lookup_q5_k_checked_f32", call_abis)
        self.assertIn("linear_rows_q5_k_q8_k_checked_f32", call_abis)
        self.assertIn("linear_rows_bf16_rne_checked_f32", call_abis)
        self.assertIn("moe_swiglu_shared_forward_q4k_q6k_gated", call_abis)
        self.assertIn("moe_swiglu_shared_forward_q4k_q4k_gated", call_abis)
        self.assertIn("routed_softcapped_experts_checked_iq2_xs_nvfp4_scaled", call_abis)
        self.assertIn("routed_softcapped_experts_checked_iq2_s_nvfp4_scaled", call_abis)
        self.assertIn("routed_softcapped_experts_checked_iq3_xxs_nvfp4_scaled", call_abis)
        self.assertIn("routed_softcapped_experts_checked_nvfp4_nvfp4_scaled", call_abis)
        self.assertIn("routed_softcapped_experts_checked_q3_k_nvfp4_scaled", call_abis)
        self.assertIn("routed_softcapped_experts_checked_iq3_s_iq4_nl", call_abis)
        self.assertIn("routed_softcapped_experts_checked_iq3_xxs_iq4_nl", call_abis)
        self.assertIn("routed_swiglu_experts_checked_q4_k_q5_0", call_abis)
        self.assertIn("routed_swiglu_experts_checked_q4_k_q8_0", call_abis)
        self.assertIn("routed_swiglu_experts_checked_q4_k_q8_0_q8_activation", call_abis)
        self.assertIn("routed_relu2_experts_checked_iq4_nl", call_abis)
        self.assertIn("linear_rows_bf16_lanes_checked_f32", call_abis)
        self.assertIn("attention_decode_append_pair_checked_f32", call_abis)
        self.assertIn("mamba2_step_checked_f32", call_abis)
        self.assertIn("routed_relu2_experts_checked_bf16", call_abis)
        self.assertIn("attention_full_token_major_online_bf16_exp_checked", call_abis)
        self.assertIn("relu2_bf16_checked", call_abis)
        self.assertIn("relu2_rows_checked_f32", call_abis)
        self.assertIn("image_nearest2x_chw_f32", call_abis)
        self.assertIn("image_sigmoid_f32", call_abis)
        self.assertIn("image_concat_hwc_f32", call_abis)
        self.assertIn("image_conv_hwc_f32", call_abis)
        self.assertIn("image_nearest2x_hwc_f32", call_abis)
        self.assertIn("affine_add_u8", call_abis)
        self.assertIn("affine_dequantize_pc_u8_f32", call_abis)
        self.assertIn("affine_pointwise_u8_i8_u8", call_abis)
        self.assertIn("affine_quantize_f32_u8", call_abis)
        self.assertIn("affine_spatial_u8_i8_u8", call_abis)
        self.assertIn("affine_pointwise_u8_i8_f32", call_abis)
        self.assertIn("ctc_top1_confidence_f32", call_abis)
        self.assertIn("affine_qdq_u8_f32", call_abis)
        self.assertIn("diffusion_vp_ddim_step_schedule_f64", call_abis)
        self.assertIn("geglu_forward_quick", call_abis)
        self.assertIn("geglu_forward_quick_fp16_table", call_abis)
        self.assertIn("audio_hann_window_f32", call_abis)
        self.assertIn("audio_fastconformer_subsampling_f32", call_abis)
        self.assertIn("audio_stft_power_centered_model_window_f32", call_abis)
        self.assertIn("audio_log_mel_time_major_model_filter_f32", call_abis)
        self.assertIn("audio_raw_log_mel_left_checked_f32", call_abis)
        self.assertIn("audio_kaldi_fbank_16k_f32_checked", call_abis)
        self.assertIn("tensor_biasnorm_poly_f32_checked", call_abis)
        self.assertIn("tensor_pool_logits_poly_f32_checked", call_abis)
        self.assertIn("tensor_q4_a8_f32_checked", call_abis)
        self.assertIn("tensor_q8_a8_f32_checked", call_abis)
        self.assertIn("tensor_split_gate_poly_f32_checked", call_abis)
        self.assertIn("tensor_swoosh_poly_f32_checked", call_abis)
        self.assertIn("tensor_tanh_poly_f32_checked", call_abis)
        self.assertIn("tensor_window_probs_f32_checked", call_abis)
        self.assertIn("tensor_window_probs_poly_f32_checked", call_abis)
        self.assertIn("audio_duration_expand_token_major_f32", call_abis)
        self.assertIn("runtime_extent_affine_i32", call_abis)
        self.assertIn("audio_scaled_residual_add_runtime_f32", call_abis)
        self.assertIn("audio_reflect_pad1d_left_channel_major_f32_checked", call_abis)
        self.assertIn("audio_zero_pad1d_left_channel_major_f32_checked", call_abis)
        self.assertIn("clip_strided_f32_checked", call_abis)
        self.assertIn("indexed_sum_rows_checked_f32", call_abis)
        self.assertIn("audio_text_embedding_channel_major_f32", call_abis)
        self.assertIn("im2patch_fp16_round_f32", call_abis)
        for provider in (
            "silu_strided_f32_checked",
            "linear_rows_checked_no_bias_f32",
            "rmsnorm_rows_checked_f32",
            "layout_token_to_head_checked_f32",
            "layout_head_to_token_checked_f32",
            "add_rows_checked_f32",
            "silu_mul_rows_checked_f32",
            "rope_qk_split_bounded_f32",
            "attention_causal_head_major_bounded_f32",
        ):
            self.assertIn(provider, call_abis)
        self.assertIn("audio_conv1d_checked_channel_major_f32", call_abis)
        self.assertIn("audio_conv1d_checked_channel_major_f32_hwfma", call_abis)
        self.assertIn("audio_conv1d_dilated_checked_channel_major_f32_hwfma", call_abis)
        self.assertIn("audio_conv1d_checked_channel_major_f32_avx2_fma", call_abis)
        self.assertIn("audio_conv1d_dilated_checked_channel_major_f32_avx2_fma", call_abis)
        self.assertIn("audio_conv1d_checked_channel_major_f32_avx2_parallel", call_abis)
        self.assertIn("audio_conv1d_dilated_checked_channel_major_f32_avx2_parallel", call_abis)
        self.assertIn("transpose_strided_f32_checked", call_abis)
        self.assertIn("leaky_relu_strided_f32_checked", call_abis)
        self.assertIn("audio_scaled_sum_strided_f32_checked", call_abis)
        self.assertIn("audio_harmonic_source_weighted_fma_checked_f32", call_abis)
        self.assertIn("layernorm_rows_checked_param_epsilon_f32", call_abis)
        self.assertTrue(QWEN3VL_PARITY_PROVIDERS.issubset(call_abis))
        self.assertTrue(GLM4_PARITY_PROVIDERS.issubset(call_abis))
        for kernel_id, entry in call_abis.items():
            with self.subTest(kernel=kernel_id):
                self.assertNotIn(kernel_id, legacy)
                self.assertNotIn(entry["function"], legacy)

    def _check_inventory(self, maps, registry, abis):
        rows = registry["kernels"]
        owners = {doc["id"]: name for name, doc in maps.items()}
        self.assertTrue(owners, "no kernel maps found")
        self.assertEqual(len(owners), len(maps), "duplicate kernel map ID")
        self.assertCountEqual((row["id"] for row in rows), owners.keys())
        self.assertEqual(set(abis), set(owners))
        counts = registry["_meta"]["counts"]
        self.assertEqual(counts["total"], len(owners))
        self.assertEqual(counts["by_op"], dict(Counter(doc["op"] for doc in maps.values())))
        for row in rows:
            kernel_id = row["id"]
            source = owners[kernel_id]
            self.assertEqual(row["_source_file"], source, kernel_id)
            for key, value in maps[source].items():
                self.assertIn(key, row, source)
                self.assertEqual(row[key], value, f"{source}: stale {key}")
            self.assertEqual(row["call_abi"], abis[kernel_id]["call_abi"], kernel_id)

    def test_generated_registry_retains_exact_map_owned_abis(self) -> None:
        maps = {p.name: load_json(p) for p in MAPS.glob("*.json") if p.name not in EXCLUDED}
        self._check_inventory(maps, load_json(REGISTRY), build_ir_v8.load_kernel_call_abis())

    def test_inventory_rejects_drift_even_at_equal_counts(self) -> None:
        maps = {f"{k}.json": {"id": k, "op": "scale", "call_abi": {"version": 1}}
                for k in ("a", "b")}
        rows = [dict(doc, _source_file=name) for name, doc in maps.items()]
        counts = {"total": len(rows), "by_op": {"scale": len(rows)}}
        registry = {"kernels": rows, "_meta": {"counts": counts}}
        abis = {doc["id"]: doc for doc in maps.values()}
        self._check_inventory(maps, registry, abis)
        for bad in (dict(rows[1], id="a"), dict(rows[1], id="stale"),
                    dict(rows[1], _source_file="a.json"), dict(rows[1], call_abi={})):
            with self.subTest(row=bad), self.assertRaises(AssertionError):
                self._check_inventory(maps, dict(registry, kernels=[rows[0], bad]), abis)
        with self.assertRaises(AssertionError):
            self._check_inventory(maps, registry, {"a": abis["a"], "stale": abis["b"]})

    def test_kernel_sources_and_registered_implementations_match(self) -> None:
        # Inspect the actual checkout, including new files before a commit exists.
        from scripts.check_kernel_representation import SOURCE, compare, functions, implementation

        rows = load_json(REGISTRY)["kernels"]
        sources = {path for row in rows for path in implementation(row).get("sources", [])}
        sources.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "src/kernels").rglob("*")
                       if p.is_file() and p.suffix in SOURCE)
        public, private = set(), set()
        for path in sorted(sources):
            source = ROOT / path
            self.assertTrue(source.is_file() and not source.is_symlink(), path)
            for name, internal, _, _ in functions(source.read_text(encoding="utf-8")):
                (private if internal else public).add((path, name))
        gaps, total, covered, _ = compare(public, rows, sources, [], private - public)
        self.assertFalse(gaps, sorted(gaps))
        self.assertGreater(total, 0)
        self.assertEqual(covered, total)

    def test_mla_prefill_history_scope_is_map_owned_and_validated(self) -> None:
        kernel_id = "deepseek_mla_attention_f32"
        provider = load_json(MAPS / f"{kernel_id}.json")
        self.assertEqual(provider["prefill_history_scope"], "current_chunk")
        self.assertEqual(
            build_ir_v8.load_kernel_call_abis()[kernel_id]["prefill_history_scope"],
            "current_chunk",
        )
        provider["prefill_history_scope"] = "unverified_history"
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, f"{kernel_id}.json").write_text(json.dumps(provider))
            with self.assertRaisesRegex(RuntimeError, "unsupported prefill_history_scope"):
                build_ir_v8.load_kernel_call_abis(Path(temp), legacy_bindings={})

    def test_dense_prefill_attention_maps_declare_chunk_local_history(self) -> None:
        """These providers read only current-row K/V, so later chunks need KV replay."""
        call_abis = build_ir_v8.load_kernel_call_abis()
        for kernel_id in (
            "attention_forward_causal_head_major_gqa_flash_strided",
            "attention_forward_causal_head_major_gqa_llama_regular_strided_sliding",
        ):
            with self.subTest(kernel=kernel_id):
                provider = load_json(MAPS / f"{kernel_id}.json")
                self.assertEqual(provider["prefill_history_scope"], "current_chunk")
                self.assertEqual(call_abis[kernel_id]["prefill_history_scope"], "current_chunk")

    def test_quantized_prefill_weight_preparation_is_map_owned_and_registered(self) -> None:
        preparations = build_ir_v8.load_kernel_weight_preparations()
        self.assertEqual(
            set(preparations),
            {
                "gemm_nt_q4_k_q8_k",
                "gemm_nt_q5_0_q8_0",
                "gemm_nt_q5_k",
                "moe_swiglu_expert_forward_q4k_q5k_bucketed",
            },
        )
        preparation = preparations["gemm_nt_q5_0_q8_0"]
        self.assertEqual(preparation["function"], "ck_q5_0_prepare_q8_0_weight")
        self.assertEqual(preparation["arguments"], {"B": "B", "N": "N", "K": "K"})
        self.assertEqual(preparation["prepared_format"], "q8_0_exact")
        registry = {
            kernel["id"]: kernel
            for kernel in load_json(REGISTRY)["kernels"]
        }
        self.assertEqual(
            registry["gemm_nt_q5_0_q8_0"]["weight_preparation"],
            preparation,
        )
        q5_k = preparations["gemm_nt_q5_k"]
        self.assertEqual(q5_k["function"], "ck_q5_k_prepare_expanded_weight")
        self.assertEqual(q5_k["prepared_format"], "q5_k_expanded_integer_metadata_v1")
        self.assertEqual(q5_k["max_total_bytes"], 268435456)
        self.assertEqual(registry["gemm_nt_q5_k"]["weight_preparation"], q5_k)
        q5_variants = {
            variant["name"]: variant
            for variant in registry["gemm_nt_q5_k"]["impl"]["variants"]
        }
        nsplit = q5_variants["avx2_prepared_nsplit_m4"]
        self.assertEqual(nsplit["shape_constraints"]["M_min"], 64)
        self.assertEqual(nsplit["shape_constraints"]["M_max"], 256)
        self.assertEqual(nsplit["work_partition"], "independent_output_columns")
        self.assertEqual(nsplit["activation_preparation"], "q8_k_once_per_call")
        self.assertEqual(nsplit["tile_n"], 64)
        q4_k = preparations["gemm_nt_q4_k_q8_k"]
        self.assertEqual(q4_k["function"], "ck_q4k_prepare_vnni_x8_weight")
        self.assertEqual(q4_k["prepared_format"], "q4_k_packed_vnni_x8")
        self.assertEqual(q4_k["max_total_bytes"], 2147483648)
        self.assertEqual(registry["gemm_nt_q4_k_q8_k"]["weight_preparation"], q4_k)
        q6_k = registry["gemm_nt_q6_k_q8_k"]["weight_preparation"]
        self.assertEqual(q6_k["status"], "candidate")
        self.assertNotIn("gemm_nt_q6_k_q8_k", preparations)
        q6_variants = {
            variant["name"]: variant
            for variant in registry["gemm_nt_q6_k_q8_k"]["impl"]["variants"]
        }
        q6_avx512 = q6_variants["avx512_vnni_prepared_integer_metadata"]
        self.assertEqual(
            q6_avx512["function"],
            "gemm_nt_q6_k_q8_k_prepared_avx512_vnni",
        )
        self.assertEqual(q6_avx512["priority"], 300)
        self.assertEqual(
            q6_avx512["requires_prepared_format"],
            "q6_k_expanded_integer_metadata_v1",
        )
        self.assertEqual(
            q6_avx512["equivalence_group"],
            "q6_k_x_q8_k_fp32_block_order",
        )
        moe = preparations["moe_swiglu_expert_forward_q4k_q5k_bucketed"]
        self.assertEqual(
            moe["function"], "ck_moe_prepare_q4k_gate_up_vnni_x8"
        )
        self.assertEqual(moe["max_total_bytes"], 16 * 1024**3)
        self.assertEqual(
            registry["moe_swiglu_expert_forward_q4k_q5k_bucketed"][
                "weight_preparation"
            ],
            moe,
        )

    def test_q5_k_activation_scratch_is_planner_owned_and_exactly_sized(self) -> None:
        q5_map = load_json(MAPS / "gemm_nt_q5_k.json")
        self.assertEqual(q5_map["impl"]["function"], "gemm_nt_q5_k_parallel_dispatch_with_scratch")
        self.assertEqual(
            [param["source"] for param in q5_map["call_abi"]["params"][-2:]],
            ["scratch:activation_q8_k", "scratch_size:activation_q8_k"],
        )
        scratch = q5_map["scratch"][0]
        self.assertEqual(
            build_ir_v8._kernel_scratch_size_bytes(
                scratch,
                {"_m": 128, "_input_dim": 1024},
                {},
            ),
            128 * (1024 // 256) * 292,
        )

        source = (ROOT / "version" / "v8" / "src" / "ck_parallel_prefill_v8.c").read_text()
        body = source.split("static void gemm_nt_q5_k_parallel_dispatch_impl", 1)[1]
        body = body.split("void gemm_nt_q5_k_parallel_dispatch_with_scratch", 1)[0]
        self.assertNotIn("malloc(", body)
        self.assertNotIn("free(", body)

    def test_block_scratch_rejects_partial_storage_blocks(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "innermost extent must be divisible"):
            build_ir_v8._kernel_scratch_size_bytes(
                {
                    "dtype": "q8_k",
                    "shape": ["M", "K"],
                    "block_elements": 256,
                    "block_bytes": 292,
                },
                {"_m": 2, "_input_dim": 257},
                {},
            )

    def test_q5_k_call_ready_ir_passes_scratch_pointer_and_capacity(self) -> None:
        function = "gemm_nt_q5_k_parallel_dispatch_with_scratch"
        lowered = {
            "config": {},
            "operations": [{
                "idx": 0,
                "kernel": "gemm_nt_q5_k",
                "function": function,
                "op": "recurrent_qkv_proj",
                "layer": 0,
                "section": "body",
                "activations": {
                    "A": {"activation_offset": 64, "buffer": "layer_input"},
                },
                "outputs": {
                    "C": {"activation_offset": 4096, "buffer": "mlp_scratch"},
                },
                "weights": {
                    "recurrent_qkv_weight": {"bump_offset": 8192, "name": "recurrent_qkv_weight"},
                },
                "scratch": [{
                    "name": "activation_q8_k",
                    "scratch_offset": 16384,
                    "size": 128 * (1024 // 256) * 292,
                }],
                "params": {"_m": 128, "_output_dim": 1024, "_input_dim": 1024},
                "resolved_contract": {
                    "function": function,
                    "kernel_id": "gemm_nt_q5_k",
                    "operation": "decoder.recurrent_qkv_projection.q5_k.prefill",
                },
            }],
        }
        call = build_ir_v8.generate_ir_lower_3(lowered, "prefill")["operations"][0]
        self.assertEqual(call["errors"], [])
        args = {arg["name"]: arg["expr"] for arg in call["args"]}
        self.assertIn("16384", args["scratch"])
        self.assertEqual(args["scratch_bytes"], str(128 * (1024 // 256) * 292))

    def test_weight_preparation_rejects_unknown_size_symbols(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cke_weight_preparation_") as td:
            root = Path(td)
            (root / "synthetic.json").write_text(
                json.dumps({
                    "id": "synthetic",
                    "weight_preparation": {
                        "function": "prepare_synthetic",
                        "arguments": {"B": "B", "N": "N"},
                        "prepared_bytes": "N * UNKNOWN",
                        "max_total_bytes": 1024,
                    },
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "unknown symbols"):
                build_ir_v8.load_kernel_weight_preparations(root)

    def test_weight_preparation_rejects_invalid_memory_reserve(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cke_weight_preparation_") as td:
            root = Path(td)
            (root / "invalid.json").write_text(
                json.dumps(
                    {
                        "id": "invalid_prepare",
                        "weight_preparation": {
                            "function": "prepare_weight",
                            "arguments": {"B": "B", "N": "N", "K": "K"},
                            "prepared_bytes": "N * K",
                            "max_total_bytes": 1024,
                            "min_remaining_memory_bytes": -1,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "min_remaining_memory_bytes"):
                build_ir_v8.load_kernel_weight_preparations(root)

    def test_weight_preparation_rejects_unknown_promotion_status(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cke_weight_preparation_") as td:
            root = Path(td)
            (root / "invalid.json").write_text(
                json.dumps(
                    {
                        "id": "invalid_prepare",
                        "weight_preparation": {
                            "status": "automatic",
                            "function": "prepare_weight",
                            "arguments": {"B": "B", "N": "N", "K": "K"},
                            "prepared_bytes": "N * K",
                            "max_total_bytes": 1024,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "invalid status"):
                build_ir_v8.load_kernel_weight_preparations(root)

    def test_missing_map_abi_cannot_be_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "synthetic.json").write_text(json.dumps({"id": "synthetic"}))
            with self.assertRaisesRegex(ValueError, "missing map-owned call_abi"):
                build_ir_v8.load_kernel_call_abis(root, legacy_bindings={})

    def test_duplicate_map_and_legacy_ownership_is_a_hard_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cke_call_abi_duplicate_") as td:
            root = Path(td)
            (root / "synthetic.json").write_text(
                json.dumps({
                    "id": "synthetic",
                    "impl": {"function": "synthetic_fn"},
                    "call_abi": {"version": 1, "params": []},
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "legacy bindings still define"):
                build_ir_v8.load_kernel_call_abis(
                    root,
                    legacy_bindings={"synthetic_fn": {"params": []}},
                )

    def test_unknown_call_source_is_a_hard_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cke_call_abi_source_") as td:
            root = Path(td)
            (root / "synthetic.json").write_text(
                json.dumps({
                    "id": "synthetic",
                    "impl": {"function": "synthetic_fn"},
                    "call_abi": {
                        "version": 1,
                        "params": [{"name": "x", "source": "guessed:model_default"}],
                    },
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "unsupported source"):
                build_ir_v8.load_kernel_call_abis(root, legacy_bindings={})

    def test_rope_frequency_factors_allow_neutral_null_and_bound_weights(self) -> None:
        operation = {
            "idx": 0,
            "kernel": "rope_forward_q_gemma4",
            "function": json.loads(
                (MAPS / "rope_forward_q_gemma4.json").read_text()
            )["impl"]["function"],
            "op": "rope_q",
            "layer": 0,
            "section": "body",
            "activations": {},
            "outputs": {},
            "weights": {},
            "scratch": [{"name": "q_scratch", "scratch_offset": 0, "size": 4096}],
            "params": {
                "num_heads": 2,
                "seq_len": 1,
                "head_dim": 4,
                "rotary_dim": 4,
                "rope_freq_base": 1000000.0,
                "use_rope_freq_factors": 1,
            },
        }
        lowered = {"config": {}, "operations": [operation]}
        missing = build_ir_v8.generate_ir_lower_3(lowered, "decode")["operations"][0]
        self.assertEqual(missing["errors"], [])
        factor = next(arg for arg in missing["args"] if arg["name"] == "freq_factors")
        self.assertEqual(factor["expr"], "NULL")

        without_factors = dict(operation)
        without_factors["params"] = {**operation["params"], "use_rope_freq_factors": 0}
        disabled = build_ir_v8.generate_ir_lower_3(
            {"config": {}, "operations": [without_factors]}, "decode"
        )["operations"][0]
        self.assertEqual(disabled["errors"], [])

        with_weight = dict(operation)
        with_weight["weights"] = {
            "rope_freqs": {"name": "rope_freqs", "bump_offset": 64, "dtype": "fp32"}
        }
        resolved = build_ir_v8.generate_ir_lower_3(
            {"config": {}, "operations": [with_weight]}, "decode"
        )["operations"][0]
        self.assertEqual(resolved["errors"], [])
        factor = next(arg for arg in resolved["args"] if arg["name"] == "freq_factors")
        self.assertEqual(factor["weight_ref"], "rope_freqs")
        self.assertNotEqual(factor["expr"], "NULL")

    def test_resolved_selector_requires_resolved_contract_metadata(self) -> None:
        lowered = {
            "config": {},
            "operations": [{
                "idx": 0,
                "kernel": "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
                "function": "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
                "op": "attn",
                "layer": 0,
                "section": "body",
                "activations": {},
                "outputs": {},
                "scratch": [],
                "params": {},
                "resolved_contract": {
                    "function": "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
                    "kernel_id": "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
                },
            }],
        }
        call_ir = build_ir_v8.generate_ir_lower_3(lowered, "decode")
        errors = call_ir["operations"][0]["errors"]
        self.assertTrue(any("no explicit kernel selector" in error for error in errors))

    def test_resolved_selector_is_emitted_as_call_expression(self) -> None:
        lowered = {
            "config": {},
            "operations": [{
                "idx": 0,
                "kernel": "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
                "function": "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
                "op": "attn",
                "layer": 0,
                "section": "body",
                "activations": {},
                "outputs": {},
                "scratch": [],
                "params": {},
                "resolved_contract": {
                    "function": "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
                    "kernel_id": "attention_forward_decode_head_major_gqa_flash_f16cache_contract",
                    "selector": "CK_ATTN_REDUCTION_F16_ONLINE_FP32_MERGE",
                },
            }],
        }
        call_ir = build_ir_v8.generate_ir_lower_3(lowered, "decode")
        reduction = next(
            arg
            for arg in call_ir["operations"][0]["args"]
            if arg["name"] == "reduction"
        )
        self.assertEqual(reduction["source"], "resolved:kernel_selector")
        self.assertEqual(
            reduction["expr"], "CK_ATTN_REDUCTION_F16_ONLINE_FP32_MERGE"
        )

    def test_malformed_optional_call_metadata_is_a_hard_failure(self) -> None:
        bad_params = [
            {"name": "x", "source": "null:guessed"},
            {"name": "x", "source": "null", "cast": ""},
            {"name": "x", "source": "null", "alt": ["x", "x"]},
            {"name": "x", "source": "null", "ports": []},
            {"name": "x", "source": "null", "ports": ["input"]},
            {"name": "x", "source": "null", "ports": ["input:x", "input:x"]},
        ]
        for index, param in enumerate(bad_params):
            with self.subTest(param=param), tempfile.TemporaryDirectory(
                prefix=f"cke_call_abi_metadata_{index}_"
            ) as td:
                root = Path(td)
                (root / "synthetic.json").write_text(
                    json.dumps({
                        "id": "synthetic",
                        "impl": {"function": "synthetic_fn"},
                        "call_abi": {"version": 1, "params": [param]},
                    }),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(RuntimeError, "HARD CALL ABI FAULT"):
                    build_ir_v8.load_kernel_call_abis(root, legacy_bindings={})

    def test_resolved_operation_cannot_fall_back_to_legacy_binding(self) -> None:
        lowered = {
            "config": {},
            "operations": [{
                "idx": 0,
                "kernel": "im2patch",
                "function": "im2patch",
                "op": "patchify",
                "layer": -1,
                "section": "header",
                "resolved_contract": {"function": "im2patch", "kernel_id": "im2patch"},
            }],
        }
        from unittest.mock import patch
        lower = build_ir_v8.generate_ir_lower_3
        # Simulate a missing map and an available legacy binding explicitly.
        with patch.dict(lower.__globals__, {
            "load_kernel_call_abis": lambda **kw: {},
            "load_kernel_bindings": lambda: {"im2patch": {"params": []}},
        }):
            call_ir = lower(lowered, "prefill")
        self.assertIn("missing map-owned call_abi", call_ir["operations"][0]["errors"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
