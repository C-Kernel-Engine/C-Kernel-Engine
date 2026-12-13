from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str((ROOT / "version" / "v8" / "scripts").resolve()))


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = _load("audit_dsl_policy_v8", ROOT / "version" / "v8" / "scripts" / "audit_dsl_policy_v8.py")
build_ir = _load("build_ir_v8_dsl_policy", ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py")


class V8DSLPolicyTests(unittest.TestCase):
    def test_cleaned_compiler_functions_have_no_model_literals(self) -> None:
        report = audit.audit()
        self.assertEqual(report["status"], "pass", report["findings"])
        self.assertGreaterEqual(report["checked_functions"], 9)
        policy = json.loads(audit.DEFAULT_POLICY.read_text(encoding="utf-8"))
        allowed_sites = sum(policy["model_literal_site_limits"].values())
        self.assertLessEqual(report["model_literal_sites"], allowed_sites)

    def test_shared_training_and_bundle_paths_reject_model_dispatch(self) -> None:
        policy = json.loads(audit.DEFAULT_POLICY.read_text(encoding="utf-8"))
        for name in ("clef", "kokoro", "inkling", "daisyrose", "drama3"):
            self.assertIn(name, policy["forbidden_model_literals"])
            source = "def lower(config):\n    if config.get('model') == '" + name + "':\n        return 'special'\n"
            self.assertTrue(audit.scan_source(
                source, ["lower"], policy["forbidden_model_literals"], path="synthetic.py"))
        for name in ("lower_circuit_training_v8.py", "compile_checked_bundle_v8.py",
                     "generated_composition_contract_v8.py", "codegen_checked_calls_v8.py",
                     "checked_bundle_evidence_v8.py", "map_training_binding_v8.py"):
            key = "version/v8/scripts/" + name
            self.assertIn(key, policy["compiler_files"])
            self.assertEqual(policy["model_literal_site_limits"][key], 0)
        for name, function in (("codegen_train_runtime_v7.py", "generate_c"),
                               ("lower_ir2_backward_v7.py", "synthesize_ir2_backward"),
                               ("generate_train_layout_v7.py", "build_layout")):
            self.assertIn(function, policy["compiler_functions"]["version/v7/scripts/" + name])

    def test_model_literal_inventory_accepts_debt_reduction(self) -> None:
        policy = json.loads(audit.DEFAULT_POLICY.read_text(encoding="utf-8"))
        relative_path = "version/v8/scripts/codegen_prefill_v8.py"
        current = audit.audit()["model_literal_inventory"][relative_path]["sites"]
        policy["model_literal_site_limits"][relative_path] = current + 1
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")
            report = audit.audit(path)
        self.assertEqual(report["status"], "pass", report["findings"])

    def test_model_literal_inventory_ignores_docs_and_counts_code(self) -> None:
        source = '''
"""Qwen in a module docstring is not executable specialization."""
GEMMA_PROVIDER = "gemma_runtime_provider"

def lower():
    """Qwen in a function docstring is not executable specialization."""
    # Gemma in a comment is also not executable specialization.
    return "qwen_runtime_branch"
'''
        row = audit.count_model_literal_sites(source, ["qwen", "gemma"], path="synthetic.py")
        self.assertEqual(row["sites"], 2)
        self.assertEqual(row["functions"], {"<module>": 1, "lower": 1})

    def test_model_literal_site_limit_is_fail_closed(self) -> None:
        policy = json.loads(audit.DEFAULT_POLICY.read_text(encoding="utf-8"))
        relative_path = "version/v8/scripts/codegen_prefill_v8.py"
        current = audit.audit()["model_literal_inventory"][relative_path]["sites"]
        self.assertGreater(current, 0)
        policy["model_literal_site_limits"][relative_path] = current - 1
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")
            report = audit.audit(path)
        self.assertEqual(report["status"], "fail")
        self.assertTrue(
            any(finding.get("kind") == "model_literal_site_limit" for finding in report["findings"])
        )

    def test_ast_policy_rejects_model_specific_branch(self) -> None:
        source = """
def lower(config):
    if config.get('model') == 'qwen_new':
        return 'special_kernel'
    return 'generic_kernel'
"""
        findings = audit.scan_source(source, ["lower"], ["qwen", "gemma"], path="synthetic.py")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["function"], "lower")

    def test_audio_bringup_cannot_add_whisper_compiler_dispatch(self) -> None:
        source = """
def lower(config):
    if config.get('model_type') == 'whisper':
        return 'resolved_audio_kernel'
    return config['resolved_kernel']
"""
        policy = json.loads(audit.DEFAULT_POLICY.read_text(encoding="utf-8"))
        self.assertIn("whisper", policy["forbidden_model_literals"])
        literal_findings = audit.scan_source(
            source,
            ["lower"],
            policy["forbidden_model_literals"],
            path="synthetic_audio_codegen.py",
        )
        dispatch_findings = audit.scan_model_dispatch_source(
            source,
            policy["forbidden_dispatch_keys"],
            path="synthetic_audio_codegen.py",
        )
        self.assertEqual(len(literal_findings), 1)
        self.assertEqual(len(dispatch_findings), 1)

    def test_ast_policy_rejects_aliased_model_dispatch(self) -> None:
        source = """
def lower(config):
    family = config.get('model_type', '')
    selected = family
    if selected == 'future_model':
        return 'special_kernel'
    return 'generic_kernel'
"""
        findings = audit.scan_model_dispatch_source(
            source,
            ["model", "model_type", "arch", "family"],
            path="synthetic.py",
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["kind"], "model_dispatch")

    def test_subscript_family_dispatch_is_detected_for_an_unknown_family(self):
        source = "def lower(cfg):\n    arch = cfg['arch']\n    return 1 if arch == 'new' else 2"
        findings = audit.scan_model_dispatch_source(source, ["arch"], path="lower.py")
        self.assertEqual([item["kind"] for item in findings], ["model_dispatch"])

    def test_family_keyed_selection_without_if(self):
        for selection in ("return table[key](cfg)", "return table.get(key, default)(cfg)",
                          "match key:\n        case 'x': return 1"):
            for field, expected in (("family", True), ("kernel_id", False)):
                source = f"def select(cfg):\n    key = cfg['{field}']\n    {selection}"
                with self.subTest(selection=selection, field=field):
                    findings = audit.scan_model_dispatch_source(source, ["family"], path="x.py")
                    self.assertEqual(bool(findings), expected)

    def test_builtin_circuits_normalize_after_inheritance_and_composition(self):
        paths = sorted((ROOT / "version/v8/circuits").glob("*.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(circuit=path.stem):
                template = build_ir._load_builtin_template_doc(path.stem)
                self.assertTrue(template.get("block_types"))
                for name, block in template["block_types"].items():
                    for inventory in (False, True):
                        with self.subTest(block=name, inventory=inventory):
                            build_ir._normalize_template_op_items(
                                block.get("header", []), include_inactive=inventory, config={})
                            build_ir._collect_body_items_for_validation(
                                block.get("body", []), {}, include_inactive=inventory)
                            build_ir._normalize_block_footer_items(
                                block, {}, include_inactive=inventory)

    def test_compiler_never_silently_drops_malformed_operations(self):
        bad_items = [None, 7, {}, " ", {"op": "add", "id": ""},
                     {"op": "add", "lowering": {"enabled": "false"}}]
        for item in bad_items:
            for normalize in (
                lambda ops: build_ir._normalize_template_op_items(ops, config={}),
                lambda ops: build_ir._resolve_body_items_for_layer({"ops": ops}, {}, 0),
                lambda ops: build_ir._normalize_block_footer_items({"footer": ops}, {}),
            ):
                with self.subTest(item=item):
                    with self.assertRaisesRegex(RuntimeError, "HARD CIRCUIT OP FAULT.*index 1"):
                        normalize(["add", item])
        with self.assertRaisesRegex(RuntimeError, "ordered operation list"):
            build_ir._normalize_template_op_items("add")
        with self.assertRaisesRegex(RuntimeError, "duplicate id"):
            build_ir._template_section_id_map([{"op": "a", "id": "x"}, {"op": "b", "id": "x"}])
        self.assertEqual(build_ir._extract_template_ops(["add", "add"]), ["add", "add"])

    def test_bad_variant_cannot_silently_select_generic_body(self):
        config = {"layer_kinds": ["dense"]}
        for variants in (None, [], {}, {"dense": "add"}, {" Dense ": ["add"]}):
            body = {"ops": ["add"], "ops_by_kind": variants}
            with self.subTest(variants=variants):
                with self.assertRaisesRegex(RuntimeError, "ops_by_kind"):
                    build_ir._resolve_body_items_for_layer(body, config, 0)
                with self.assertRaisesRegex(RuntimeError, "ops_by_kind"):
                    build_ir._collect_body_items_for_validation(body, config)
        body = {"ops_by_kind": {"dense": ["add"], "other": [None]}}
        with self.assertRaisesRegex(RuntimeError, "invalid op"):
            build_ir._collect_body_items_for_validation(body, config)
        body["ops_by_kind"]["other"] = ["mul"]
        self.assertEqual(build_ir._collect_body_items_for_validation(body, config), [{"op": "add"}])

    def test_conditions_are_checked_before_filtering(self):
        for condition in (None, {"config_key": "", "equals": 0},
                          {"config_key": "a..b", "in": [0]},
                          {"config_key": "a", "in": []},
                          {"config_key": "a", "equals": 0, "typo": 1}):
            for inventory in (True, False):
                item = {"op": "add", "status": "disabled", "when": condition}
                with self.subTest(condition=condition, inventory=inventory):
                    with self.assertRaisesRegex(RuntimeError, "HARD CIRCUIT CONDITION FAULT.*add"):
                        build_ir._normalize_template_op_items([item], include_inactive=inventory)

    def test_footer_distinguishes_inactive_and_undeclared_producers(self):
        branch = {"name": "encoder", "when": {"config_key": "enabled", "equals": True}}
        stitch = {"op": "collect", "inputs": ["branch.encoder", "branch.skip"]}
        block = {"branches": [branch, {"name": "skip"}], "footer": [stitch]}
        normalize = build_ir._normalize_block_footer_items
        self.assertEqual(normalize(block, {"enabled": False}), [])
        self.assertEqual(normalize(block, {"enabled": True}), [stitch])
        disabled = dict(stitch, status="disabled")
        self.assertEqual(normalize(dict(block, footer=[disabled]), {"enabled": True}), [])
        for inventory in (False, True):
            for inputs in ("branch.missing", ["branch.missing"], [" branch.missing"]):
                with self.subTest(inputs=inputs, inventory=inventory):
                    with self.assertRaisesRegex(RuntimeError, "HARD CIRCUIT BRANCH FAULT"):
                        normalize({"footer": [dict(disabled, inputs=inputs)]}, {}, include_inactive=inventory)
        for branches in ([], [branch], [branch, branch], [None], ["skip"], [{}], {}):
            with self.subTest(branches=branches):
                with self.assertRaisesRegex(RuntimeError, "HARD CIRCUIT BRANCH FAULT"):
                    normalize(dict(block, branches=branches), {"enabled": True})

    def test_sentencepiece_mode_is_independent_of_model_and_template_names(self):
        def generate(name, algorithm):
            manifest = {
                "template": {"name": name, "contract": {
                    "tokenizer_contract": {"tokenizer_type": "sentencepiece"}}},
                "entries": [{"name": key, "size": 0} for key in
                            ("vocab_offsets", "vocab_strings", "vocab_merges")],
                "special_tokens": {} if algorithm is None else {"tokenizer_model": algorithm},
            }
            ops = build_ir.generate_init_ops(manifest, {"vocab_size": 32, "model_type": name})
            return next(op["c_code"] for op in ops if op["op"] == "tokenizer_init")

        for tag in (None, "sentencepiece", "spm", "unigram", "llama"):
            with self.subTest(tag=tag):
                code = generate("gemma3", tag)
                self.assertEqual(code, generate("renamed_encoder", tag))
                mode = "LLAMA" if tag == "llama" else "UNIGRAM"
                self.assertIn(f"spm_mode = CK_SPM_MODE_{mode};", code["init"])
                prefix = "true" if tag == "llama" else "false"
                self.assertIn(f"add_space_prefix = {prefix};", code["init"])
        with self.assertRaisesRegex(ValueError, "circuit/imported tokenizer type mismatch"):
            generate("gemma3", "bpe")
        for bad in ("unknown_algorithm", 123):
            with self.assertRaisesRegex(ValueError, "SentencePiece tokenizer_model"):
                generate("gemma3", bad)
        policy = json.loads(audit.DEFAULT_POLICY.read_text())
        init = policy["compiler_files"]["version/v8/dsl_compiler/initialization.py"]
        self.assertEqual(init["exclude_functions"], [])

    def test_compiler_stage_cannot_drop_either_policy_check(self):
        module = "version/v8/dsl_compiler/fusion.py"
        policy = json.loads(audit.DEFAULT_POLICY.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "policy.json"
            for section in ("compiler_files", "model_literal_site_limits"):
                with self.subTest(section=section):
                    entry = policy[section].pop(module)
                    path.write_text(json.dumps(policy), encoding="utf-8")
                    report = audit.audit(path)
                    self.assertEqual(report["status"], "fail")
                    self.assertIn({"kind": "missing_compiler_policy", "path": module,
                                   "missing": [section]}, report["findings"])
                    policy[section][module] = entry

    def test_empty_dispatch_keys_cannot_disable_gate(self):
        policy = json.loads(audit.DEFAULT_POLICY.read_text(encoding="utf-8"))
        policy["forbidden_dispatch_keys"] = []
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaisesRegex(audit.DSLPolicyError, "forbidden_dispatch_keys"):
                audit.audit(path)

    def test_inventory_separates_tooling_from_blocking_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            stage = root / "version/v8/dsl_compiler/circuits.py"
            tool = root / "version/v8/tts/example.py"
            for file in (stage, tool):
                file.parent.mkdir(parents=True)
                file.write_text("def select(cfg): return table[cfg.family]", encoding="utf-8")
            with patch.object(audit, "REPO_ROOT", root):
                report = audit.inventory_scripts(audit.DEFAULT_POLICY)
            self.assertEqual(report["checked_files"], 2)
            self.assertEqual(report["candidate_count"], 2)
            self.assertEqual([row["dispatch_gate"] for row in report["files"]], [True, False])

    def test_v8_dispatch_policy_has_no_function_exceptions(self):
        policy = json.loads(audit.DEFAULT_POLICY.read_text())
        self.assertTrue({"model", "model_type", "arch", "family"}.issubset(
            policy["forbidden_dispatch_keys"]))
        for path, rules in policy["compiler_files"].items():
            with self.subTest(path=path):
                self.assertFalse(rules.get("exclude_functions"))

    def test_dispatch_hidden_in_filters_and_mapping_operations(self):
        for body in (
            "return [p for p in providers if p.ready if cfg.family == p.tag]",
            "return next(p for p in providers if cfg['family'] in p.tags)",
            "return table.pop(cfg.get('family'))",
            "return table.setdefault(cfg.family, fallback)",
            "key = cfg.pop('family')\n    return table[key]",
            "value = (key := cfg.family)\n    return table[key]",
        ):
            for field in ("family", "kernel_id"):
                source = "def lower(cfg):\n    " + body.replace("family", field)
                with self.subTest(source=source):
                    hits = audit.scan_model_dispatch_source(source, ["family"], path="lower.py")
                    self.assertEqual(bool(hits), field == "family")
                    for hit in hits:
                        self.assertEqual(hit["function"], "lower")
                        self.assertIn(field if "key" not in body else "key", hit["value"])

    def test_dispatch_in_new_scopes_and_indirect_reads(self):
        for source in (
            "provider = table[cfg.get('family')]",
            "select = lambda cfg: table[cfg.family]",
            "def select(*, family): return table[family]",
            "def select(cfg):\n    key = getattr(cfg, 'family')\n    return table.get(key)",
            "def select(cfg):\n    if cfg.family == 'unseen': return 1",
            "def select(cfg):\n    match cfg.op:\n        case 'add' if cfg.family: return 1",
        ):
            for field in ("family", "kernel_id"):
                with self.subTest(source=source, field=field):
                    hits = audit.scan_model_dispatch_source(
                        source.replace("family", field), ["family"], path="stage.py")
                    self.assertEqual(bool(hits), field == "family")
                    for hit in hits:
                        self.assertGreater(hit["line"], 0)
                        self.assertEqual(hit["path"], "stage.py")

    def test_cli_rejection_does_not_allow_value_based_branch(self):
        source = "def main(args):\n    if args.model: raise ValueError()"
        for condition, expected in (("args.model", False), ("args.model == 'new'", True)):
            hits = audit.scan_model_dispatch_source(
                source.replace("args.model", condition), ["model"], path="cli.py")
            self.assertEqual(bool(hits), expected)

    def test_ast_policy_allows_exact_operation_dispatch(self) -> None:
        source = """
def lower(op):
    if op == 'registered_family_named_kernel':
        return op
    return 'other_registered_kernel'
"""
        self.assertEqual(
            audit.scan_model_dispatch_source(
                source,
                ["model", "model_type", "arch", "family"],
                path="synthetic.py",
            ),
            [],
        )

    def test_runtime_defaults_are_key_order_deterministic(self) -> None:
        first = {
            "contract": {
                "runtime_defaults": {
                    "prefer_q8_0_contract": True,
                    "activation_preference_by_op": {"mlp_down": "fp32", "out_proj": "q8_0"},
                }
            }
        }
        second = json.loads(json.dumps(first, sort_keys=True))
        self.assertEqual(
            build_ir._apply_circuit_runtime_defaults({}, first, source="first"),
            build_ir._apply_circuit_runtime_defaults({}, second, source="second"),
        )

    def test_runtime_default_override_is_explicit_and_stable(self) -> None:
        circuit = {
            "contract": {
                "runtime_defaults": {
                    "prefer_q8_0_contract": True,
                    "activation_preference_by_op": {"mlp_down": "fp32", "out_proj": "q8_0"},
                }
            }
        }
        actual = build_ir._apply_circuit_runtime_defaults(
            {"prefer_q8_0_contract": False, "activation_preference_by_op": {"mlp_down": "q8_0"}},
            circuit,
            source="override",
        )
        self.assertFalse(actual["prefer_q8_0_contract"])
        self.assertEqual(actual["activation_preference_by_op"]["mlp_down"], "q8_0")
        self.assertEqual(actual["activation_preference_by_op"]["out_proj"], "q8_0")

    def test_special_kernel_resolution_has_no_silent_default(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "rope_qk requires an exact circuit kernel mapping"):
            build_ir._resolve_rope_qk_kernel({"rope_layout": "split"}, {})
        with self.assertRaisesRegex(RuntimeError, "position_embeddings requires an exact circuit kernel mapping"):
            build_ir._resolve_position_embeddings_kernel({}, {})
        self.assertEqual(
            build_ir._resolve_rope_qk_kernel(
                {"rope_layout": "multi_section_1d"},
                {"rope_qk": "mrope_qk_text"},
            ),
            "mrope_qk_text",
        )
        position_kernels = {
            "position_embeddings": {
                "default": "position_embeddings_add_tiled_2d",
                "align_corners_bilinear": "position_embeddings_add_tiled_2d_align_corners",
            }
        }
        self.assertEqual(
            build_ir._resolve_position_embeddings_kernel({}, position_kernels),
            "position_embeddings_add_tiled_2d",
        )
        self.assertEqual(
            build_ir._resolve_position_embeddings_kernel(
                {"position_interpolation_policy": "align_corners_bilinear"},
                position_kernels,
            ),
            "position_embeddings_add_tiled_2d_align_corners",
        )
        with self.assertRaisesRegex(RuntimeError, "no exact circuit kernel mapping"):
            build_ir._resolve_position_embeddings_kernel(
                {"position_interpolation_policy": "misspelled_policy"},
                position_kernels,
            )

    def test_kernel_availability_does_not_substitute_broader_operation(self) -> None:
        registry = {"kernels": [{"op": "attention"}]}
        self.assertEqual(
            build_ir.validate_kernel_availability(
                registry,
                ["attention", "attention_sliding", "attn_sliding"],
            ),
            {
                "attention": True,
                "attention_sliding": False,
                "attn_sliding": False,
            },
        )

    def test_hydration_prefers_explicit_circuit_and_preserves_legacy_lookup(self):
        for template, model in (({"name": " QWEN3VL "}, "qwen35"), ({}, " QWEN3VL ")):
            with self.subTest(template=template, model=model):
                hydrated = build_ir._hydrate_manifest_template({
                    "template": template, "config": {"model": model},
                })
                bridge = hydrated["config"]["multimodal_bridge_contract"]
                self.assertEqual(bridge["position_policy"], "mrope_2d")

    def test_hydration_propagates_multimodal_capability_without_family_dispatch(self) -> None:
        manifest = {
            "config": {"model": "qwen3vl"},
            "template": {"name": "qwen3vl"},
        }
        hydrated = build_ir._hydrate_manifest_template(manifest)
        bridge = hydrated["config"].get("multimodal_bridge_contract")
        self.assertIsInstance(bridge, dict)
        self.assertEqual(bridge.get("position_policy"), "mrope_2d")
        self.assertFalse(hydrated["config"]["prefill_gateup_swiglu_fusion_default"])

    def test_qwen35_selects_certified_unfused_gateup_swiglu_by_default(self) -> None:
        manifest = {
            "config": {"model": "qwen35"},
            "template": {"name": "qwen35"},
        }

        hydrated = build_ir._hydrate_manifest_template(manifest)

        self.assertFalse(hydrated["config"]["prefill_gateup_swiglu_fusion_default"])

    def test_qwen36vl_fma_ssm_selector_is_unique_and_explicit(self) -> None:
        manifest = build_ir._hydrate_manifest_template({
            "config": {
                "model": "qwen35",
                "recurrent_ssm_arithmetic": "llama_fma",
            },
            "template": {"name": "qwen35"},
        })

        plans = build_ir._resolve_manifest_execution_contracts(manifest, "prefill")
        ssm_plans = [
            plan
            for plan in plans
            if "recurrent_ssm_conv" in plan.get("template_ops", [])
        ]
        self.assertEqual(len(ssm_plans), 1)
        self.assertEqual(
            ssm_plans[0]["kernel"]["function"],
            "ssm_conv1d_forward_llama_fma",
        )

    def test_attention_dimensions_are_config_driven_across_layouts(self) -> None:
        uniform = {
            "embed_dim": 1024,
            "num_heads": 8,
            "num_kv_heads": 2,
            "head_dim": 128,
            "attn_out_dim": 1024,
            "rotary_dim": 64,
            "rope_theta": 500000.0,
            "use_rope_freq_factors": 1,
        }
        params: dict[str, object] = {}
        build_ir.apply_layer_attention_dims("rope_qk", params, 0, uniform)
        self.assertEqual(params["q_dim"], 1024)
        self.assertEqual(params["k_dim"], 256)
        self.assertEqual(params["v_dim"], 256)
        self.assertEqual(params["n_dims"], 64)
        self.assertEqual(params["use_rope_freq_factors"], 1)

        per_layer = dict(uniform)
        per_layer.update(
            {
                "layer_q_head_dim": [128, 256],
                "layer_k_head_dim": [128, 256],
                "layer_v_head_dim": [256, 256],
                "layer_q_dim": [1024, 2048],
                "layer_rotary_dim": [64, 128],
                "layer_sliding_window": [4096, 0],
                "layer_rope_kind": ["swa", "full"],
                "rope_theta_swa": 10000.0,
            }
        )
        params = {}
        build_ir.apply_layer_attention_dims("attn_shared_kv", params, 1, per_layer)
        self.assertEqual(params["q_head_dim"], 256)
        self.assertEqual(params["q_dim"], 2048)
        self.assertEqual(params["k_dim"], 2048)
        self.assertEqual(params["v_dim"], 2048)
        self.assertEqual(params["num_kv_heads"], 8)

    def test_incomplete_per_layer_dimensions_hard_fail(self) -> None:
        config = {
            "embed_dim": 1024,
            "num_heads": 8,
            "num_kv_heads": 2,
            "head_dim": 128,
            "layer_q_head_dim": [128],
        }
        with self.assertRaisesRegex(ValueError, "no value for layer 1"):
            build_ir.apply_layer_attention_dims("q_proj", {}, 1, config)

    def test_final_quant_dimensions_use_declared_projector_width(self) -> None:
        config = {"embed_dim": 896, "projector_in_dim": 4096, "model": "unknown_family"}
        self.assertEqual(
            build_ir.compute_matmul_dims("quantize_final_output", config),
            (4096, 4096),
        )

    def test_lowering_preserves_renamed_ir1_decode_attention_kernel(self) -> None:
        op = {
            "op": "attn_shared_kv",
            "kernel": "renamed_exact_decode_provider_id",
            "function": "renamed_exact_decode_provider_function",
            "resolved_contract": {
                "kernel_id": "renamed_exact_decode_provider_id",
                "function": "renamed_exact_decode_provider_function",
            },
        }
        self.assertEqual(
            build_ir._require_resolved_decode_attention_kernel(op),
            "renamed_exact_decode_provider_id",
        )

    def test_lowering_rejects_incomplete_or_ambiguous_attention_selection(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "without an exact IR1 kernel"):
            build_ir._require_resolved_decode_attention_kernel({"op": "attn"})
        with self.assertRaisesRegex(RuntimeError, "does not match resolved contract"):
            build_ir._require_resolved_decode_attention_kernel(
                {
                    "op": "attn_sliding",
                    "kernel": "provider_a",
                    "function": "provider_function",
                    "resolved_contract": {
                        "kernel_id": "provider_b",
                        "function": "provider_function",
                    },
                }
            )
        with self.assertRaisesRegex(RuntimeError, "does not match resolved contract function"):
            build_ir._require_resolved_decode_attention_kernel(
                {
                    "op": "attn",
                    "kernel": "provider_a",
                    "function": "provider_function_a",
                    "resolved_contract": {
                        "kernel_id": "provider_a",
                        "function": "provider_function_b",
                    },
                }
            )

    def test_weight_policy_is_circuit_owned_and_conditional(self) -> None:
        circuit = {
            "contract": {
                "weight_policy": {
                    "ignore": [
                        {
                            "pattern": "layer.*.bridge_scale",
                            "reason": "external bridge owns this scale",
                            "when": {"config_key": "bridge.mode", "equals": "external"},
                        }
                    ]
                }
            }
        }
        weights = {"layer.0.bridge_scale", "layer.0.attn.weight"}
        self.assertEqual(
            build_ir._ignored_manifest_weights(circuit, {"bridge": {"mode": "external"}}, weights),
            {"layer.0.bridge_scale": "external bridge owns this scale"},
        )
        self.assertEqual(
            build_ir._ignored_manifest_weights(circuit, {"bridge": {"mode": "internal"}}, weights),
            {},
        )

    def test_invalid_weight_policy_hard_fails(self) -> None:
        circuit = {
            "contract": {
                "weight_policy": {
                    "ignore": [
                        {"pattern": "layer.*", "reason": "test", "model_family": "forbidden"}
                    ]
                }
            }
        }
        with self.assertRaisesRegex(RuntimeError, "HARD CIRCUIT WEIGHT POLICY FAULT"):
            build_ir._ignored_manifest_weights(circuit, {}, {"layer.0.weight"})

    def test_overlapping_weight_policy_rules_hard_fail(self) -> None:
        circuit = {
            "contract": {
                "weight_policy": {
                    "ignore": [
                        {"pattern": "layer.*", "reason": "broad"},
                        {"pattern": "*.weight", "reason": "suffix"},
                    ]
                }
            }
        }
        with self.assertRaisesRegex(RuntimeError, "matches multiple ignore rules"):
            build_ir._ignored_manifest_weights(circuit, {}, {"layer.0.weight"})

    def test_op_weight_binding_is_circuit_owned(self) -> None:
        circuit = {
            "contract": {
                "weight_policy": {
                    "op_bindings": [
                        {"section": "body", "op": "rope_qk", "weights": ["rope_freqs"]}
                    ]
                }
            }
        }
        self.assertEqual(
            build_ir._circuit_op_weight_keys(circuit, "body", "rope_qk"),
            ["rope_freqs"],
        )
        self.assertIsNone(build_ir._circuit_op_weight_keys(circuit, "body", "q_proj"))

    def test_required_circuit_weight_fails_when_manifest_omits_it(self) -> None:
        circuit = {
            "contract": {
                "weight_policy": {
                    "op_bindings": [
                        {"section": "body", "op": "rope_q", "weights": ["rope_freqs"], "required": True}
                    ]
                }
            }
        }
        binding = build_ir._circuit_op_weight_binding(circuit, "body", "rope_q")
        with self.assertRaisesRegex(RuntimeError, "missing required weights: rope_freqs"):
            build_ir._require_circuit_op_weights(binding, {}, "body", "rope_q", 29)
        build_ir._require_circuit_op_weights(
            binding, {"rope_freqs": {"name": "rope_freqs"}}, "body", "rope_q", 29
        )

        optional = {"section": "body", "op": "rope_qk", "weights": ["rope_freqs"]}
        build_ir._require_circuit_op_weights(optional, {}, "body", "rope_qk", 5)

    def test_policy_rejects_missing_function_instead_of_weakening_scope(self) -> None:
        policy = {
            "schema": "cke.v8_dsl_policy",
            "schema_version": 1,
            "forbidden_model_literals": ["qwen"],
            "compiler_functions": {"version/v8/scripts/build_ir_v8.py": ["function_does_not_exist"]},
        }
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaisesRegex(audit.DSLPolicyError, "policy function not found"):
                audit.audit(path)


if __name__ == "__main__":
    unittest.main()
