#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V7_BUILD_PATH = ROOT / "version" / "v7" / "scripts" / "build_ir_v7.py"
V8_BUILD_PATH = ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"


def _load_module(name: str, path: Path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build_ir_v7 = _load_module("build_ir_v7_for_v8_scaffold_tests", V7_BUILD_PATH)
build_ir_v8 = _load_module("build_ir_v8_for_tests", V8_BUILD_PATH)


def _normalized_template_doc(doc: dict) -> dict:
    normalized = json.loads(json.dumps(doc))
    # Serving is a v8 bundle declaration, independent of the inherited
    # computational graph compared against the v7 seed below.
    normalized.pop("serving", None)
    normalized.pop("required_contracts", None)
    normalized.pop("required_numerical_contracts", None)
    # The opt-in decision overlay is activated only by the imported checkpoint.
    normalized.pop("block_bidirectional_contracts", None)
    # v8 makes the seed's implicit projection source explicit. Validate these
    # declarations separately before comparing the inherited graph topology.
    normalized.pop("projection_inputs", None)
    contract = normalized.get("contract")
    if isinstance(contract, dict):
        # Runtime preferences moved out of circuit flags in v8. They are not
        # graph topology and therefore are excluded from the v7 seed check.
        contract.pop("runtime_defaults", None)
    kernels = normalized.get("kernels")
    if isinstance(kernels, dict):
        for key in list(kernels):
            if (
                key.startswith("attn")
                or key in {
                    "ffn_norm",
                    "final_rmsnorm",
                    "geglu",
                    "post_attention_norm",
                    "post_ffn_norm",
                    "qk_norm",
                    "rope_qk",
                }
            ):
                kernels.pop(key)
        if not kernels:
            normalized.pop("kernels", None)
    flags = normalized.get("flags")
    if isinstance(flags, dict):
        for key in build_ir_v8._FORBIDDEN_TEMPLATE_FLAG_KEYS:
            flags.pop(key, None)
    attention_contract = normalized.get("contract", {}).get("attention_contract")
    if isinstance(attention_contract, dict):
        attention_contract.pop("train_runtime_contract", None)
        for key in (
            "layer_policy_config_key",
            "layer_kind_config_key",
            "state_policy_config_key",
            "attention_policy_config_key",
            "recurrent_policy_config_key",
            "rope_kind_config_key",
            "rope_param_mode",
            "kv_policy_config_key",
        ):
            attention_contract.pop(key, None)
    return normalized


class BuildIrV8ScaffoldTests(unittest.TestCase):
    def test_v8_template_root_is_isolated(self) -> None:
        self.assertEqual(build_ir_v8.V8_ROOT.name, "v8")
        self.assertTrue((build_ir_v8.V8_ROOT / "circuits" / "qwen3.json").exists())

    def _check_projection_edges(self, ops, edges):
        remaining = dict(edges)
        for index, node in enumerate(ops):
            if not isinstance(node, dict) or node.get("op") not in edges:
                continue
            op = node["op"]
            self.assertIn(op, remaining)
            source, target = remaining.pop(op)
            self.assertEqual(node.pop("graph_slots"), {
                "inputs": {"x": source}, "outputs": {"y": target},
            })
            # Keep conditional execution rules for the v7 comparison.
            if set(node) == {"op"}:
                ops[index] = op
        self.assertFalse(remaining)

    def test_v8_templates_match_current_v7_seed_after_runtime_policy_extraction(self) -> None:
        for name in ("gemma3", "llama", "qwen2", "qwen3", "qwen35"):
            with self.subTest(template=name):
                v7_doc = json.loads((ROOT / "version" / "v7" / "templates" / f"{name}.json").read_text(encoding="utf-8"))
                v8_doc = json.loads((ROOT / "version" / "v8" / "circuits" / f"{name}.json").read_text(encoding="utf-8"))
                # The v7 seed has no storage dispatch. Check the complete v8
                # binding set before comparing the inherited operation graph.
                storage = {"projection": ["logits", "mlp_down", "mlp_gate_up", "out_proj"]}
                if name == "qwen35":
                    storage["projection"] = sorted(storage["projection"] + [
                        "k_proj", "q_gate_proj", "recurrent_alpha_proj", "recurrent_beta_proj",
                        "recurrent_gate_proj", "recurrent_out_proj", "recurrent_qkv_proj", "v_proj",
                    ])
                    for expert in ("gated_shared_swiglu_expert_mlp", "moe_swiglu_expert_mlp"):
                        storage[expert] = [expert]
                self.assertEqual(v8_doc.pop("storage_reductions"), storage)
                projections = {"q_proj", "k_proj", "v_proj"}
                if name == "qwen35":
                    projections.remove("q_proj")
                    projections.update({
                        "q_gate_proj", "recurrent_qkv_proj", "recurrent_gate_proj",
                        "recurrent_alpha_proj", "recurrent_beta_proj",
                    })
                self.assertEqual(
                    v8_doc.get("projection_inputs"),
                    {op: {"x": "main_stream_q8"} for op in projections},
                )
                # Check v8 edges before comparing the inherited operation sequence.
                block = v8_doc["block_types"]["decoder"]
                mlp = {
                    "mlp_gate_up": ("main_stream", "mlp_scratch"),
                    "mlp_down": ("mlp_scratch", "main_stream"),
                }
                attention = {"out_proj": ("attn_scratch", "main_stream"), **mlp}
                self._check_projection_edges(block["footer"], {"logits": ("main_stream", "logits")})
                if name == "qwen35":
                    kinds = block["body"]["ops_by_kind"]
                    self._check_projection_edges(kinds["full_attention"], {
                        **attention,
                        "q_gate_proj": ("main_stream", "attn_q_gate_packed"),
                        "k_proj": ("main_stream", "k_scratch"),
                        "v_proj": ("main_stream", "v_scratch"),
                    })
                    self._check_projection_edges(kinds["recurrent"], {
                        **mlp,
                        "recurrent_qkv_proj": ("main_stream", "recurrent_qkv_packed"),
                        "recurrent_gate_proj": ("main_stream", "recurrent_z"),
                        "recurrent_alpha_proj": ("main_stream", "recurrent_alpha"),
                        "recurrent_beta_proj": ("main_stream", "recurrent_beta"),
                        "recurrent_out_proj": ("recurrent_normed", "main_stream"),
                    })
                else:
                    ops = block["body"]["ops"]
                    qkv = {
                        "op": "qkv_proj",
                        "graph_slots": {"inputs": {"x": "main_stream"}},
                        "split_outputs": {f"{k}_proj": {"y": f"{k}_scratch"} for k in "qkv"},
                    }
                    self.assertEqual(ops.count(qkv), 1)
                    ops[ops.index(qkv)] = "qkv_proj"
                    self._check_projection_edges(ops, attention)
                if name == "llama":
                    # These v8-only bindings are absent from the v7 seed. Pin the
                    # complete digest-to-renderer table including whitespace and stops.
                    contract = v8_doc["contract"]
                    self.assertEqual(contract["tokenizer_contract"].pop("accepted_tokenizer_types"),
                                     ["sentencepiece", "bpe"])
                    overrides = contract.pop("chat_contract_by_template_sha256")
                    self.assertCountEqual([spec["name"] for spec in overrides.values()],
                                          ["header_eot", "header_eot", "system_inst", "mistral_inst"])
                    canonical = json.dumps(overrides, sort_keys=True, separators=(",", ":")).encode()
                    self.assertEqual(hashlib.sha256(canonical).hexdigest(),
                                     "849671f1445ae9c6557afab4cad981d25cef27593001a562dc8ed3376c4ef365")
                    self.assertEqual(v8_doc.pop("kernels"), {
                        "rmsnorm": "rmsnorm_forward_llama_production",
                        "rope_init": "rope_precompute_cache_llama_cpu",
                        "rope_init_factored": "rope_precompute_cache_factored_llama_cpu",
                        "rope_qk": "rope_forward_qk_pairwise_llama_cpu",
                    })
                if name == "qwen3":
                    variants = v8_doc["contract"].pop("chat_contract_by_template_sha256")
                    self.assertEqual(set(variants), {
                        "57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361",
                        "87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5",
                    })
                    for contract in variants.values():
                        self.assertEqual(contract, {
                            "tool_protocol": "chatml_json_v1",
                            "last_user_prefix_by_thinking_mode": {"visible": "", "suppressed": ""},
                        })
                if name == "qwen35":
                    # v8 selects these serving overrides by exact template digest.
                    # Check every override before comparing the inherited graph.
                    prefixes = {
                        "last_user_prefix_by_thinking_mode": {"visible": "", "suppressed": ""},
                        "assistant_generation_prefix_by_thinking_mode": {
                            "visible": "<|im_start|>assistant\n<think>\n",
                            "suppressed": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                        },
                    }
                    self.assertEqual(v8_doc["contract"].pop("chat_contract_by_template_sha256"), {
                        "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041": {
                            **prefixes, "thinking_mode_default": "suppressed",
                        },
                        "7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67": prefixes,
                    })
                    # The v8 GGUF importer also accepts the end-of-text alias,
                    # including on the first generated token. Check these two
                    # intentional changes before comparing all remaining fields.
                    v7_chat = v7_doc["contract"]["chat_contract"]
                    v8_chat = v8_doc["contract"]["chat_contract"]
                    self.assertEqual(v8_chat.pop("assistant_history_preamble"), "<think>\n")
                    self.assertEqual(v7_chat.pop("token_stop_markers"), ["<|im_end|>"])
                    self.assertEqual(v8_chat.pop("token_stop_markers"), ["<|im_end|>", "<|endoftext|>"])
                    self.assertEqual(v7_chat.pop("min_response_tokens"), 8)
                    self.assertEqual(v8_chat.pop("min_response_tokens"), 0)
                    # Compare the inherited path with BF16 extensions inactive.
                    ops_by_kind = v8_doc["block_types"]["decoder"]["body"]["ops_by_kind"]
                    legacy_recurrent = []
                    config = {"recurrent_qkv_weight_dtype": "q6_k"}
                    for item in ops_by_kind["recurrent"]:
                        if isinstance(item, dict) and item.get("op") == "recurrent_core":
                            if build_ir_v8._template_item_is_active(item, config):
                                self.assertEqual(set(item), {"op", "when"})
                                legacy_recurrent.append(item["op"])
                        else:
                            legacy_recurrent.append(item)
                    ops_by_kind["recurrent"] = legacy_recurrent
                self.assertEqual(_normalized_template_doc(v8_doc), _normalized_template_doc(v7_doc))

    def test_qwen_recurrent_packed_qkv_is_bound_only_for_bf16_prefill(self) -> None:
        for name in ("qwen35", "qwen38"):
            path = ROOT / "version" / "v8" / "circuits" / f"{name}.json"
            circuit = json.loads(path.read_text(encoding="utf-8"))
            section = circuit["block_types"]["decoder"]["body"]["ops_by_kind"]["recurrent"]
            for dtype in ("q6_k", "bf16"):
                config = {"recurrent_qkv_weight_dtype": dtype}
                active = build_ir_v8._normalize_template_op_items(section, config=config)
                with self.subTest(circuit=name, dtype=dtype):
                    cores = [item for item in active if item["op"] == "recurrent_core"]
                    self.assertEqual(len(cores), 1)
                    for phase in ("prefill", "decode"):
                        slots = build_ir_v8._template_graph_slots(cores[0], phase)
                        inputs = slots.get("inputs", {})
                        if dtype == "bf16" and phase == "prefill":
                            self.assertEqual(inputs.get("packed_qkv"), "recurrent_conv_qkv")
                        else:
                            self.assertNotIn("packed_qkv", inputs)

    def test_qwen35_serving_profile_is_declared_separately_from_graph(self) -> None:
        circuit = json.loads((ROOT / "version" / "v8" / "circuits" / "qwen35.json").read_text(encoding="utf-8"))
        self.assertEqual(
            circuit.get("serving"),
            {
                "schema": "cke.circuit_serving.v1",
                "profile_ref": "serving_profiles/qwen_tools_v1.json",
                "default_variant": "publisher",
            },
        )
        profile_path = ROOT / "version" / "v8" / circuit["serving"]["profile_ref"]
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        self.assertEqual(profile["schema"], "cke.serving_profile.v1")
        self.assertEqual(profile["variants"]["publisher"]["output_protocol"], "qwen_xml")

    def test_v8_seeded_templates_do_not_embed_runtime_policy_flags(self) -> None:
        for name in ("gemma3", "llama", "qwen2", "qwen3", "qwen35"):
            with self.subTest(template=name):
                v8_doc = json.loads((ROOT / "version" / "v8" / "circuits" / f"{name}.json").read_text(encoding="utf-8"))
                flags = v8_doc.get("flags", {})
                self.assertIsInstance(flags, dict)
                for key in build_ir_v8._FORBIDDEN_TEMPLATE_FLAG_KEYS:
                    self.assertNotIn(key, flags)

    def test_v7_seed_parser_filters_conditional_graph_branches(self) -> None:
        section = [
            {"op": "dense", "when": {"config_key": "mode", "not_equals": "moe"}},
            {"op": "routed", "when": {"config_key": "mode", "equals": "moe"}},
        ]
        self.assertEqual(build_ir_v7._extract_template_ops(section, {"mode": "dense"}), ["dense"])
        self.assertEqual(build_ir_v7._extract_template_ops(section, {"mode": "moe"}), ["routed"])

        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            build_ir_v7._extract_template_ops(
                [{"op": "invalid", "when": {"config_key": "mode"}}],
                {"mode": "dense"},
            )

    def test_v8_rope_resolution_requires_explicit_compatible_kernel(self) -> None:
        cases = [
            ({}, {"rope_qk": "rope_forward_qk"}),
            ({"rope_layout": "split"}, {"rope_qk": "rope_forward_qk"}),
            ({"rope_layout": "interleaved"}, {"rope_qk": "rope_forward_qk_pairwise"}),
            ({"rope_layout": "split"}, {"rope_qk": "rope_forward_qk_custom"}),
        ]
        for config, kernels in cases:
            with self.subTest(config=config, kernels=kernels):
                self.assertEqual(
                    build_ir_v8._resolve_rope_qk_kernel(config, kernels),
                    kernels["rope_qk"],
                )

        for config, kernels in [
            ({"rope_layout": "interleaved"}, {}),
            ({"rope_layout": "split"}, {}),
            ({"rope_layout": "interleaved"}, {"rope_qk": "rope_forward_qk"}),
        ]:
            with self.subTest(config=config, kernels=kernels):
                with self.assertRaises(RuntimeError):
                    build_ir_v8._resolve_rope_qk_kernel(config, kernels)

    def test_v8_uses_local_kernel_registry(self) -> None:
        registry = build_ir_v8.load_kernel_registry()
        self.assertIsInstance(registry, dict)
        self.assertTrue(registry)
        self.assertEqual(build_ir_v8.V8_ROOT.name, "v8")
        self.assertTrue((build_ir_v8.V8_ROOT / "kernel_maps" / "KERNEL_REGISTRY.json").exists())

    def test_circuit_owned_activation_bindings_keep_two_streams_distinct(self) -> None:
        graph = {
            "inputs": {
                "hidden": {"slot": "main_stream", "dtype": "fp32"},
                "aux": {"slot": "routed_free_stream", "dtype": "fp32"},
            },
            "outputs": {
                "next_main": {"slot": "main_stream", "dtype": "fp32"},
                "next_aux": {"slot": "routed_free_stream", "dtype": "fp32"},
            },
        }
        assignments = build_ir_v8.plan_memory(
            [{"idx": 0, "op": "future_architecture_composite", "layer": 1, "dataflow": graph}],
            slot_bindings={"routed_free_stream": "layer_output"},
        )[0]
        self.assertEqual(assignments["inputs"]["hidden"]["buffer"], "A_EMBEDDED_INPUT")
        self.assertEqual(assignments["inputs"]["aux"]["buffer"], "layer_output")
        self.assertEqual(assignments["outputs"]["next_aux"]["buffer"], "layer_output")

    def test_explicit_projection_input_slot_overrides_legacy_stream_default(self) -> None:
        graph = {
            "inputs": {
                "x": {"slot": "normalized_stream", "dtype": "fp32"},
            },
            "outputs": {
                "y": {"slot": "q_scratch", "dtype": "fp32"},
            },
        }
        assignment = build_ir_v8.plan_memory(
            [{"idx": 0, "op": "q_proj", "layer": 0, "dataflow": graph}],
            slot_bindings={"normalized_stream": "layer_input"},
        )[0]

        self.assertEqual(assignment["inputs"]["x"]["buffer"], "layer_input")

    def test_activation_binding_contract_rejects_empty_names(self) -> None:
        self.assertEqual(
            build_ir_v8._template_activation_bindings(
                {"activation_bindings": {"routed_free_stream": "layer_output"}}
            ),
            {"routed_free_stream": "layer_output"},
        )
        with self.assertRaisesRegex(RuntimeError, "activation_bindings"):
            build_ir_v8._template_activation_bindings(
                {"activation_bindings": {"routed_free_stream": ""}}
            )

    def test_circuit_owned_activation_buffers_resolve_generic_shape_expressions(self) -> None:
        specs = build_ir_v8._template_activation_buffer_specs(
            {
                "activation_buffers": {
                    "collected": {
                        "shape": [
                            {"config": "rows"},
                            {"mul": [{"config": "width"}, {"config": "slices"}]},
                        ]
                    }
                }
            },
            {"rows": 5, "width": 7, "slices": 3},
        )
        self.assertEqual(specs["collected"]["shape"], "[5, 21]")
        self.assertEqual(specs["collected"]["size"], 5 * 21 * 4)
        self.assertEqual(specs["collected"]["dtype"], "fp32")

    def test_circuit_owned_activation_buffers_reject_missing_or_zero_extents(self) -> None:
        template = {"activation_buffers": {"scratch": {"shape": [{"config": "rows"}]}}}
        with self.assertRaisesRegex(RuntimeError, "missing config key"):
            build_ir_v8._template_activation_buffer_specs(template, {})
        with self.assertRaisesRegex(RuntimeError, "non-positive extent"):
            build_ir_v8._template_activation_buffer_specs(template, {"rows": 0})

    def test_circuit_owned_activation_buffers_reject_unknown_dtype(self) -> None:
        template = {
            "activation_buffers": {
                "scratch": {"shape": [4, 8], "dtype": "mystery_float"}
            }
        }
        with self.assertRaisesRegex(RuntimeError, "unsupported storage type"):
            build_ir_v8._template_activation_buffer_specs(template, {})


if __name__ == "__main__":
    unittest.main()
