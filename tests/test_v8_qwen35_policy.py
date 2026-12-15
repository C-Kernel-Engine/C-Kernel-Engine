import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str((REPO_ROOT / "version" / "v8" / "scripts").resolve()))

from convert_gguf_to_bump_v8 import (  # type: ignore
    GGUFError,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    TensorInfo,
    ggml_tensor_bytes,
    main,
    qwen35_mtp_manifest,
    _resolve_chat_stop_ids,
    build_qwen35_execution_plan,
    qwen35_decoder_layer_count,
    qwen35_mtp_source_reason,
    resolve_qwen35_recurrent_qkv_weight_dtype,
)
from build_ir_v8 import _hydrate_manifest_template, build_ir1_direct  # type: ignore


class Qwen35MtpTests(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "general.architecture": "qwen35",
            "qwen35.block_count": 3,
            "qwen35.nextn_predict_layers": 1,
            "qwen35.embedding_length": 256,
            "qwen35.feed_forward_length": 512,
            "qwen35.attention.head_count": 4,
            "qwen35.attention.head_count_kv": 2,
            "qwen35.attention.key_length": 64,
            "qwen35.attention.value_length": 64,
        }
        self.tensors = {}
        self.size = 0

        def add(name, dims, dtype=0):
            info = TensorInfo(name, dims, dtype, self.size)
            self.tensors[name] = info
            self.size += (ggml_tensor_bytes(info) + 31) // 32 * 32

        add("token_embd.weight", (256, 32))
        for role in (
            "attn_norm",
            "post_attention_norm",
            "nextn.enorm",
            "nextn.hnorm",
            "nextn.shared_head_norm",
        ):
            add(f"blk.2.{role}.weight", (256,))
        for role in ("attn_q_norm", "attn_k_norm"):
            add(f"blk.2.{role}.weight", (64,))
        for role in ("attn_q", "ffn_up", "ffn_gate"):
            add(f"blk.2.{role}.weight", (256, 512), GGML_TYPE_Q4_K)
        for role in ("attn_k", "attn_v"):
            add(f"blk.2.{role}.weight", (256, 128), GGML_TYPE_Q6_K)
        add("blk.2.attn_output.weight", (256, 256), GGML_TYPE_Q4_K)
        add("blk.2.ffn_down.weight", (512, 256), GGML_TYPE_Q6_K)
        add("blk.2.nextn.eh_proj.weight", (512, 256), GGML_TYPE_Q8_0)

    def test_moe_nextn_maps_experts_separately_from_decoder(self):
        meta = {k.replace("qwen35.", "qwen35moe."): v for k, v in self.meta.items()}
        meta.pop("qwen35moe.feed_forward_length")
        meta.update({
            "general.architecture": "qwen35moe",
            "qwen35moe.expert_count": 4,
            "qwen35moe.expert_used_count": 2,
            "qwen35moe.expert_feed_forward_length": 512,
            "qwen35moe.expert_shared_feed_forward_length": 256,
        })
        tensors = {k: v for k, v in self.tensors.items() if ".ffn_" not in k}
        for role, dims in {
            "gate_inp": (256, 4), "gate_inp_shexp": (256,),
            "gate_exps": (256, 512, 4), "up_exps": (256, 512, 4), "down_exps": (512, 256, 4),
            "gate_shexp": (256, 256), "up_shexp": (256, 256), "down_shexp": (256, 256),
        }.items():
            key = f"blk.2.ffn_{role}.weight"
            info = TensorInfo(key, dims, 0 if "inp" in role else GGML_TYPE_Q4_K, self.size)
            tensors[key] = info
            self.size += (ggml_tensor_bytes(info) + 31) // 32 * 32
        result = qwen35_mtp_manifest(meta, tensors, 32)
        self.assertEqual(result["decoder_layers"], 2)
        self.assertEqual(result["routing"], {"experts": 4, "top_k": 2})
        self.assertEqual(len(result["tensors"]), 20)
        self.assertFalse(result["executable"])
        for field, value in [("expert_count", 3), ("expert_used_count", 5),
                             ("expert_shared_feed_forward_length", 512), ("expert_used_count", True)]:
            with self.assertRaises(GGUFError):
                qwen35_mtp_manifest({**meta, "qwen35moe." + field: value}, tensors, 32)
        del tensors["blk.2.ffn_down_shexp.weight"]
        with self.assertRaisesRegex(GGUFError, "missing"):
            qwen35_mtp_manifest(meta, tensors, 32)

    def gguf_fixture(self):
        def string(value):
            return struct.pack("<Q", len(value)) + value.encode()

        header = struct.pack("<4sIQQ", b"GGUF", 3, len(self.tensors), len(self.meta))
        for key, value in self.meta.items():
            header += string(key)
            header += (
                struct.pack("<II", 4, value) if isinstance(value, int) else struct.pack("<I", 8) + string(value)
            )
        for info in self.tensors.values():
            header += string(info.name) + struct.pack("<I", len(info.dims))
            header += b"".join(struct.pack("<Q", d) for d in info.dims)
            header += struct.pack("<IQ", info.ggml_type, info.offset)
        start = (len(header) + 31) // 32 * 32
        return header.ljust(start + self.size, b"\0")

    def test_plan_only_skips_auxiliary_weights_and_writes_nothing(self):
        self.meta["qwen35.context_length"] = 128
        for layer in range(2):
            for key, info in list(self.tensors.items()):
                if key.startswith("blk.2.") and "nextn" not in key:
                    name = key.replace("blk.2.", f"blk.{layer}.")
                    self.tensors[name] = TensorInfo(name, info.dims, info.ggml_type, self.size)
                    self.size += (ggml_tensor_bytes(info) + 31) // 32 * 32
        self.tensors["output_norm.weight"] = TensorInfo("output_norm.weight", (256,), 0, self.size)
        self.size += 1024
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.gguf"
            source.write_bytes(self.gguf_fixture())
            with patch.object(
                sys,
                "argv",
                [
                    "convert",
                    "--gguf",
                    str(source),
                    "--plan-only",
                    "--config-out",
                    str(Path(directory) / "config.json"),
                ],
            ):
                main()
            self.assertEqual(list(Path(directory).iterdir()), [source])
            with patch.object(
                sys,
                "argv",
                [
                    "convert",
                    "--gguf",
                    str(source),
                    "--plan-only",
                    "--output",
                    str(Path(directory) / "target.bump"),
                ],
            ):
                main()
            self.assertEqual(list(Path(directory).iterdir()), [source])

    def test_manifest_cli_binds_payload_and_rejects_truncation(self):
        payload = self.gguf_fixture()
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source.gguf", Path(directory) / "mtp.json"
            with patch.object(
                sys, "argv", ["convert", "--gguf", str(source), "--mtp-manifest-out", str(output)]
            ):
                source.write_bytes(payload[:-32])
                with self.assertRaisesRegex(GGUFError, "truncated"):
                    main()
                self.assertFalse(output.exists())
                source.write_bytes(payload)
                main()
                result = json.loads(output.read_text())
                self.assertEqual(result["source"]["sha256"], hashlib.sha256(payload).hexdigest())
                self.assertEqual(result["decoder_layers"], 2)
                self.assertFalse(result["executable"])
                self.assertEqual(result["shared"]["output"], "token_embd.weight")
                self.assertEqual(len(result["tensors"]), 15)
                row = result["tensors"]["nextn.eh_proj"]
                self.assertEqual(row["dtype"], "Q8_0")
                self.assertEqual(row["offset"] + row["bytes"], len(payload))
                with self.assertRaises(FileExistsError):
                    main()

    def test_mixed_target_precision_is_independent_of_nextn_mapping(self):
        for layer, dtype in enumerate((GGML_TYPE_Q4_K, GGML_TYPE_Q6_K)):
            name = f"blk.{layer}.attn_qkv.weight"
            self.tensors[name] = TensorInfo(name, (256, 512), dtype, 0)
        report = qwen35_mtp_manifest(self.meta, self.tensors, 0)
        self.assertEqual(report["status"], "mapped")
        self.assertEqual(report["target_recurrent_qkv_layers"], {"Q4_K": [0], "Q6_K": [1]})
        self.assertEqual(report["target_conversion_blockers"], [])
        self.assertFalse(report["executable"])

        name = "blk.1.attn_qkv.weight"
        self.tensors[name] = TensorInfo(name, (256, 512), GGML_TYPE_Q8_0, 0)
        report = qwen35_mtp_manifest(self.meta, self.tensors, 0)
        self.assertEqual(report["target_conversion_blockers"], ["mixed_recurrent_qkv_dtypes"])

    def test_ordinary_gguf_and_conflicting_declaration(self):
        del self.meta["qwen35.nextn_predict_layers"]
        self.meta["qwen35.block_count"] = 2
        base = {"token_embd.weight": self.tensors["token_embd.weight"]}
        self.assertEqual(qwen35_mtp_manifest(self.meta, base, 0)["status"], "absent")
        with self.assertRaises(GGUFError):
            qwen35_mtp_manifest(self.meta, self.tensors, 0)

    def test_reject_incomplete_or_incompatible_auxiliary_block(self):
        name = "blk.2.nextn.eh_proj.weight"
        rest = self.tensors.copy()
        original = rest.pop(name)
        for tensors in (
            rest,
            {**rest, name: TensorInfo(name, (256, 512), GGML_TYPE_Q8_0, 0)},
            {**rest, name: TensorInfo(name, original.dims, 999, 0)},
            {**self.tensors, "blk.1.nextn.eh_proj.weight": original},
            {**self.tensors, "blk.2.extra.weight": original},
        ):
            with self.assertRaises(GGUFError):
                qwen35_mtp_manifest(self.meta, tensors, 0)
        for overrides in (
            {"general.architecture": "gemma4-assistant"},
            {"split.count": 2},
            {"qwen35.nextn_predict_layers": 2},
            {"qwen35.attention.head_count": True},
        ):
            with self.assertRaises(GGUFError):
                qwen35_mtp_manifest({**self.meta, **overrides}, self.tensors, 0)


class V8Qwen35PolicyTests(unittest.TestCase):
    def test_gguf_stop_aliases_resolve_in_the_effective_vocabulary(self) -> None:
        circuit = json.loads((REPO_ROOT / "version/v8/circuits/qwen35.json").read_text())
        chat = circuit["contract"]["chat_contract"]
        words = [b"text<|endoftext|>", b"<|endoftext|>", b"<|im_start|>", b"<|im_end|>", b"<pad>"]
        offsets = [sum(len(word) + 1 for word in words[:idx]) for idx in range(len(words))]
        vocab = b"\0".join(words) + b"\0"
        source = {"eos_token_id": 3, "bos_token_id": 1, "pad_token_id": 4}
        imported = _resolve_chat_stop_ids(source, chat, offsets, vocab)
        self.assertEqual(imported["stop_token_ids"], [1, 3])
        self.assertNotIn("stop_token_ids", source)
        self.assertEqual(chat["min_response_tokens"], 0)
        with self.assertRaisesRegex(GGUFError, "ambiguous"):
            _resolve_chat_stop_ids(source, chat, [*offsets, len(vocab)], vocab + b"<|endoftext|>\0")

    def test_qwen36_gguf_block_count_excludes_mtp_from_runtime_layers(self) -> None:
        self.assertEqual(qwen35_decoder_layer_count(65, 1), 64)
        self.assertEqual(qwen35_decoder_layer_count(24, 0), 24)

    def test_qwen36_gguf_rejects_invalid_mtp_layer_count(self) -> None:
        with self.assertRaisesRegex(GGUFError, "smaller than block_count"):
            qwen35_decoder_layer_count(1, 1)

    def test_qwen36_gguf_mtp_tensors_are_scoped_after_decoder_layers(self) -> None:
        for suffix in ("eh_proj", "enorm", "hnorm", "shared_head_norm"):
            self.assertEqual(
                qwen35_mtp_source_reason(
                    f"blk.64.nextn.{suffix}.weight",
                    decoder_layers=64,
                    nextn_layers=1,
                ),
                "mtp_decoder_block_not_in_main_pass",
            )
        for suffix in (
            "attn_norm.weight",
            "post_attention_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ):
            self.assertEqual(
                qwen35_mtp_source_reason(
                    f"blk.64.{suffix}",
                    decoder_layers=64,
                    nextn_layers=1,
                ),
                "mtp_decoder_block_not_in_main_pass",
            )

    def test_qwen36_gguf_mtp_classifier_rejects_unknown_or_unscoped_tensors(self) -> None:
        for name in (
            "blk.63.nextn.eh_proj.weight",
            "blk.64.nextn.unknown.weight",
            "blk.65.nextn.eh_proj.weight",
            "blk.64.attn_q.bias",
        ):
            self.assertIsNone(
                qwen35_mtp_source_reason(
                    name,
                    decoder_layers=64,
                    nextn_layers=1,
                )
            )

    def test_recurrent_qkv_dtype_uses_normalized_layer_kinds(self) -> None:
        self.assertEqual(
            resolve_qwen35_recurrent_qkv_weight_dtype(
                ["recurrent", "full_attention", "recurrent"],
                {
                    "layer.0": {"attn_qkv": "q8_0"},
                    "layer.1": {"attn_q": "q8_0"},
                    "layer.2": {"attn_qkv": "q8_0"},
                },
            ),
            "q8_0",
        )

    def test_recurrent_qkv_dtype_accepts_uniform_q6_k(self) -> None:
        self.assertEqual(
            resolve_qwen35_recurrent_qkv_weight_dtype(
                ["recurrent", "full_attention", "recurrent"],
                {
                    "layer.0": {"attn_qkv": "q6_k"},
                    "layer.1": {"attn_q": "q4_k"},
                    "layer.2": {"attn_qkv": "q6_k"},
                },
            ),
            "q6_k",
        )

    def test_mixed_recurrent_qkv_lowering(self) -> None:
        kinds = ["recurrent", "recurrent", "full_attention"]
        circuit = REPO_ROOT / "version/v8/circuits/qwen35.json"
        for mode, prefix, types in (
            ("decode", "gemv", ("q4_k", "q6_k")),
            ("prefill", "gemm_nt", ("q6_k", "q4_k")),
        ):
            quant = {"token_emb": "q6_k", "lm_head": "q6_k"}
            for i, dtype in enumerate(types):
                roles = "attn_gate ssm_alpha ssm_beta ssm_out ffn_gate ffn_up ffn_down"
                quant[f"layer.{i}"] = dict.fromkeys(roles.split(), "q4_k")
                quant[f"layer.{i}"]["attn_qkv"] = dtype
            quant["layer.2"] = dict.fromkeys("wq wk wv wo ffn_gate ffn_up ffn_down".split(), "q4_k")
            policy = resolve_qwen35_recurrent_qkv_weight_dtype(kinds, quant)
            self.assertEqual(policy, "mixed")
            manifest = {
                "template": json.loads(circuit.read_text()), "quant_summary": quant, "num_layers": 3,
                "config": {"model_type": "qwen35", "num_layers": 3, "layer_kinds": kinds,
                           "recurrent_qkv_weight_dtype": policy},
            }
            with tempfile.TemporaryDirectory() as tmp:
                ops = build_ir1_direct(manifest, Path(tmp) / "weights_manifest.json", mode=mode)
            projections = [(o["layer"], o["kernel"]) for o in ops if o["op"] == "recurrent_qkv_proj"]
            self.assertEqual([i for i, _ in projections], [0, 1])
            for i, kernel in projections:
                self.assertTrue(kernel.startswith(f"{prefix}_{types[i]}_q8_k"), kernel)

    def test_missing_mixed_recurrent_dtype_fails(self) -> None:
        with self.assertRaisesRegex(GGUFError, "missing recurrent QKV dtype for layer 1"):
            resolve_qwen35_recurrent_qkv_weight_dtype(
                ["recurrent"] * 3,
                {"layer.0": {"attn_qkv": "q4_k"}, "layer.2": {"attn_qkv": "q6_k"}},
            )

    def test_unsupported_mixed_recurrent_qkv_dtypes_hard_fail(self) -> None:
        with self.assertRaisesRegex(GGUFError, "mixed dtypes"):
            resolve_qwen35_recurrent_qkv_weight_dtype(
                ["recurrent", "recurrent"],
                {
                    "layer.0": {"attn_qkv": "q5_k"},
                    "layer.1": {"attn_qkv": "q8_0"},
                },
            )

    def test_build_qwen35_execution_plan_makes_state_ownership_explicit(self) -> None:
        plan = build_qwen35_execution_plan(
            ["recurrent", "recurrent", "recurrent", "full_attention"]
        )
        self.assertEqual(
            plan["layer_state_policy"],
            ["recurrent_state", "recurrent_state", "recurrent_state", "kv_cache"],
        )
        self.assertEqual(plan["layer_attention_policy"], ["none", "none", "none", "full"])
        self.assertEqual(plan["layer_recurrent_policy"], ["deltanet", "deltanet", "deltanet", "none"])
        self.assertEqual(plan["layer_kv_policy"], ["none", "none", "none", "produce"])
        self.assertEqual(
            plan["layer_execution_plan"][3],
            {
                "layer": 3,
                "kind": "full_attention",
                "state_policy": "kv_cache",
                "attention_policy": "full",
                "recurrent_policy": "none",
                "kv_policy": "produce",
            },
        )

    def test_qwen35_template_declares_policy_config_keys(self) -> None:
        template_path = REPO_ROOT / "version" / "v8" / "circuits" / "qwen35.json"
        template = json.loads(template_path.read_text(encoding="utf-8"))
        contract = template["contract"]["attention_contract"]
        self.assertEqual(contract["layer_policy_config_key"], "layer_execution_plan")
        self.assertEqual(contract["state_policy_config_key"], "layer_state_policy")
        self.assertEqual(contract["attention_policy_config_key"], "layer_attention_policy")
        self.assertEqual(contract["recurrent_policy_config_key"], "layer_recurrent_policy")
        self.assertEqual(contract["kv_policy_config_key"], "layer_kv_policy")

    def test_qwen35_production_does_not_force_diagnostic_fp32_mlp_layers(self) -> None:
        template_path = REPO_ROOT / "version" / "v8" / "circuits" / "qwen35.json"
        template = json.loads(template_path.read_text(encoding="utf-8"))
        defaults = template["contract"]["runtime_defaults"]
        self.assertNotIn("mlp_gate_up_fp32_layers", defaults)

    def test_qwen35_cache_storage_is_derived_from_attention_contract(self) -> None:
        manifest = {"config": {"model": "qwen35", "decode_kv_cache_dtype": "fp32"}}
        _hydrate_manifest_template(manifest)
        self.assertEqual(manifest["config"]["decode_kv_cache_dtype"], "fp16")


if __name__ == "__main__":
    unittest.main()
