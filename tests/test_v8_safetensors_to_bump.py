from __future__ import annotations

import copy
import importlib.util
import io
import ctypes
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
CONVERTER_PATH = ROOT / "version" / "v8" / "scripts" / "convert_safetensors_to_bump_v8.py"


def _load_converter():
    spec = importlib.util.spec_from_file_location(
        "convert_safetensors_to_bump_v8_contract_test", CONVERTER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_block_scaled_fp8_experts_write_bf16_in_expert_order(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    converter = _load_converter()
    weights = torch.full((2, 130), 1.5).to(torch.float8_e4m3fn)
    scales = (torch.tensor([[0.5, 2.0]]), torch.tensor([[1.0, 4.0]]))
    source = {}
    for expert, scale in enumerate(scales):
        source[f"expert.{expert}.weight"] = weights
        source[f"expert.{expert}.scale"] = scale
    safetensors.save_file({key: value.clone() for key, value in source.items()},
                          tmp_path / "model.safetensors")
    headers = converter._load_safetensors_headers(tmp_path)
    ref = converter.TensorRef(
        "layer.0.moe_expert_gate", tuple(source), dtype="bf16",
        shape=(2, 2, 130), transform="block_scaled_e4m3fn_bf16",
    )
    expected = torch.stack([
        (weights.float() * scale.repeat_interleave(128, dim=1)[:, :130]).bfloat16()
        for scale in scales
    ])
    buffer = io.BytesIO()
    header = converter._entry_size_from_header(ref, headers, "preserve")
    assert header == ("bf16", expected.numel() * expected.element_size(), [2, 2, 130])
    assert converter._write_ref(buffer, tmp_path, headers, ref, "preserve", "qwen35") == header
    assert buffer.getvalue() == expected.view(torch.uint16).numpy().tobytes()

    headers["expert.1.scale"].shape = [2, 1]
    with pytest.raises(ValueError, match="invalid block FP8 weight or scale geometry"):
        converter._entry_size_from_header(ref, headers, "preserve")


def test_unimplemented_checkpoint_overrides_fail_before_loading_weights(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "gemma4",
        "baseten_modeling_overrides": {"readout": "slot_lm"},
    }))
    for architecture in ("auto", "gemma4"):
        result = subprocess.run(
            [
                sys.executable, str(CONVERTER_PATH), "--checkpoint", str(tmp_path),
                "--arch", architecture, "--dry-run",
                "--output", str(tmp_path / "weights.bump"),
                "--config-out", str(tmp_path / "converted.json"),
                "--manifest-out", str(tmp_path / "manifest.json"),
            ],
            capture_output=True, text=True,
        )
        assert result.returncode != 0
        assert "baseten_modeling_overrides" in result.stderr
        assert "attention and decision readout" in result.stderr
        assert not (tmp_path / "converted.json").exists()


def test_audio_runtime_policy_and_artifact_ownership_are_contract_driven() -> None:
    converter = _load_converter()
    contract = converter._safetensors_arch_contract("whisper_encoder")

    fp32_config: dict[str, object] = {}
    converter._apply_linear_weight_runtime_config(
        fp32_config, contract, "preserve"
    )
    assert fp32_config == {
        "audio_encoder_attention_reduction_policy": "ordered_fp32_packed_k",
        "audio_runtime_topology_policy": "all_allowed_cpus",
    }

    fp16_config: dict[str, object] = {}
    converter._apply_linear_weight_runtime_config(fp16_config, contract, "fp16")
    assert fp16_config == {
        "audio_encoder_attention_reduction_policy": "tiled_f16kv_online_softmax",
        "audio_runtime_topology_policy": "performance_core_smt_on_hybrid",
    }
    assert (
        converter._contract_ignored_source_tensor(
            contract, "model.decoder.layers.0.fc1.weight"
        )
        == "decoder_not_in_encoder_artifact"
    )
    assert (
        converter._contract_ignored_source_tensor(contract, "proj_out.weight")
        == "decoder_not_in_encoder_artifact"
    )


def test_contract_selection_does_not_depend_on_audio_architecture_name() -> None:
    converter = _load_converter()
    original = converter._SAFETENSORS_CK_MAP_CACHE
    try:
        converter._SAFETENSORS_CK_MAP_CACHE = {
            "version": 1,
            "architectures": {
                "future_audio_encoder": {
                    "runtime_config_by_linear_weight_dtype": {
                        "default": {"provider_policy": "reference"},
                        "fp16": {"provider_policy": "tiled"},
                    },
                    "ignored_source_tensors": [
                        {"prefix": "other_tower.", "reason": "separate_artifact"}
                    ],
                }
            },
        }
        contract = converter._safetensors_arch_contract("future_audio_encoder")
        config: dict[str, object] = {}
        converter._apply_linear_weight_runtime_config(config, contract, "fp16")
        assert config == {"provider_policy": "tiled"}
        assert (
            converter._ignored_source_tensor(
                "future_audio_encoder", "other_tower.layer.weight"
            )
            == "separate_artifact"
        )
    finally:
        converter._SAFETENSORS_CK_MAP_CACHE = original


def test_vision_numerics_profiles_are_explicit() -> None:
    converter = _load_converter()

    exact: dict[str, object] = {}
    converter._apply_vision_numerics_profile(
        exact, "cohere_compass_vision", "pytorch_exact"
    )
    assert exact == {
        "image_resize_rounding_policy": "ties_to_even",
        "vision_patch_frontend": "integrated_temporal2",
        "vision_patch_projection_reduction_policy": "pytorch_onednn_conv3d_exact",
        "vision_mrope_reduction_policy": "pytorch_mkl_exact",
        "vision_layernorm_reduction_policy": "pytorch_welford_exact",
        "vision_projection_reduction_policy": "pytorch_onednn_brgemm_exact",
        "vision_attention_reduction_policy": "pytorch_amx_exact",
        "vision_projector_activation_reduction_policy": "pytorch_sleef_exact",
    }

    native: dict[str, object] = {}
    converter._apply_vision_numerics_profile(
        native, "cohere_compass_vision", "native"
    )
    assert native == {
        "image_resize_rounding_policy": "ties_to_even",
        "vision_patch_frontend": "integrated_temporal2",
        "vision_patch_projection_reduction_policy": "native_pair_dot",
        "vision_mrope_reduction_policy": "portable_fp32_reference",
        "vision_layernorm_reduction_policy": "pytorch_welford_exact",
        "vision_projection_reduction_policy": "native_pair_dot",
        "vision_attention_reduction_policy": "portable_tiled_sdpa",
        "vision_projector_activation_reduction_policy": "portable_libm_erf",
    }

    with pytest.raises(SystemExit, match="only valid for a vision encoder"):
        converter._apply_vision_numerics_profile({}, "qwen3", "native")


def _require_torch_safetensors() -> tuple[object, object]:
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    return torch, st


def _qwen4_exp_tiny_config() -> dict[str, object]:
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hc_count": 4,
            "hc_lowrank": 320,
            "num_experts": 8,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 256,
            "shared_expert_intermediate_size": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "ngram_size": 3,
            "ngram_vocab_size_base": 2048,
            "heads_per_ngram": 8,
            "ple_embed_dim": 256,
            "ple_conv_kernel_size": 4,
            "split_ngram_parts": 2,
            "ple_layer_ids": [2],
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            },
            "full_attention_interval": 4,
            "norm_topk_prob": True,
            "mtp_num_hidden_layers": 1,
            "vocab_size": 248320,
            "eos_token_id": 248044,
            "max_position_embeddings": 262144,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "qwen_sparse_attention",
            ],
        },
    }


def _qwen4_exp_tiny_headers(converter) -> dict[str, object]:
    names = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "lm_head.weight",
        "model.visual.patch_embed.proj.weight",
    }
    layer_types = [
        "linear_attention", "linear_attention", "linear_attention", "qwen_sparse_attention"
    ]
    for layer, layer_type in enumerate(layer_types):
        pfx = f"model.language_model.layers.{layer}"
        for stage in ("attn", "mlp"):
            hp = f"{pfx}.{stage}_hyper_connection"
            names.update({
                f"{hp}.hc_norm.weight",
                f"{hp}.input_mix_weight_down.weight",
                f"{hp}.input_mix_weight_up.weight",
                f"{hp}.block_inject_weight.weight",
            })
        mlp = f"{pfx}.mlp"
        names.update({
            f"{mlp}.gate.weight",
            f"{mlp}.experts.gate_up_proj",
            f"{mlp}.experts.down_proj",
            f"{mlp}.shared_expert.gate_proj.weight",
            f"{mlp}.shared_expert.up_proj.weight",
            f"{mlp}.shared_expert.down_proj.weight",
            f"{mlp}.shared_expert_gate.weight",
        })
        if layer_type == "linear_attention":
            attn = f"{pfx}.linear_attn"
            names.update({
                f"{attn}.in_proj_qkv.weight", f"{attn}.in_proj_z.weight",
                f"{attn}.in_proj_a.weight", f"{attn}.in_proj_b.weight",
                f"{attn}.conv1d.weight", f"{attn}.dt_bias", f"{attn}.A_log",
                f"{attn}.norm.weight", f"{attn}.out_proj.weight",
            })
        else:
            attn = f"{pfx}.self_attn"
            names.update({
                f"{attn}.q_proj.weight", f"{attn}.k_proj.weight",
                f"{attn}.v_proj.weight", f"{attn}.o_proj.weight",
                f"{attn}.q_norm.weight", f"{attn}.k_norm.weight",
                f"{attn}.indexer.index_qk_proj.weight",
                f"{attn}.indexer.q_layernorm.weight",
                f"{attn}.indexer.k_layernorm.weight",
            })
    ple = "model.language_model.layers.1.ple"
    names.update({
        f"{ple}.key_proj.weight", f"{ple}.value_proj.weight",
        f"{ple}.conv1d.weight", f"{ple}.norm_key.weight",
        f"{ple}.norm_query.weight", f"{ple}.norm_conv.weight",
        f"{ple}.ple_embedding.layer_multipliers",
        f"{ple}.ple_embedding.ngram_heads_offsets",
        f"{ple}.ple_embedding.ngram_heads_vocab_sizes",
        f"{ple}.ple_embedding.ngram_embedding.shard_0.weight",
        f"{ple}.ple_embedding.ngram_embedding.shard_1.weight",
    })
    return {
        name: converter.HeaderTensor(
            name=name,
            dtype="I64" if name.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")) else "BF16",
            shape=[2, 16] if ".ngram_embedding.shard_" in name else [1],
            shard=Path("model.safetensors"),
        )
        for name in names
    }


def test_qwen4_exp_import_contract_preserves_flash_next_topology(
    tmp_path: Path, monkeypatch
) -> None:
    converter = _load_converter()
    hf = _qwen4_exp_tiny_config()
    assert converter._infer_arch(hf) == "qwen4_exp"

    architecture = converter._qwen4_exp_architecture_metadata(hf)
    assert architecture["layer_kinds"] == [
        "recurrent", "recurrent", "recurrent", "sparse_attention"
    ]
    assert architecture["ple_layer_ids"] == [2]
    assert architecture["ple_owner_layers"] == [1]
    assert architecture["rotary_dim"] == 64
    assert architecture["mrope_sections"] == [11, 11, 10, 0]

    headers = _qwen4_exp_tiny_headers(converter)
    refs = converter._qwen4_exp_text_refs(hf, headers)
    by_name = {ref.ck_name: ref for ref in refs}
    assert "layer.3.index_qk" in by_name
    assert "layer.1.ple_ngram_embedding" in by_name
    assert by_name["layer.1.ple_ngram_embedding"].shape == (4, 16)
    assert len(by_name["layer.1.ple_ngram_embedding"].source_names) == 2
    assert by_name["layer.1.ple_layer_multipliers"].dtype == "i64"
    assert converter._ref_transform("qwen4_exp", by_name["layer.3.attn_q_norm"]) == "qwen4_exp_norm_plus_one"
    for name in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
        assert converter._ref_transform("qwen4_exp", by_name[f"layer.1.{name}"]) == (
            "qwen4_exp_norm_plus_one"
        )
    assert converter._ref_transform("qwen4_exp", by_name["layer.0.ssm_norm"]) is None

    audit = converter._build_source_audit("qwen4_exp", headers, refs)
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert audit["ignored_source_tensors"] == [{
        "source": "model.visual.patch_embed.proj.weight",
        "reason": "vision_tower_not_in_text_artifact",
    }]

    checkpoint = tmp_path / "qwen4_exp"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(hf), encoding="utf-8")
    monkeypatch.setattr(converter, "_load_safetensors_headers", lambda _: headers)
    config = converter._build_config(checkpoint, "qwen4_exp", None)
    assert config["model"] == "qwen4_exp"
    assert config["layer_attention_policy"] == ["none", "none", "none", "qsa_sparse"]
    assert config["circuit_layer_kinds"] == [
        "recurrent", "recurrent_ple", "recurrent", "sparse_attention"
    ]
    assert config["n_routed_experts"] == 8
    assert config["experts_per_tok"] == 4
    assert config["recurrent_qkv_weight_dtype"] == "bf16"
    assert config["ple_eos_token_id"] == 248044
    assert config["layer_execution_plan"][1]["ple"] is True
    assert config["layer_execution_plan"][2]["ple"] is False




def _write_tiny_bpe_tokenizer(checkpoint: Path, vocab_size: int) -> None:
    vocab: dict[str, int] = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "Hello": 3,
        "world": 4,
        "!": 5,
        "Ġtest": 6,
        "Ġcode": 7,
        "Helloworld": 8,
        "ĠtestĠcode": 9,
    }
    for idx in range(len(vocab), vocab_size):
        vocab[f"<tok_{idx}>"] = idx

    (checkpoint / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "model": {
                    "type": "BPE",
                    "unk_token": "<unk>",
                    "vocab": vocab,
                    "merges": ["Hello world", "Ġtest Ġcode"],
                },
                "added_tokens": [
                    {"id": 0, "content": "<unk>"},
                    {"id": 1, "content": "<s>"},
                    {"id": 2, "content": "</s>"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (checkpoint / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": {"content": "<s>"},
                "eos_token": {"content": "</s>"},
                "unk_token": {"content": "<unk>"},
                "add_bos_token": True,
                "add_eos_token": False,
                "added_tokens_decoder": {
                    "0": {"content": "<unk>"},
                    "1": {"content": "<s>"},
                    "2": {"content": "</s>"},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )


def test_tokenizer_contract_preserves_unicode_isolated_split_profile(tmp_path: Path) -> None:
    converter = _load_converter()
    checkpoint = tmp_path / "tokenizer_profile"
    checkpoint.mkdir()
    _write_tiny_bpe_tokenizer(checkpoint, vocab_size=32)
    path = checkpoint / "tokenizer.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["pre_tokenizer"] = {
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {"Regex": r"\d{1,3}(?=(?:\d{3})*\b)"},
                "behavior": "Isolated",
                "invert": False,
            },
            {
                "type": "Split",
                "pattern": {
                    "Regex": r"[^\r\n\p{L}\p{N}]?[\p{Lu}]*[\p{Ll}]+|\p{N}{1,3}"
                },
                "behavior": "Isolated",
                "invert": False,
            },
            {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": True,
                "use_regex": False,
            },
        ],
    }
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8")

    payloads, contract, _special = converter._tokenizer_payloads_from_json(
        checkpoint, 32
    )
    assert payloads
    assert contract is not None
    assert contract["tokenizer_type"] == "bpe"
    assert contract["pretokenizer"] == "unicode_split_isolated"


def test_tokenizer_contract_preserves_four_stage_unicode_split_profile(tmp_path: Path) -> None:
    converter = _load_converter()
    checkpoint = tmp_path / "four_stage_tokenizer"
    checkpoint.mkdir()
    _write_tiny_bpe_tokenizer(checkpoint, vocab_size=32)
    path = checkpoint / "tokenizer.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    unicode_words = (
        r'''[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+'''
        r'''|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+'''
        r'''| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+'''
    ).replace(r"\r", "\r").replace(r"\n", "\n")
    doc["pre_tokenizer"] = {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": r"\p{N}{1,3}"},
             "behavior": "Isolated", "invert": False},
            {"type": "Split", "pattern": {"Regex": r"[一-龥぀-ゟ゠-ヿ]+"},
             "behavior": "Isolated", "invert": False},
            {"type": "Split", "pattern": {"Regex": unicode_words},
             "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False,
             "trim_offsets": True, "use_regex": False},
        ],
    }
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    payloads, contract, _special = converter._tokenizer_payloads_from_json(checkpoint, 32)
    assert payloads
    assert contract["pretokenizer"] == "unicode_split_isolated"

    altered = json.loads(path.read_text(encoding="utf-8"))
    altered["pre_tokenizer"]["pretokenizers"][3]["use_regex"] = True
    path.write_text(json.dumps(altered) + "\n", encoding="utf-8")
    assert converter.inspect_tokenizer_json(str(path))["pretokenizer"] is None

    altered = json.loads(json.dumps(doc))
    altered["pre_tokenizer"]["pretokenizers"][2]["pattern"]["Regex"] += "x"
    path.write_text(json.dumps(altered) + "\n", encoding="utf-8")
    assert converter.inspect_tokenizer_json(str(path))["pretokenizer"] is None


def test_safetensors_import_preserves_publisher_special_token_types(tmp_path: Path) -> None:
    converter = _load_converter()
    checkpoint = tmp_path / "typed_tokens"
    checkpoint.mkdir()
    _write_tiny_bpe_tokenizer(checkpoint, vocab_size=32)
    path = checkpoint / "tokenizer.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["added_tokens"].append({"id": 31, "content": "<tok_31>", "special": True})
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    payloads, contract, _special = converter._tokenizer_payloads_from_json(checkpoint, 32)
    by_name = {name: data for name, _dtype, data, _shape, _source in payloads}
    assert contract["tokenizer_type"] == "bpe"
    assert len(by_name["vocab_types"]) == 32
    assert by_name["vocab_types"][31] == 4
    assert by_name["vocab_types"][1] == 4  # BOS from tokenizer_config.json
    assert by_name["vocab_types"][2] == 4  # EOS from tokenizer_config.json
    assert by_name["vocab_types"][3] == 1  # ordinary token


def test_safetensors_import_resolves_stop_ids_without_added_tokens_decoder(tmp_path: Path) -> None:
    converter = _load_converter()
    checkpoint = tmp_path / "publisher_stops"
    checkpoint.mkdir()
    _write_tiny_bpe_tokenizer(checkpoint, vocab_size=32)
    config_path = checkpoint / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    del config["added_tokens_decoder"]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    (checkpoint / "config.json").write_text(
        json.dumps({"bos_token_id": 1, "eos_token_id": 2}), encoding="utf-8"
    )
    (checkpoint / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [2, 31]}), encoding="utf-8"
    )

    _payloads, _contract, special = converter._tokenizer_payloads_from_json(checkpoint, 32)
    assert special["bos_token_id"] == 1
    assert special["eos_token_id"] == 2
    assert special["stop_token_ids"] == [2, 31]

    (checkpoint / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [31, 2]}), encoding="utf-8"
    )
    _payloads, _contract, special = converter._tokenizer_payloads_from_json(checkpoint, 32)
    assert special["eos_token_id"] == 2
    assert special["stop_token_ids"] == [31, 2]

    for invalid_id in (32, 0x80000000, 0x100000001):
        (checkpoint / "generation_config.json").write_text(
            json.dumps({"eos_token_id": [invalid_id, 2]}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="invalid eos_token_id token ID"):
            converter._tokenizer_payloads_from_json(checkpoint, 32)

    (checkpoint / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [0, 31]}), encoding="utf-8"
    )
    _payloads, _contract, special = converter._tokenizer_payloads_from_json(checkpoint, 32)
    assert special["eos_token_id"] == 2
    assert special["stop_token_ids"] == [0, 31]

    (checkpoint / "generation_config.json").unlink()
    (checkpoint / "config.json").write_text(
        json.dumps({"bos_token_id": 1, "eos_token_id": [31, 2]}), encoding="utf-8"
    )
    _payloads, _contract, special = converter._tokenizer_payloads_from_json(checkpoint, 32)
    assert special["eos_token_id"] == 2
    assert special["stop_token_ids"] == [31, 2]

    config["eos_token_id"] = 3
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="EOS ID conflicts"):
        converter._tokenizer_payloads_from_json(checkpoint, 32)


def test_instella_style_zero_bos_and_one_eos_are_preserved(tmp_path: Path) -> None:
    converter = _load_converter()
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"<bos>": 0, "<eos>": 1}},
        "added_tokens": [
            {"id": 0, "content": "<bos>"},
            {"id": 1, "content": "<eos>"},
        ],
    }), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": {"content": "<bos>"},
        "eos_token": {"content": "<eos>"},
        "pad_token": {"content": "<eos>"},
    }), encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps({"bos_token_id": 0, "eos_token_id": 1}), encoding="utf-8"
    )
    special = converter._special_tokens_from_tokenizer_config(tmp_path, "bpe")
    assert special["bos_token_id"] == 0
    assert special["eos_token_id"] == 1
    assert special["pad_token_id"] == 1
    assert special["stop_token_ids"] == [1]


def test_fast_bytelevel_postprocessor_overrides_stale_bos_flag(tmp_path: Path) -> None:
    converter = _load_converter()
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"<bos>": 0, "hello": 1}},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": False},
    }), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>", "add_bos_token": True,
    }), encoding="utf-8")
    special = converter._special_tokens_from_tokenizer_config(tmp_path, "bpe")
    assert special["bos_token_id"] == 0
    assert special["add_bos_token"] is False


def test_non_special_added_token_is_still_exact_matched(tmp_path: Path) -> None:
    converter = _load_converter()
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {"a": 0, "<|User|>": 1}, "merges": []},
        "added_tokens": [{"id": 1, "content": "<|User|>", "special": False}],
    }), encoding="utf-8")
    offsets, strings, _merges, _scores, types = converter.load_tokenizer_json(
        str(tmp_path / "tokenizer.json"), 2
    )
    assert strings[offsets[1]:].startswith(b"<|User|>\0")
    assert types == [1, 4]


@pytest.mark.parametrize("source", ["added_tokens", "added_tokens_decoder"])
@pytest.mark.parametrize("property,value", [
    ("single_word", True), ("lstrip", True), ("rstrip", True),
])
def test_unsupported_added_token_matching_fails_conversion(
    tmp_path: Path, source: str, property: str, value: bool
) -> None:
    converter = _load_converter()
    row = {"id": 4, "content": "cat", "special": False, property: value}
    doc = {"model": {"type": "BPE", "vocab": {
        "c": 0, "a": 1, "t": 2, "s": 3, "cat": 4,
    }, "merges": []}, "added_tokens": [row] if source == "added_tokens" else []}
    (tmp_path / "tokenizer.json").write_text(json.dumps(doc), encoding="utf-8")
    if source == "added_tokens_decoder":
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"added_tokens_decoder": {"4": row}}), encoding="utf-8"
        )
    with pytest.raises(converter.load_tokenizer_json.__globals__["GGUFError"], match=property):
        converter.load_tokenizer_json(str(tmp_path / "tokenizer.json"), 5)


@pytest.mark.parametrize("source", ["added_tokens", "added_tokens_decoder"])
def test_normalized_added_token_with_normalizer_fails_conversion(
    tmp_path: Path, source: str
) -> None:
    converter = _load_converter()
    row = {"id": 1, "content": "é", "normalized": True, "special": False}
    doc = {"model": {"type": "BPE", "vocab": {"e": 0, "é": 1}, "merges": []},
           "normalizer": {"type": "NFC"},
           "added_tokens": [row] if source == "added_tokens" else []}
    (tmp_path / "tokenizer.json").write_text(json.dumps(doc), encoding="utf-8")
    if source == "added_tokens_decoder":
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"added_tokens_decoder": {"1": row}}), encoding="utf-8"
        )
    with pytest.raises(converter.load_tokenizer_json.__globals__["GGUFError"], match="normalization"):
        converter.load_tokenizer_json(str(tmp_path / "tokenizer.json"), 2)


@pytest.mark.parametrize("source", ["added_tokens", "added_tokens_decoder"])
def test_normalized_added_token_with_empty_normalizer_is_exact(
    tmp_path: Path, source: str
) -> None:
    converter = _load_converter()
    row = {"id": 1, "content": "é", "normalized": True, "special": False}
    doc = {"model": {"type": "BPE", "vocab": {"e": 0, "é": 1}, "merges": []},
           "normalizer": {"type": "Sequence", "normalizers": []},
           "added_tokens": [row] if source == "added_tokens" else []}
    (tmp_path / "tokenizer.json").write_text(json.dumps(doc), encoding="utf-8")
    if source == "added_tokens_decoder":
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"added_tokens_decoder": {"1": row}}), encoding="utf-8"
        )
    _offsets, _strings, _merges, _scores, types = converter.load_tokenizer_json(
        str(tmp_path / "tokenizer.json"), 2
    )
    assert types == [1, 4]


def test_imported_raw_added_tokens_match_native_and_publisher(tmp_path: Path) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    converter = _load_converter()
    vocabulary = {token: i for i, token in enumerate(
        ["<unk>", "c", "a", "t", "s", " ", "x", "<|User|>",
         "<|UserA|>", "<|Uśer|>"])}
    publisher = tokenizers.Tokenizer(tokenizers.models.BPE(
        vocab=vocabulary, merges=[], unk_token="<unk>"))
    for marker in ("<|User|>", "<|UserA|>", "<|Uśer|>"):
        publisher.add_tokens([tokenizers.AddedToken(
            marker, single_word=False, lstrip=False, rstrip=False,
            normalized=False, special=False)])
    tokenizer_path = tmp_path / "tokenizer.json"
    publisher.save(str(tokenizer_path))
    offsets, strings, merges, _scores, types = converter.load_tokenizer_json(
        str(tokenizer_path), len(vocabulary))
    assert merges == []
    assert types[7:] == [4, 4, 4]

    library = ROOT / "build" / "libckernel_tokenizer.so"
    subprocess.run(["make", str(library.relative_to(ROOT))], cwd=ROOT,
                   check=True, capture_output=True)
    native = ctypes.CDLL(str(library))
    native.ck_true_bpe_create.restype = ctypes.c_void_p
    native.ck_true_bpe_free.argtypes = [ctypes.c_void_p]
    native.ck_true_bpe_load_binary.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    native.ck_true_bpe_register_token_types.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    native.ck_true_bpe_encode.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int]

    class Config(ctypes.Structure):
        _fields_ = [("add_bos", ctypes.c_bool), ("add_eos", ctypes.c_bool),
                    ("byte_fallback", ctypes.c_bool), ("space_prefix_style", ctypes.c_int),
                    ("pretokenizer", ctypes.c_int)]

    native.ck_true_bpe_set_config.argtypes = [ctypes.c_void_p, ctypes.POINTER(Config)]
    handle = native.ck_true_bpe_create()
    assert handle
    try:
        native.ck_true_bpe_set_config(handle, ctypes.byref(Config(
            False, False, False, 3, 0)))
        offs = (ctypes.c_int32 * len(offsets))(*offsets)
        kinds = (ctypes.c_uint8 * len(types))(*types)
        assert native.ck_true_bpe_load_binary(handle, len(offsets), offs,
                                              strings, 0, None) == 0
        assert native.ck_true_bpe_register_token_types(handle, kinds, len(types)) == 0
        for prompt in ("<|User|>", "cat", "cats", "x<|User|> cat",
                       "<|UserA|><|User|>", " <|Uśer|> "):
            encoded = prompt.encode("utf-8")
            ids = (ctypes.c_int32 * 64)()
            count = native.ck_true_bpe_encode(handle, encoded, len(encoded), ids, 64)
            assert count >= 0
            assert list(ids[:count]) == publisher.encode(prompt).ids
    finally:
        native.ck_true_bpe_free(handle)


def test_muse_style_message_boundary_is_not_a_stop(tmp_path: Path) -> None:
    converter = _load_converter()
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {
            "<|end_of_text|>": 200001,
            "<|eom|>": 200007,
            "<|eot|>": 200008,
        }},
        "added_tokens": [],
    }), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|eot|>"}), encoding="utf-8"
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [200001, 200008]}), encoding="utf-8"
    )
    special = converter._special_tokens_from_tokenizer_config(tmp_path, "bpe")
    assert special["eos_token_id"] == 200008
    assert special["stop_token_ids"] == [200001, 200008]
    assert 200007 not in special["stop_token_ids"]

def test_qwen3_safetensors_to_bump_smoke(tmp_path: Path) -> None:
    torch, st = _require_torch_safetensors()
    checkpoint = tmp_path / "qwen3"
    out = tmp_path / "out"
    checkpoint.mkdir()
    out.mkdir()

    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 1,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "vocab_size": 32,
                "max_position_embeddings": 64,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_tiny_bpe_tokenizer(checkpoint, vocab_size=32)

    tensors = {
        "model.embed_tokens.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(8, dtype=torch.float32),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(8, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_norm.weight": torch.ones(4, dtype=torch.float32),
        "model.layers.0.self_attn.k_norm.weight": torch.ones(4, dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(8, 16, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(8, dtype=torch.float32),
        "lm_head.weight": torch.randn(32, 8, dtype=torch.bfloat16),
    }
    st.save_file(tensors, checkpoint / "model.safetensors")

    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "auto",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    names = [entry["name"] for entry in manifest["entries"]]
    assert manifest["model"] == "qwen3"
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert names[0] == "token_emb"
    assert "layer.0.q_norm" in names
    assert "layer.0.k_norm" in names
    assert "output.weight" in names
    assert {"vocab_offsets", "vocab_strings", "vocab_merges"}.issubset(set(names))
    assert names[-4:] == ["vocab_offsets", "vocab_strings", "vocab_merges", "vocab_types"]
    entries = {entry["name"]: entry for entry in manifest["entries"]}
    assert entries["vocab_offsets"]["dtype"] == "i32"
    assert entries["vocab_strings"]["dtype"] == "u8"
    assert entries["vocab_merges"]["dtype"] == "i32"
    assert entries["vocab_offsets"]["shape"] == [32]
    assert entries["vocab_strings"]["size"] > 0
    assert entries["vocab_merges"]["shape"] == [6]
    assert entries["vocab_merges"]["size"] == 24
    assert manifest["tokenizer_contract"]["tokenizer_type"] == "bpe"
    assert "pretokenizer" not in manifest["tokenizer_contract"]
    assert manifest["config"]["tokenizer_contract"]["tokenizer_type"] == "bpe"
    assert manifest["special_tokens"]["bos_token"] == "<s>"
    assert manifest["special_tokens"]["bos_token_id"] == 1
    assert manifest["special_tokens"]["eos_token"] == "</s>"
    assert manifest["special_tokens"]["eos_token_id"] == 2
    assert manifest["special_tokens"]["unk_token"] == "<unk>"
    assert manifest["special_tokens"]["unk_token_id"] == 0
    assert manifest["template"]["flags"]["tokenizer"] == "bpe"
    assert manifest["template"]["contract"]["tokenizer_contract"]["tokenizer_type"] == "bpe"
    assert (out / "weights.bump").stat().st_size > 0


def test_whisper_encoder_safetensors_maps_and_generates_call_ir(tmp_path: Path) -> None:
    torch, st = _require_torch_safetensors()
    checkpoint = tmp_path / "whisper_tiny"
    out = tmp_path / "out_whisper_tiny"
    checkpoint.mkdir()
    out.mkdir()

    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["WhisperForConditionalGeneration"],
                "model_type": "whisper",
                "d_model": 8,
                "encoder_layers": 1,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 16,
                "max_source_positions": 4,
                "num_mel_bins": 4,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    tensors = {
        "model.encoder.conv1.weight": torch.randn(8, 4, 3),
        "model.encoder.conv1.bias": torch.randn(8),
        "model.encoder.conv2.weight": torch.randn(8, 8, 3),
        "model.encoder.conv2.bias": torch.randn(8),
        "model.encoder.embed_positions.weight": torch.randn(4, 8),
        "model.encoder.layers.0.self_attn_layer_norm.weight": torch.randn(8),
        "model.encoder.layers.0.self_attn_layer_norm.bias": torch.randn(8),
        "model.encoder.layers.0.final_layer_norm.weight": torch.randn(8),
        "model.encoder.layers.0.final_layer_norm.bias": torch.randn(8),
        "model.encoder.layers.0.self_attn.q_proj.weight": torch.randn(8, 8),
        "model.encoder.layers.0.self_attn.q_proj.bias": torch.randn(8),
        "model.encoder.layers.0.self_attn.k_proj.weight": torch.randn(8, 8),
        "model.encoder.layers.0.self_attn.v_proj.weight": torch.randn(8, 8),
        "model.encoder.layers.0.self_attn.v_proj.bias": torch.randn(8),
        "model.encoder.layers.0.self_attn.out_proj.weight": torch.randn(8, 8),
        "model.encoder.layers.0.self_attn.out_proj.bias": torch.randn(8),
        "model.encoder.layers.0.fc1.weight": torch.randn(16, 8),
        "model.encoder.layers.0.fc1.bias": torch.randn(16),
        "model.encoder.layers.0.fc2.weight": torch.randn(8, 16),
        "model.encoder.layers.0.fc2.bias": torch.randn(8),
        "model.encoder.layer_norm.weight": torch.randn(8),
        "model.encoder.layer_norm.bias": torch.randn(8),
        # A complete Whisper checkpoint contains decoder tensors. The
        # encoder artifact must classify them explicitly instead of silently
        # accepting or accidentally binding them.
        "model.decoder.embed_tokens.weight": torch.randn(32, 8),
        "proj_out.weight": torch.randn(32, 8),
    }
    st.save_file(tensors, checkpoint / "model.safetensors")

    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "auto",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in manifest["entries"]}
    assert manifest["model"] == "whisper_encoder"
    assert manifest["template"]["name"] == "audio_transformer_encoder"
    assert manifest["config"]["artifact_scope"] == "encoder_only"
    assert manifest["config"]["audio_feature_channels"] == 4
    assert manifest["config"]["audio_feature_frames"] == 8
    assert manifest["config"]["audio_conv1_elements"] == 64
    assert manifest["config"]["audio_conv2_output_frames"] == 4
    assert manifest["config"]["audio_conv2_elements"] == 32
    assert manifest["config"]["head_dim"] == 4
    assert manifest["config"]["attention_scale"] == 0.5
    assert manifest["tokenizer_contract"] is None
    assert not any(name.startswith("vocab_") for name in entries)
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert audit["synthetic_entries"] == ["layer.0.bk"]
    assert entries["layer.0.bk"]["source_name"] == "synthetic:zeros_fp32"
    assert entries["layer.0.bk"]["shape"] == [8]
    assert entries["layer.0.bk"]["dtype"] == "fp32"
    assert all(entry["file_offset"] % 64 == 0 for entry in manifest["entries"])
    ignored = {
        row["source"]: row["reason"] for row in audit["ignored_source_tensors"]
    }
    assert ignored == {
        "model.decoder.embed_tokens.weight": "decoder_not_in_encoder_artifact",
        "proj_out.weight": "decoder_not_in_encoder_artifact",
    }
    assert (out / "weights.bump").stat().st_size > 0

    build_ir = Path("version/v8/scripts/build_ir_v8.py")
    lowered = out / "lowered_encoder.json"
    call = out / "call_encoder.json"
    subprocess.run(
        [
            sys.executable,
            str(build_ir),
            "--manifest",
            str(out / "weights_manifest.json"),
            "--mode",
            "prefill",
            "--output",
            str(out / "ir1_encoder.json"),
            "--layout-output",
            str(out / "layout_encoder.json"),
            "--lowered-output",
            str(lowered),
            "--call-output",
            str(call),
            "--context-len",
            "4",
        ],
        check=True,
    )
    call_ops = json.loads(call.read_text(encoding="utf-8"))["operations"]
    assert not [op for op in call_ops if op.get("errors")]
    functions = {op["op"]: op["function"] for op in call_ops}
    assert functions["audio_wav_decode"] == "audio_wav_decode_memory_pcm16_mono_window_f32"
    assert functions["audio_resample"] == "audio_resample_windowed_sinc_f32"
    assert functions["audio_pad_or_truncate"] == "audio_pad_or_truncate_f32"
    assert functions["audio_stft_tables"] == "audio_stft_precompute_tables_f32"
    assert functions["audio_stft"] == "audio_stft_power_fft400_f32"
    assert functions["audio_mel_filters"] == "audio_whisper_mel_filters_slaney_f32"
    assert (
        functions["audio_log_mel"]
        == "audio_whisper_log_mel_from_power_reference_f32"
    )
    assert (
        functions["audio_feature_window"]
        == "audio_whisper_log_mel_window_wav_pcm16_f32"
    )
    assert functions["audio_conv1d_stem_1"] == "audio_conv1d_channel_major_f32"
    assert functions["audio_conv1d_stem_2"] == "audio_conv1d_channel_major_f32"
    assert functions["layout_channel_to_token"] == "audio_transpose_channel_to_token_f32"
    assert (
        functions["attn"]
        == "attention_forward_query_key_head_major_f32_packed_k"
    )
    attn_op = next(op for op in call_ops if op["op"] == "attn")
    attn_args = {arg["name"]: arg["expr"] for arg in attn_op["args"]}
    assert attn_args["score_scratch"] != attn_args["key_transpose_scratch"]
    layout_doc = json.loads(
        (out / "layout_encoder.json").read_text(encoding="utf-8")
    )
    assert layout_doc["memory"]["arena"]["activations_base"] % 64 == 0
    assert all(
        row["abs_offset"] % 64 == 0
        for row in layout_doc["memory"]["activations"]["buffers"]
        if row["dtype"] in {"fp32", "bf16", "fp16"}
    )

    generated_c = out / "whisper_encoder_v8.c"
    subprocess.run(
        [
            sys.executable,
            "version/v8/scripts/codegen_v8.py",
            "--ir",
            str(call),
            "--layout",
            str(out / "layout_encoder.json"),
            "--output",
            str(generated_c),
            "--strict-contracts",
        ],
        check=True,
    )
    generated = generated_c.read_text(encoding="utf-8")
    assert "audio_conv1d_channel_major_f32" in generated
    assert "attention_forward_query_key_head_major_f32" in generated
    assert "CK_EXPORT int ck_model_run_encoder(void)" in generated
    assert "CK_EXPORT int ck_model_run_audio_wav(" in generated
    assert "audio_wav_decode_memory_pcm16_mono_window_f32(" in generated
    assert "CK_EXPORT int ck_model_run_audio_wav_window(" in generated
    assert "CK_EXPORT int ck_model_prepare_audio_wav_window(" in generated
    assert "audio_resample_windowed_sinc_f32(" in generated
    assert "audio_pad_or_truncate_f32(" in generated
    assert "audio_stft_precompute_tables_f32(" in generated
    assert "audio_stft_power_fft400_f32(" in generated
    assert "audio_whisper_mel_filters_slaney_f32(" in generated
    assert "audio_whisper_log_mel_from_power_reference_f32(" in generated
    assert "audio_whisper_log_mel_window_wav_pcm16_f32(" in generated
    subprocess.run(
        [
            "cc",
            "-fsyntax-only",
            "-fopenmp",
            "-Iinclude",
            "-Iversion/v8/src",
            str(generated_c),
        ],
        check=True,
    )

    fp16_out = tmp_path / "out_whisper_encoder_fp16"
    fp16_out.mkdir()
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(fp16_out / "weights.bump"),
            "--config-out",
            str(fp16_out / "config.json"),
            "--manifest-out",
            str(fp16_out / "weights_manifest.json"),
            "--arch",
            "whisper_encoder",
            "--linear-weight-dtype",
            "fp16",
            "--dry-run",
        ],
        check=True,
    )
    fp16_manifest = json.loads(
        (fp16_out / "weights_manifest.json").read_text(encoding="utf-8")
    )
    assert (
        fp16_manifest["config"]["audio_encoder_attention_reduction_policy"]
        == "tiled_f16kv_online_softmax"
    )
    assert (
        fp16_manifest["config"]["audio_runtime_topology_policy"]
        == "performance_core_smt_on_hybrid"
    )
    fp16_entries = fp16_manifest["entries"]
    projection_entries = [
        entry for entry in fp16_entries if entry.get("role") == "linear_weight"
    ]
    assert len(projection_entries) == 6
    assert {entry["dtype"] for entry in projection_entries} == {"fp16"}
    assert {
        entry["dtype"]
        for entry in fp16_entries
        if entry.get("role") != "linear_weight"
    } == {"fp32"}
    fp16_call = fp16_out / "call_encoder.json"
    subprocess.run(
        [
            sys.executable,
            str(build_ir),
            "--manifest",
            str(fp16_out / "weights_manifest.json"),
            "--mode",
            "prefill",
            "--output",
            str(fp16_out / "ir1_encoder.json"),
            "--layout-output",
            str(fp16_out / "layout_encoder.json"),
            "--lowered-output",
            str(fp16_out / "lowered_encoder.json"),
            "--call-output",
            str(fp16_call),
            "--context-len",
            "4",
        ],
        check=True,
    )
    fp16_ops = json.loads(fp16_call.read_text(encoding="utf-8"))["operations"]
    projection_ops = {
        "q_proj", "k_proj", "v_proj", "out_proj", "mlp_up", "mlp_down"
    }
    assert {
        op["function"] for op in fp16_ops if op["op"] in projection_ops
    } == {"gemm_nt_f16"}
    assert {
        op["function"] for op in fp16_ops if op["op"] == "attn"
    } == {"attention_forward_query_key_head_major_tiled_f16kv_fp32"}

    fp16_real_out = tmp_path / "out_whisper_encoder_fp16_real"
    fp16_real_out.mkdir()
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(fp16_real_out / "weights.bump"),
            "--config-out",
            str(fp16_real_out / "config.json"),
            "--manifest-out",
            str(fp16_real_out / "weights_manifest.json"),
            "--arch",
            "whisper_encoder",
            "--linear-weight-dtype",
            "fp16",
        ],
        check=True,
    )
    fp16_real_manifest = json.loads(
        (fp16_real_out / "weights_manifest.json").read_text(encoding="utf-8")
    )
    wq_entry = next(
        entry for entry in fp16_real_manifest["entries"]
        if entry["name"] == "layer.0.wq"
    )
    assert wq_entry["dtype"] == "fp16"
    assert wq_entry["role"] == "linear_weight"
    assert wq_entry["size"] == 2 * math.prod(wq_entry["shape"])
    with (fp16_real_out / "weights.bump").open("rb") as weights_file:
        weights_file.seek(wq_entry["file_offset"])
        payload = weights_file.read(wq_entry["size"])
    expected = tensors["model.encoder.layers.0.self_attn.q_proj.weight"]
    actual = np.frombuffer(payload, dtype=np.float16).reshape(expected.shape)
    np.testing.assert_array_equal(actual, expected.numpy().astype(np.float16))


def test_whisper_decoder_safetensors_keeps_self_and_cross_attention_distinct(
    tmp_path: Path,
) -> None:
    torch, st = _require_torch_safetensors()
    checkpoint = tmp_path / "whisper_tiny"
    out = tmp_path / "out_whisper_decoder"
    checkpoint.mkdir()
    out.mkdir()
    _write_tiny_bpe_tokenizer(checkpoint, vocab_size=32)

    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["WhisperForConditionalGeneration"],
                "model_type": "whisper",
                "d_model": 8,
                "decoder_layers": 2,
                "decoder_attention_heads": 2,
                "decoder_ffn_dim": 16,
                "max_source_positions": 4,
                "max_target_positions": 8,
                "num_mel_bins": 4,
                "vocab_size": 32,
                "tie_word_embeddings": True,
                "decoder_start_token_id": 1,
                "eos_token_id": 2,
                "pad_token_id": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def matrix(rows: int, cols: int):
        return torch.randn(rows, cols)

    tensors = {
        "model.decoder.embed_tokens.weight": matrix(32, 8),
        "model.decoder.embed_positions.weight": matrix(8, 8),
        "model.decoder.layer_norm.weight": torch.randn(8),
        "model.decoder.layer_norm.bias": torch.randn(8),
        "model.decoder.layers.0.self_attn_layer_norm.weight": torch.randn(8),
        "model.decoder.layers.0.self_attn_layer_norm.bias": torch.randn(8),
        "model.decoder.layers.0.self_attn.q_proj.weight": matrix(8, 8),
        "model.decoder.layers.0.self_attn.q_proj.bias": torch.randn(8),
        "model.decoder.layers.0.self_attn.k_proj.weight": matrix(8, 8),
        "model.decoder.layers.0.self_attn.v_proj.weight": matrix(8, 8),
        "model.decoder.layers.0.self_attn.v_proj.bias": torch.randn(8),
        "model.decoder.layers.0.self_attn.out_proj.weight": matrix(8, 8),
        "model.decoder.layers.0.self_attn.out_proj.bias": torch.randn(8),
        "model.decoder.layers.0.encoder_attn_layer_norm.weight": torch.randn(8),
        "model.decoder.layers.0.encoder_attn_layer_norm.bias": torch.randn(8),
        "model.decoder.layers.0.encoder_attn.q_proj.weight": matrix(8, 8),
        "model.decoder.layers.0.encoder_attn.q_proj.bias": torch.randn(8),
        "model.decoder.layers.0.encoder_attn.k_proj.weight": matrix(8, 8),
        "model.decoder.layers.0.encoder_attn.v_proj.weight": matrix(8, 8),
        "model.decoder.layers.0.encoder_attn.v_proj.bias": torch.randn(8),
        "model.decoder.layers.0.encoder_attn.out_proj.weight": matrix(8, 8),
        "model.decoder.layers.0.encoder_attn.out_proj.bias": torch.randn(8),
        "model.decoder.layers.0.final_layer_norm.weight": torch.randn(8),
        "model.decoder.layers.0.final_layer_norm.bias": torch.randn(8),
        "model.decoder.layers.0.fc1.weight": matrix(16, 8),
        "model.decoder.layers.0.fc1.bias": torch.randn(16),
        "model.decoder.layers.0.fc2.weight": matrix(8, 16),
        "model.decoder.layers.0.fc2.bias": torch.randn(8),
        "model.encoder.layer_norm.weight": torch.randn(8),
    }
    for name, tensor in list(tensors.items()):
        if "model.decoder.layers.0." in name:
            tensors[name.replace("layers.0.", "layers.1.")] = tensor.clone()
    st.save_file(tensors, checkpoint / "model.safetensors")

    subprocess.run(
        [
            sys.executable,
            "version/v8/scripts/convert_safetensors_to_bump_v8.py",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "whisper_decoder",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in manifest["entries"]}
    assert manifest["model"] == "whisper_decoder"
    assert manifest["template"]["name"] == "audio_transformer_decoder"
    assert manifest["config"]["artifact_scope"] == "decoder_only"
    assert manifest["config"]["context_length"] == 8
    assert manifest["config"]["encoder_memory_length"] == 4
    assert manifest["config"]["uses_cross_attention"] is True
    assert entries["layer.0.wq"]["source_name"].endswith("self_attn.q_proj.weight")
    assert entries["layer.0.cross_wq"]["source_name"].endswith(
        "encoder_attn.q_proj.weight"
    )
    assert entries["layer.0.wk"]["source_name"].endswith("self_attn.k_proj.weight")
    assert entries["layer.0.cross_wk"]["source_name"].endswith(
        "encoder_attn.k_proj.weight"
    )
    assert entries["layer.0.bk"]["source_name"] == "synthetic:zeros_fp32"
    assert entries["layer.0.cross_bk"]["source_name"] == "synthetic:zeros_fp32"
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert {
        row["source"]: row["reason"] for row in audit["ignored_source_tensors"]
    } == {
        "model.encoder.layer_norm.weight": "encoder_not_in_decoder_artifact"
    }

    for mode in ("prefill", "decode"):
        subprocess.run(
            [
                sys.executable,
                "version/v8/scripts/build_ir_v8.py",
                "--manifest",
                str(out / "weights_manifest.json"),
                "--mode",
                mode,
                "--output",
                str(out / f"lowered_{mode}.json"),
                "--layout-output",
                str(out / f"layout_{mode}.json"),
                "--call-output",
                str(out / f"lowered_{mode}_call.json"),
                "--context-len",
                "8",
            ],
            check=True,
        )

    calls = {
        mode: json.loads(
            (out / f"lowered_{mode}_call.json").read_text(encoding="utf-8")
        )
        for mode in ("prefill", "decode")
    }
    assert calls["prefill"]["errors"] == []
    assert calls["decode"]["errors"] == []

    def first_call(mode: str, op_name: str, layer: int = 0) -> dict:
        return next(
            row
            for row in calls[mode]["operations"]
            if row["op"] == op_name and int(row.get("layer", -1)) == layer
        )

    def args_by_name(call: dict) -> dict:
        return {arg["name"]: arg for arg in call["args"]}

    decode_position = first_call("decode", "position_embeddings", layer=-1)
    decode_position_args = args_by_name(decode_position)
    assert decode_position["function"] == "position_embeddings_add_at_offset"
    assert decode_position_args["start_position"]["expr"] == "model->pos"

    for op_name in (
        "q_proj",
        "v_proj",
        "out_proj",
        "cross_q_proj",
        "cross_out_proj",
        "mlp_up",
        "mlp_down",
    ):
        projection_args = args_by_name(first_call("decode", op_name))
        assert projection_args["bias"]["expr"] == "NULL"
    decode_bias_adds = [
        row for row in calls["decode"]["operations"] if row["op"] == "bias_add"
    ]
    assert len(decode_bias_adds) == 14
    assert all(args_by_name(row)["b"]["expr"] != "NULL" for row in decode_bias_adds)
    cross_v_args = args_by_name(first_call("prefill", "cross_v_proj"))
    assert cross_v_args["bias"]["expr"] != "NULL"
    decode_layer_ops = [
        row
        for row in calls["decode"]["operations"]
        if int(row.get("layer", -1)) == 0
    ]
    v_projection_index = next(
        i for i, row in enumerate(decode_layer_ops) if row["op"] == "v_proj"
    )
    v_bias_index = next(
        i
        for i, row in enumerate(decode_layer_ops)
        if row["op"] == "bias_add"
        and args_by_name(row)["a"].get("buffer_ref") == "v_scratch"
    )
    kv_store_index = next(
        i for i, row in enumerate(decode_layer_ops) if row["op"] == "kv_cache_store"
    )
    attention_index = next(
        i for i, row in enumerate(decode_layer_ops) if row["op"] == "attn"
    )
    assert v_projection_index < v_bias_index < kv_store_index < attention_index
    decode_attention_args = args_by_name(decode_layer_ops[attention_index])
    assert (
        decode_layer_ops[attention_index]["function"]
        == "attention_forward_decode_head_major_gqa_flash"
    )
    assert decode_attention_args["kv_tokens"]["expr"] == "model->pos + 1"
    assert decode_attention_args["cache_capacity"]["expr"] == "8"
    assert "model->kv_cache" in decode_attention_args["k_cache"]["expr"]
    assert "model->kv_cache" in decode_attention_args["v_cache"]["expr"]
    assert "model->bump" not in decode_attention_args["k_cache"]["expr"]
    assert "model->bump" not in decode_attention_args["v_cache"]["expr"]

    prefill_attention = first_call("prefill", "attn")
    assert (
        prefill_attention["function"]
        == "attention_forward_causal_head_major_gqa_flash_strided"
    )

    decode_ops = [row["op"] for row in calls["decode"]["operations"]]
    assert "cross_k_proj" not in decode_ops
    assert "cross_v_proj" not in decode_ops
    assert "transpose_cross_kv_to_head_major" not in decode_ops

    for mode, query_tokens in (("prefill", "8"), ("decode", "1")):
        cross_attn = args_by_name(first_call(mode, "cross_attn"))
        assert cross_attn["query_tokens"]["expr"] == query_tokens
        assert cross_attn["query_tokens"]["source"] == "runtime:query_tokens"
        assert cross_attn["key_tokens"]["expr"] == "4"
        assert cross_attn["query"]["buffer_ref"] == "cross_q_scratch"
        assert cross_attn["key"]["buffer_ref"] == "cross_k_cache"
        assert cross_attn["value"]["buffer_ref"] == "cross_v_cache"

    for op_name, cache_name in (
        ("cross_k_proj", "cross_k_cache"),
        ("cross_v_proj", "cross_v_cache"),
    ):
        projection = args_by_name(first_call("prefill", op_name))
        assert projection["A"]["buffer_ref"] == "encoder_memory"
        assert projection["C"]["buffer_ref"] == cache_name
        assert projection["M"]["expr"] == "4"
        assert projection["M"]["source"] == "dim:encoder_memory_length"

    prefill_ops = [
        row["op"]
        for row in calls["prefill"]["operations"]
        if int(row.get("layer", -1)) == 0
    ]
    assert prefill_ops.index("cross_q_proj") < prefill_ops.index(
        "transpose_cross_q_to_head_major"
    )
    assert prefill_ops.count("transpose_cross_kv_to_head_major") == 2
    assert prefill_ops.index("cross_attn") < prefill_ops.index(
        "transpose_cross_attn_out_to_token_major"
    )

    layout_decode = json.loads((out / "layout_decode.json").read_text(encoding="utf-8"))
    activation_buffers = {
        row["name"]: row
        for row in layout_decode["memory"]["activations"]["buffers"]
    }
    assert activation_buffers["cross_k_cache"]["shape"] == "[2, 2, 4, 4]"
    assert activation_buffers["cross_v_cache"]["shape"] == "[2, 2, 4, 4]"
    layer_stride_bytes = 2 * 4 * 4 * 4
    for mode in ("prefill", "decode"):
        for op_name, macro in (
            ("cross_attn", "A_CROSS_K_CACHE"),
            ("cross_attn", "A_CROSS_V_CACHE"),
        ):
            args = args_by_name(first_call(mode, op_name, layer=1))
            cache_arg = "key" if macro.endswith("K_CACHE") else "value"
            assert args[cache_arg]["expr"] == (
                f"(const float*)(model->bump + ({macro} + {layer_stride_bytes}))"
            )

    generated_c = out / "whisper_decoder_v8.c"
    subprocess.run(
        [
            sys.executable,
            "version/v8/scripts/codegen_v8.py",
            "--ir",
            str(out / "lowered_decode_call.json"),
            "--prefill",
            str(out / "lowered_prefill_call.json"),
            "--prefill-layout",
            str(out / "layout_prefill.json"),
            "--layout",
            str(out / "layout_decode.json"),
            "--output",
            str(generated_c),
            "--strict-contracts",
        ],
        check=True,
    )
    generated = generated_c.read_text(encoding="utf-8")
    from version.v8.testing.whisper_decode_cache_probe import check_cache_calls, decode_cache_calls, source_expr

    geometry = dict(layers=2, heads=2, capacity=8, width=4)
    check_cache_calls(generated_c, out, **geometry)
    # Redirect only the ordinary decode reader. Both planes have identical shapes.
    raw = generated_c.read_bytes()
    _, read, *_ = decode_cache_calls(generated_c, geometry["layers"])
    span = read[2]["range"]
    start = span["begin"]["offset"]
    end = span["end"]["offset"] + span["end"]["tokLen"]
    wrong = out / "wrong_cache_reader.c"
    wrong.write_bytes(raw[:start] + source_expr(raw, read[1]).encode() + raw[end:])
    with pytest.raises(ValueError, match=r"Whisper decode layer 0 attention.v at pos 0"):
        check_cache_calls(wrong, out, **geometry)
    assert "position_embeddings_add_at_offset" in generated
    assert "attention_forward_query_key_head_major_f32" in generated
    assert "CK_EXPORT int ck_model_set_encoder_memory(" in generated
    assert "if (tokens != 4 || dim != 8) return -2;" in generated
    assert "g_model->encoder_kv_ready = 0;" in generated
    assert "if (!g_model->encoder_kv_ready) return -2;" in generated
    assert generated.count("model->encoder_kv_ready = 1;") == 2
    assert "g_model->bump + A_ENCODER_MEMORY" in generated
    encoder_projection_calls = generated.count(
        "(const float*)(model->bump + A_ENCODER_MEMORY),"
    )
    assert encoder_projection_calls == 8
    assert generated.count(
        "(float*)(model->bump + A_CROSS_K_CACHE),\n"
        "        4,\n"
        "        8,\n"
        "        8"
    ) == 2
    assert generated.count(
        "(float*)(model->bump + A_CROSS_V_CACHE),\n"
        "        4,\n"
        "        8,\n"
        "        8"
    ) == 2
    assert generated.count(
        "        2,\n"
        "        num_tokens,\n"
        "        4,\n"
        "        4,\n"
        "        0.5"
    ) == 4

    dynamic_manifest = json.loads(json.dumps(manifest))
    dynamic_manifest["config"]["dynamic_encoder_memory_length"] = True
    dynamic_manifest_path = out / "weights_manifest_dynamic_encoder.json"
    dynamic_manifest_path.write_text(
        json.dumps(dynamic_manifest, indent=2) + "\n", encoding="utf-8"
    )
    for mode in ("prefill", "decode"):
        subprocess.run(
            [
                sys.executable,
                "version/v8/scripts/build_ir_v8.py",
                "--manifest",
                str(dynamic_manifest_path),
                "--mode",
                mode,
                "--output",
                str(out / f"dynamic_lowered_{mode}.json"),
                "--layout-output",
                str(out / f"dynamic_layout_{mode}.json"),
                "--call-output",
                str(out / f"dynamic_lowered_{mode}_call.json"),
                "--context-len",
                "8",
            ],
            check=True,
        )
    dynamic_prefill = json.loads(
        (out / "dynamic_lowered_prefill_call.json").read_text(encoding="utf-8")
    )
    dynamic_calls = dynamic_prefill["operations"]
    for op_name in ("cross_k_proj", "cross_v_proj"):
        projection = next(row for row in dynamic_calls if row["op"] == op_name)
        projection_args = {arg["name"]: arg for arg in projection["args"]}
        assert projection_args["M"] == {
            "name": "M",
            "source": "runtime:encoder_memory_tokens",
            "expr": "model->encoder_memory_tokens",
        }
    cross_attention = next(row for row in dynamic_calls if row["op"] == "cross_attn")
    cross_attention_args = {arg["name"]: arg for arg in cross_attention["args"]}
    assert cross_attention_args["key_tokens"] == {
        "name": "key_tokens",
        "source": "runtime:encoder_memory_tokens",
        "expr": "model->encoder_memory_tokens",
    }
    dynamic_decode = json.loads(
        (out / "dynamic_lowered_decode_call.json").read_text(encoding="utf-8")
    )
    decode_cross_attention = next(
        row for row in dynamic_decode["operations"] if row["op"] == "cross_attn"
    )
    decode_cross_attention_args = {
        arg["name"]: arg for arg in decode_cross_attention["args"]
    }
    assert decode_cross_attention_args["key_tokens"] == {
        "name": "key_tokens",
        "source": "runtime:encoder_memory_tokens",
        "expr": "model->encoder_memory_tokens",
    }

    dynamic_generated_c = out / "whisper_decoder_dynamic_encoder_v8.c"
    subprocess.run(
        [
            sys.executable,
            "version/v8/scripts/codegen_v8.py",
            "--ir",
            str(out / "dynamic_lowered_decode_call.json"),
            "--prefill",
            str(out / "dynamic_lowered_prefill_call.json"),
            "--prefill-layout",
            str(out / "dynamic_layout_prefill.json"),
            "--layout",
            str(out / "dynamic_layout_decode.json"),
            "--output",
            str(dynamic_generated_c),
            "--strict-contracts",
        ],
        check=True,
    )
    dynamic_generated = dynamic_generated_c.read_text(encoding="utf-8")
    assert "if (tokens <= 0 || tokens > 4 || dim != 8) return -2;" in dynamic_generated
    assert "g_model->encoder_memory_tokens = tokens;" in dynamic_generated
    assert "const int T = model->encoder_memory_tokens;" in dynamic_generated
    assert "(size_t)H * (size_t)4 * (size_t)D" in dynamic_generated
    assert "model->encoder_memory_tokens" in dynamic_generated
    assert "CK_EXPORT int ck_model_get_encoder_memory_capacity(void) { return 4; }" in dynamic_generated
    subprocess.run(
        [
            "cc",
            "-fsyntax-only",
            "-fopenmp",
            "-Iinclude",
            "-Iversion/v8/src",
            str(generated_c),
        ],
        check=True,
    )
    subprocess.run(
        [
            "cc",
            "-fsyntax-only",
            "-fopenmp",
            "-Iinclude",
            "-Iversion/v8/src",
            str(dynamic_generated_c),
        ],
        check=True,
    )


def test_qwen35_rejects_ambiguous_text_tensor_namespace() -> None:
    converter = _load_converter()
    config = {"num_layers": 1, "embed_dim": 8, "intermediate_size": 16, "num_heads": 2}
    headers = {
        f"{prefix}.embed_tokens.weight": object()
        for prefix in ("model.language_model", "language_model")
    }
    with pytest.raises(SystemExit, match="Ambiguous Qwen3.5 text tensor namespace"):
        converter._qwen35_text_refs(config, headers)


def _convert_small_qwen35(tmp_path, source_model, namespace, *, overrides=None):
    torch, st = _require_torch_safetensors()
    scaled_experts = source_model == "fish_omni"
    checkpoint = tmp_path / "qwen35"
    out = tmp_path / "out_qwen35"
    checkpoint.mkdir()
    out.mkdir()

    layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": source_model,
                **({"modeling_overrides": overrides} if overrides else {}),
                **({"quantization_config": {"quant_method": "bsgemm-moe", "weight_block_size": [128, 128]}}
                   if scaled_experts else {}),
                "tie_word_embeddings": True,
                "text_config": {
                    "model_type": f"{source_model}_text",
                    **({"num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 16,
                        "shared_expert_intermediate_size": 16} if scaled_experts else {}),
                    "num_hidden_layers": 4,
                    "hidden_size": 8,
                    "intermediate_size": 16,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 4,
                    "vocab_size": 32,
                    "max_position_embeddings": 64,
                    "full_attention_interval": 4,
                    "layer_types": layer_types,
                    "linear_conv_kernel_dim": 4,
                    "linear_key_head_dim": 4,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 2,
                    "linear_value_head_dim": 4,
                    "rms_norm_eps": 1e-6,
                    "tie_word_embeddings": True,
                    "rope_parameters": {
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 1.0,
                        "mrope_interleaved": True,
                        "mrope_section": [1, 1, 0],
                        "rope_type": "default",
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    tensors = {
        f"{namespace}.embed_tokens.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        f"{namespace}.norm.weight": torch.ones(8, dtype=torch.float32),
    }
    for layer, kind in enumerate(layer_types):
        prefix = f"{namespace}.layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = torch.ones(8, dtype=torch.float32)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(8, dtype=torch.float32)
        if scaled_experts:
            mlp = f"{prefix}.mlp"
            tensors[f"{mlp}.gate.weight"] = torch.ones(2, 8, dtype=torch.bfloat16)
            tensors[f"{mlp}.shared_expert_gate.weight"] = torch.ones(1, 8, dtype=torch.bfloat16)
            for projection, shape in (("gate", (16, 8)), ("up", (16, 8)), ("down", (8, 16))):
                tensors[f"{mlp}.shared_expert.{projection}_proj.weight"] = torch.ones(shape, dtype=torch.bfloat16)
                for expert in range(2):
                    key = f"{mlp}.experts.{expert}.{projection}_proj.weight"
                    tensors[key] = torch.full(shape, expert + 1.0).to(torch.float8_e4m3fn)
                    tensors[key + "_scale_inv"] = torch.ones(1, 1)
        else:
            tensors[f"{prefix}.mlp.gate_proj.weight"] = torch.randn(16, 8, dtype=torch.bfloat16)
            tensors[f"{prefix}.mlp.up_proj.weight"] = torch.randn(16, 8, dtype=torch.bfloat16)
            tensors[f"{prefix}.mlp.down_proj.weight"] = torch.randn(8, 16, dtype=torch.bfloat16)
        if kind == "linear_attention":
            tensors[f"{prefix}.linear_attn.in_proj_qkv.weight"] = torch.randn(24, 8, dtype=torch.bfloat16)
            tensors[f"{prefix}.linear_attn.in_proj_z.weight"] = torch.randn(8, 8, dtype=torch.bfloat16)
            tensors[f"{prefix}.linear_attn.in_proj_a.weight"] = torch.randn(8, 8, dtype=torch.bfloat16)
            tensors[f"{prefix}.linear_attn.in_proj_b.weight"] = torch.randn(8, 8, dtype=torch.bfloat16)
            tensors[f"{prefix}.linear_attn.conv1d.weight"] = torch.randn(24, 1, 4, dtype=torch.float32)
            tensors[f"{prefix}.linear_attn.dt_bias"] = torch.randn(8, dtype=torch.float32)
            tensors[f"{prefix}.linear_attn.A_log"] = torch.randn(8, 4, dtype=torch.float32)
            tensors[f"{prefix}.linear_attn.norm.weight"] = torch.ones(8, dtype=torch.float32)
            tensors[f"{prefix}.linear_attn.out_proj.weight"] = torch.randn(8, 8, dtype=torch.bfloat16)
        else:
            tensors[f"{prefix}.self_attn.q_proj.weight"] = torch.randn(16, 8, dtype=torch.bfloat16)
            tensors[f"{prefix}.self_attn.k_proj.weight"] = torch.randn(4, 8, dtype=torch.bfloat16)
            tensors[f"{prefix}.self_attn.v_proj.weight"] = torch.randn(4, 8, dtype=torch.bfloat16)
            tensors[f"{prefix}.self_attn.o_proj.weight"] = torch.randn(8, 16, dtype=torch.bfloat16)
            tensors[f"{prefix}.self_attn.q_norm.weight"] = torch.ones(4, dtype=torch.float32)
            tensors[f"{prefix}.self_attn.k_norm.weight"] = torch.ones(4, dtype=torch.float32)

    if scaled_experts:
        tensors["audio_decoder.codebook_embeddings.weight"] = torch.zeros(1, 8, dtype=torch.bfloat16)
    st.save_file(tensors, checkpoint / "model.safetensors")

    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "auto",
        ],
        check=True,
    )

    return out


@pytest.mark.parametrize(("source_model", "namespace"), [
    ("qwen3_5", "model.language_model"),
    ("qwen3_5", "language_model"),
    ("fish_omni", "model.language_model"),
])
def test_qwen35_safetensors_to_bump_smoke(tmp_path: Path, source_model: str, namespace: str) -> None:
    scaled_experts = source_model == "fish_omni"
    out = _convert_small_qwen35(tmp_path, source_model, namespace)
    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    names = [entry["name"] for entry in manifest["entries"]]
    assert manifest["model"] == "qwen35"
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert any(row["target"] == "layer.0.ssm_a" and row["transform"] == "neg_exp_a_log" for row in audit["transforms"])
    assert any(row["target"] == "layer.0.attn_norm" and row["transform"] == "qwen35_norm_plus_one" for row in audit["transforms"])
    assert any(row["target"] == "layer.3.attn_q_norm" and row["transform"] == "qwen35_norm_plus_one" for row in audit["transforms"])
    assert any(row["target"] == "final_ln_weight" and row["transform"] == "qwen35_norm_plus_one" for row in audit["transforms"])
    assert not any(row["target"] == "layer.0.ssm_norm" and row.get("transform") == "qwen35_norm_plus_one" for row in audit["transforms"])
    if scaled_experts:
        assert config["artifact_scope"] == "fish_omni_text_backbone"
        assert config["mlp_execution_mode"] == "qwen35moe"
        assert config["num_experts"] == 2 and config["num_experts_per_tok"] == 1
        assert "layer.0.ffn_gate" not in names
        assert "layer.0.moe_expert_gate" in names
        assert manifest["template"]["kernels"]["moe_swiglu_expert_mlp"] == (
            "moe_swiglu_expert_forward_bf16_stages_f32_accum"
        )
        assert audit["ignored_source_tensors"] == [{
            "source": "audio_decoder.codebook_embeddings.weight",
            "reason": "speech_tower_not_in_text_backbone",
        }]
    assert config["layer_kinds"] == ["recurrent", "recurrent", "recurrent", "full_attention"]
    assert config["layer_recurrent_policy"] == ["deltanet", "deltanet", "deltanet", "none"]
    assert config["attn_q_gate_proj_dim"] == 16
    assert config["attn_out_dim"] == 8
    assert config["q_dim"] == 8
    assert config["k_dim"] == 8
    assert config["v_dim"] == 8
    assert config["gate_dim"] == 8
    assert config["recurrent_qkv_weight_dtype"] == "bf16"
    assert config["decoder_norm_storage_boundary"] == "bf16"
    assert config["decoder_qk_norm_reduction_policy"] == "pytorch_avx2_cascade_exact"
    assert config["decode_kv_cache_dtype"] == "bf16"
    assert config["rotary_dim"] == 4
    assert config["mrope_sections"] == [1, 1, 0, 0]
    assert config["mrope_n_dims"] == 4
    assert config["mrope_interleaved"] is True
    dtypes = {entry["name"]: entry["dtype"] for entry in manifest["entries"]}
    assert dtypes["layer.0.ssm_conv1d"] == "fp32"
    assert "layer.0.attn_qkv" in names
    assert "layer.0.ssm_alpha" in names
    assert "layer.0.ssm_beta" in names
    assert "layer.0.ssm_conv1d" in names
    assert "layer.3.attn_q_gate" in names
    assert "layer.3.attn_q_norm" in names
    assert "final_ln_weight" in names
    assert "output.weight" not in names
    assert (out / "weights.bump").stat().st_size > 0



@pytest.mark.parametrize("override", [
    {"layers_block_type": ["mamba"]},
    {"layers_block_type": ["mamba", "invalid"]},
    {"layers_block_type": "ME"},
    {"hybrid_override_pattern": "MM"},
    {"quantization_config": {"quant_algo": "MIXED_PRECISION"}},
])
def test_nemotron_schedule_fails_closed(tmp_path, override):
    from version.v8.scripts.inspect_model_contract_v8 import inspect_config

    cfg = {
        "model_type": "nemotron_h", "num_hidden_layers": 2, "hidden_size": 8,
        "intermediate_size": 16, "num_attention_heads": 2, "vocab_size": 32,
        "layers_block_type": ["mamba", "moe"], "mtp_layers_block_type": ["attention"],
        **override,
    }
    report = inspect_config(cfg)
    assert report["status"] == "bringup_required"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    if "quantization_config" in override:
        assert report["layer_kind_counts"] == {"mamba": 1, "moe": 1}
        assert report["missing_ops"] == ["nemotron_mixed_precision_mapping"]
    else:
        assert "nemotron_backbone_schedule" in report["missing_ops"]
    with pytest.raises(SystemExit, match="Nemotron-H"):
        _load_converter()._build_config(tmp_path, "nemotron_h", None)


@pytest.mark.parametrize("schedule", [
    {"hybrid_override_pattern": "M*E-"},
    {"layers_block_type": ["mamba", "attention", "moe", "mlp"]},
])
def test_nemotron_h_safetensors_to_bump_dry_run_maps_hybrid_mamba_attention_moe(tmp_path: Path, schedule) -> None:
    torch, st = _require_torch_safetensors()
    checkpoint = tmp_path / "nemotron_h"
    out = tmp_path / "out_nemotron_h"
    checkpoint.mkdir()
    out.mkdir()

    config = {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "num_hidden_layers": 4,
        "hidden_size": 8,
        "intermediate_size": 6,
        "moe_intermediate_size": 6,
        "moe_shared_expert_intermediate_size": 12,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        **schedule,
        "mamba_num_heads": 2,
        "mamba_head_dim": 4,
        "ssm_state_size": 3,
        "conv_kernel": 4,
        "n_groups": 2,
        "chunk_size": 8,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "mlp_hidden_act": "relu2",
        "tie_word_embeddings": False,
        "attention_bias": False,
        "mlp_bias": False,
        "rope_theta": 10000.0,
        "layer_norm_epsilon": 1e-5,
    }
    (checkpoint / "config.json").write_text(json.dumps(config) + "\n", encoding="utf-8")

    tensors = {
        "backbone.embeddings.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "backbone.norm_f.weight": torch.ones(8, dtype=torch.float32),
        "lm_head.weight": torch.randn(32, 8, dtype=torch.bfloat16),
    }
    # Layer 0: Mamba2
    tensors.update({
        "backbone.layers.0.norm.weight": torch.ones(8, dtype=torch.float32),
        "backbone.layers.0.mixer.in_proj.weight": torch.randn(34, 8, dtype=torch.bfloat16),
        "backbone.layers.0.mixer.conv1d.weight": torch.randn(20, 1, 4, dtype=torch.float32),
        "backbone.layers.0.mixer.conv1d.bias": torch.randn(20, dtype=torch.float32),
        "backbone.layers.0.mixer.dt_bias": torch.randn(2, dtype=torch.float32),
        "backbone.layers.0.mixer.A_log": torch.randn(2, dtype=torch.float32),
        "backbone.layers.0.mixer.D": torch.randn(2, dtype=torch.float32),
        "backbone.layers.0.mixer.norm.weight": torch.ones(8, dtype=torch.float32),
        "backbone.layers.0.mixer.out_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
    })
    # Layer 1: attention
    tensors.update({
        "backbone.layers.1.norm.weight": torch.ones(8, dtype=torch.float32),
        "backbone.layers.1.mixer.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "backbone.layers.1.mixer.k_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "backbone.layers.1.mixer.v_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "backbone.layers.1.mixer.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
    })
    # Layer 2: MoE
    tensors.update({
        "backbone.layers.2.norm.weight": torch.ones(8, dtype=torch.float32),
        "backbone.layers.2.mixer.gate.weight": torch.randn(4, 8, dtype=torch.float32),
        "backbone.layers.2.mixer.gate.e_score_correction_bias": torch.randn(4, dtype=torch.float32),
        "backbone.layers.2.mixer.shared_experts.up_proj.weight": torch.randn(12, 8, dtype=torch.bfloat16),
        "backbone.layers.2.mixer.shared_experts.down_proj.weight": torch.randn(8, 12, dtype=torch.bfloat16),
    })
    for expert in range(4):
        tensors[f"backbone.layers.2.mixer.experts.{expert}.up_proj.weight"] = torch.randn(6, 8, dtype=torch.bfloat16)
        tensors[f"backbone.layers.2.mixer.experts.{expert}.down_proj.weight"] = torch.randn(8, 6, dtype=torch.bfloat16)
    # Layer 3: dense ReLU2 MLP
    tensors.update({
        "backbone.layers.3.norm.weight": torch.ones(8, dtype=torch.float32),
        "backbone.layers.3.mixer.up_proj.weight": torch.randn(6, 8, dtype=torch.bfloat16),
        "backbone.layers.3.mixer.down_proj.weight": torch.randn(8, 6, dtype=torch.bfloat16),
    })

    st.save_file(tensors, checkpoint / "model.safetensors")
    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "auto",
            "--dry-run",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    names = [entry["name"] for entry in manifest["entries"]]
    assert manifest["model"] == "nemotron_h"
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert cfg["layer_kinds"] == ["mamba", "attention", "moe", "mlp"]
    assert cfg["layer_state_policy"] == ["mamba2", "none", "none", "none"]
    assert cfg["ssm_conv_kernel"] == 4
    assert cfg["ssm_conv_history"] == 4
    assert cfg["layer_moe_policy"] == ["none", "none", "routed_relu2", "none"]
    assert "layer.0.mamba_in_proj" in names
    assert "layer.0.mamba_conv1d" in names
    assert "layer.1.attn_q" in names
    assert "layer.2.moe_router" in names
    assert "layer.2.moe_router_bias" in names
    assert "layer.2.moe_expert.3.up" in names
    assert "layer.2.moe_shared_up" in names
    assert "layer.3.mlp_up" in names
    assert "output.weight" in names
    assert any(row["target"] == "layer.0.mamba_a" and row["transform"] == "neg_exp_a_log" for row in audit["transforms"])


def test_nemotron_h_safetensors_to_bump_dry_run_maps_dense_mamba_attention_relu2_without_moe(tmp_path: Path) -> None:
    torch, st = _require_torch_safetensors()
    checkpoint = tmp_path / "nemotron_h_dense"
    out = tmp_path / "out_nemotron_h_dense"
    checkpoint.mkdir()
    out.mkdir()

    config = {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "num_hidden_layers": 3,
        "hidden_size": 8,
        "intermediate_size": 6,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        "hybrid_override_pattern": "M*-",
        "mamba_num_heads": 2,
        "mamba_head_dim": 4,
        "ssm_state_size": 3,
        "conv_kernel": 4,
        "n_groups": 2,
        "chunk_size": 8,
        "mlp_hidden_act": "relu2",
        "tie_word_embeddings": False,
        "attention_bias": False,
        "mlp_bias": False,
        "rope_theta": 10000.0,
        "layer_norm_epsilon": 1e-5,
    }
    (checkpoint / "config.json").write_text(json.dumps(config) + "\n", encoding="utf-8")

    tensors = {
        "backbone.embeddings.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "backbone.norm_f.weight": torch.ones(8, dtype=torch.float32),
        "lm_head.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "backbone.layers.0.norm.weight": torch.ones(8, dtype=torch.float32),
        "backbone.layers.0.mixer.in_proj.weight": torch.randn(34, 8, dtype=torch.bfloat16),
        "backbone.layers.0.mixer.conv1d.weight": torch.randn(20, 1, 4, dtype=torch.float32),
        "backbone.layers.0.mixer.conv1d.bias": torch.randn(20, dtype=torch.float32),
        "backbone.layers.0.mixer.dt_bias": torch.randn(2, dtype=torch.float32),
        "backbone.layers.0.mixer.A_log": torch.randn(2, dtype=torch.float32),
        "backbone.layers.0.mixer.D": torch.randn(2, dtype=torch.float32),
        "backbone.layers.0.mixer.norm.weight": torch.ones(8, dtype=torch.float32),
        "backbone.layers.0.mixer.out_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "backbone.layers.1.norm.weight": torch.ones(8, dtype=torch.float32),
        "backbone.layers.1.mixer.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "backbone.layers.1.mixer.k_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "backbone.layers.1.mixer.v_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "backbone.layers.1.mixer.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "backbone.layers.2.norm.weight": torch.ones(8, dtype=torch.float32),
        "backbone.layers.2.mixer.up_proj.weight": torch.randn(6, 8, dtype=torch.bfloat16),
        "backbone.layers.2.mixer.down_proj.weight": torch.randn(8, 6, dtype=torch.bfloat16),
    }

    st.save_file(tensors, checkpoint / "model.safetensors")
    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "auto",
            "--dry-run",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    names = [entry["name"] for entry in manifest["entries"]]
    assert manifest["model"] == "nemotron_h"
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert cfg["layer_kinds"] == ["mamba", "attention", "mlp"]
    assert cfg["layer_state_policy"] == ["mamba2", "none", "none"]
    assert cfg["layer_moe_policy"] == ["none", "none", "none"]
    assert cfg["layer_mlp_policy"] == ["none", "none", "relu2"]
    attention_ops = manifest["template"]["block_types"]["decoder"]["body"]["ops_by_kind"]["attention"]
    assert "rope_qk" not in attention_ops
    assert cfg["ssm_conv_kernel"] == 4
    assert cfg["ssm_conv_history"] == 4
    assert cfg["recurrent_num_heads"] == 2
    assert cfg["recurrent_head_dim"] == 4
    assert cfg["recurrent_state_heads"] == 2
    assert cfg["recurrent_state_rows"] == 4
    assert cfg["recurrent_state_cols"] == 3
    assert manifest["config"]["recurrent_state_heads"] == 2
    assert manifest["config"]["recurrent_state_rows"] == 4
    assert manifest["config"]["recurrent_state_cols"] == 3
    assert "layer.0.mamba_in_proj" in names
    assert "layer.1.attn_q" in names
    assert "layer.2.mlp_up" in names
    assert "layer.2.mlp_down" in names
    assert "output.weight" in names
    assert not any(".moe_" in name or name.endswith("moe_router") for name in names)
    assert any(row["target"] == "layer.0.mamba_a" and row["transform"] == "neg_exp_a_log" for row in audit["transforms"])

    build_ir = Path("version/v8/scripts/build_ir_v8.py")
    lowered = out / "lowered_decode.json"
    subprocess.run(
        [
            sys.executable,
            str(build_ir),
            "--manifest",
            str(out / "weights_manifest.json"),
            "--mode",
            "decode",
            "--output",
            str(out / "ir1_decode.json"),
            "--layout-output",
            str(out / "layout_decode.json"),
            "--lowered-output",
            str(lowered),
            "--call-output",
            str(out / "lowered_decode_call.json"),
            "--context-len",
            "8",
        ],
        check=True,
    )
    layout = json.loads((out / "layout_decode.json").read_text(encoding="utf-8"))
    conv_state = next(
        buf for buf in layout["memory"]["activations"]["buffers"] if buf["name"] == "recurrent_conv_state"
    )
    ssm_state = next(
        buf for buf in layout["memory"]["activations"]["buffers"] if buf["name"] == "recurrent_ssm_state"
    )
    assert conv_state["shape"] == "[3, 4, 20]"
    assert ssm_state["shape"] == "[3, 2, 4, 3]"

    ir1_ops = json.loads((out / "ir1_decode.json").read_text(encoding="utf-8"))["ops"]
    ir1_by_op = {(op["layer"], op["op"]): op for op in ir1_ops if "layer" in op}
    for layer, projection in ((0, "mamba_in_proj"), (1, "q_proj"), (1, "k_proj"), (1, "v_proj")):
        source = ir1_by_op[(layer, projection)]["dataflow"]["inputs"]["x"]
        assert source["slot"] == "layer_input"
        assert source["dtype"] == "fp32"
        assert source["from_op"] == ir1_by_op[(layer, "block_rmsnorm")]["op_id"]

    lowered_ops = json.loads(lowered.read_text(encoding="utf-8"))["operations"]
    by_op = {(op["layer"], op["op"]): op for op in lowered_ops}

    attention_layer_ops = [op["op"] for op in lowered_ops if op.get("layer") == 1]
    assert "rope_qk" not in attention_layer_ops
    assert "kv_cache_store" in attention_layer_ops
    assert attention_layer_ops.index("v_proj") < attention_layer_ops.index("kv_cache_store") < attention_layer_ops.index("attn")
    attn = by_op[(1, "attn")]
    assert attn["kernel"] == "attention_forward_decode_head_major_gqa_flash"
    assert attn["_kv_cache_read_layer"] == 1
    attn_inputs = attn.get("inputs") or attn.get("activations") or {}
    assert attn_inputs["k_cache"]["buffer"] == "kv_cache"
    assert attn_inputs["v_cache"]["buffer"] == "kv_cache"

    mamba_in = by_op[(0, "mamba_in_proj")]
    assert mamba_in["kernel"] == "gemv_bf16"
    assert mamba_in["activations"]["x"]["buffer"] == "layer_input"

    mlp_up = by_op[(2, "mlp_up")]
    relu2 = by_op[(2, "relu2")]
    mlp_down = by_op[(2, "mlp_down")]
    assert mlp_up["kernel"] == "gemv_bf16"
    assert mlp_up["activations"]["x"]["buffer"] == "layer_input"
    assert relu2["activations"]["x"]["buffer"] == "mlp_scratch"
    assert relu2["outputs"]["out"]["buffer"] == "mlp_scratch"
    assert mlp_down["activations"]["x"]["buffer"] == "mlp_scratch"


def test_glm4_safetensors_to_bump_uses_declarative_source_map(tmp_path: Path) -> None:
    torch, st = _require_torch_safetensors()
    checkpoint = tmp_path / "glm4"
    out = tmp_path / "out_glm4"
    checkpoint.mkdir()
    out.mkdir()

    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4ForCausalLM"],
                "model_type": "glm4",
                "num_hidden_layers": 1,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "partial_rotary_factor": 0.5,
                "vocab_size": 32,
                "max_position_embeddings": 64,
                "rope_theta": 10000.0,
                "rms_norm_eps": 1e-5,
                "attention_bias": True,
                "tie_word_embeddings": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_tiny_bpe_tokenizer(checkpoint, vocab_size=32)

    tensors = {
        "model.embed_tokens.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(8, dtype=torch.float32),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(8, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.bias": torch.randn(8, dtype=torch.float32),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.bias": torch.randn(4, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.v_proj.bias": torch.randn(4, dtype=torch.float32),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.bias": torch.randn(8, dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(8, 16, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(8, dtype=torch.float32),
        "lm_head.weight": torch.randn(32, 8, dtype=torch.bfloat16),
    }
    st.save_file(tensors, checkpoint / "model.safetensors")

    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "auto",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    names = [entry["name"] for entry in manifest["entries"]]
    entries = {entry["name"]: entry for entry in manifest["entries"]}

    assert manifest["model"] == "glm4"
    assert manifest["template"]["name"] == "glm4"
    assert (
        manifest["template"]["contract"]["chat_contract"]
        ["force_bos_text_if_tokenizer_add_bos_false"]
        == "[gMASK]<sop>\n"
    )
    assert manifest["has_attention_biases"] is True
    assert manifest["has_qk_norm"] is False
    assert manifest["config"]["rotary_dim"] == 2
    assert manifest["config"]["partial_rotary_factor"] == 0.5
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert "layer.0.bq" in names and "layer.0.bo" in names
    assert entries["layer.0.w1"]["source_name"].endswith("gate_proj.weight+model.layers.0.mlp.up_proj.weight")
    assert entries["layer.0.w1"]["shape"] == [32, 8]
    assert entries["layer.0.w1"]["dtype"] == "bf16"
    assert entries["layer.0.w1"]["size"] == 32 * 8 * 2
    assert entries["layer.0.b1"]["shape"] == [32]
    assert "output.weight" in names


def test_gemma4_assistant_safetensors_to_bump_maps_q_only_drafter(tmp_path: Path) -> None:
    torch, st = _require_torch_safetensors()
    checkpoint = tmp_path / "gemma4_assistant"
    out = tmp_path / "out_gemma4_assistant"
    checkpoint.mkdir()
    out.mkdir()

    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Gemma4AssistantForCausalLM"],
                "model_type": "gemma4_assistant",
                "backbone_hidden_size": 16,
                "tie_word_embeddings": True,
                "use_ordered_embeddings": False,
                "text_config": {
                    "model_type": "gemma4_text",
                    "attention_bias": False,
                    "attention_k_eq_v": True,
                    "bos_token_id": 2,
                    "eos_token_id": 1,
                    "global_head_dim": 8,
                    "head_dim": 4,
                    "hidden_activation": "gelu_pytorch_tanh",
                    "hidden_size": 8,
                    "intermediate_size": 16,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "max_position_embeddings": 128,
                    "num_attention_heads": 2,
                    "num_global_key_value_heads": 1,
                    "num_hidden_layers": 2,
                    "num_key_value_heads": 2,
                    "num_kv_shared_layers": 2,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {
                        "full_attention": {
                            "partial_rotary_factor": 0.25,
                            "rope_theta": 1000000.0,
                            "rope_type": "proportional",
                        },
                        "sliding_attention": {
                            "rope_theta": 10000.0,
                            "rope_type": "default",
                        },
                    },
                    "sliding_window": 32,
                    "tie_word_embeddings": True,
                    "vocab_size": 32,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_tiny_bpe_tokenizer(checkpoint, vocab_size=32)

    tensors = {
        "model.embed_tokens.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "pre_projection.weight": torch.randn(8, 16, dtype=torch.bfloat16),
        "post_projection.weight": torch.randn(16, 8, dtype=torch.bfloat16),
    }
    q_dims = [8, 16]
    for layer, q_dim in enumerate(q_dims):
        pfx = f"model.layers.{layer}"
        tensors.update(
            {
                f"{pfx}.input_layernorm.weight": torch.ones(8, dtype=torch.bfloat16),
                f"{pfx}.pre_feedforward_layernorm.weight": torch.ones(8, dtype=torch.bfloat16),
                f"{pfx}.post_attention_layernorm.weight": torch.ones(8, dtype=torch.bfloat16),
                f"{pfx}.post_feedforward_layernorm.weight": torch.ones(8, dtype=torch.bfloat16),
                f"{pfx}.layer_scalar": torch.ones(1, dtype=torch.bfloat16),
                f"{pfx}.self_attn.q_proj.weight": torch.randn(q_dim, 8, dtype=torch.bfloat16),
                f"{pfx}.self_attn.q_norm.weight": torch.ones(q_dim // 2, dtype=torch.bfloat16),
                f"{pfx}.self_attn.o_proj.weight": torch.randn(8, q_dim, dtype=torch.bfloat16),
                f"{pfx}.mlp.gate_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
                f"{pfx}.mlp.up_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
                f"{pfx}.mlp.down_proj.weight": torch.randn(8, 16, dtype=torch.bfloat16),
            }
        )
    st.save_file(tensors, checkpoint / "model.safetensors")

    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "auto",
            "--dry-run",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    names = {entry["name"] for entry in manifest["entries"]}

    assert manifest["model"] == "gemma4_assistant"
    assert manifest["template"]["name"] == "gemma4_assistant"
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert cfg["attention_k_eq_v"] is True
    assert cfg["assistant_role"] == "mtp_drafter"
    assert cfg["assistant_projection_mode"] == "mtp_bridge"
    assert cfg["assistant_layer_scalar_mode"] == "layer_output_scale"
    assert cfg["standalone_text_inference_supported"] is False
    assert cfg["layer_kinds"] == ["sliding_attention_q_only_k_eq_v", "full_attention_q_only_k_eq_v"]
    assert cfg["layer_q_dim"] == [8, 16]
    assert cfg["layer_q_norm_dim"] == [4, 8]
    assert cfg["layer_q_head_dim"] == [4, 8]
    assert cfg["layer_k_head_dim"] == [4, 8]
    assert cfg["layer_v_head_dim"] == [4, 8]
    assert cfg["layer_rotary_dim"] == [4, 8]
    assert "assistant.pre_projection" in names
    assert "assistant.post_projection" in names
    assert "layer.0.wq" in names
    assert "layer.0.q_norm" in names
    assert "layer.0.wk" not in names
    assert "layer.0.wv" not in names


def test_kimi_vl_safetensors_to_bump_dry_run_maps_text_decoder(tmp_path: Path) -> None:
    torch, st = _require_torch_safetensors()
    checkpoint = tmp_path / "kimi_vl"
    out = tmp_path / "out_kimi_vl"
    checkpoint.mkdir()
    out.mkdir()

    config = {
        "architectures": ["KimiVLForConditionalGeneration"],
        "model_type": "kimi_vl",
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "intermediate_size": 16,
            "moe_intermediate_size": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 32,
            "max_position_embeddings": 128,
            "kv_lora_rank": 4,
            "q_lora_rank": None,
            "qk_nope_head_dim": 2,
            "qk_rope_head_dim": 2,
            "v_head_dim": 2,
            "n_shared_experts": 1,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.446,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "rope_theta": 800000.0,
            "tie_word_embeddings": False,
        },
        "vision_config": {
            "model_type": "moonvit",
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "patch_size": 14,
        },
    }
    (checkpoint / "config.json").write_text(json.dumps(config) + "\n", encoding="utf-8")

    tensors = {
        "language_model.model.embed_tokens.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "language_model.model.norm.weight": torch.ones(8, dtype=torch.float32),
        "language_model.lm_head.weight": torch.randn(32, 8, dtype=torch.bfloat16),
    }
    for layer in range(2):
        pfx = f"language_model.model.layers.{layer}"
        tensors.update(
            {
                f"{pfx}.input_layernorm.weight": torch.ones(8, dtype=torch.float32),
                f"{pfx}.post_attention_layernorm.weight": torch.ones(8, dtype=torch.float32),
                f"{pfx}.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
                f"{pfx}.self_attn.kv_a_proj_with_mqa.weight": torch.randn(6, 8, dtype=torch.bfloat16),
                f"{pfx}.self_attn.kv_a_layernorm.weight": torch.ones(4, dtype=torch.float32),
                f"{pfx}.self_attn.kv_b_proj.weight": torch.randn(8, 4, dtype=torch.bfloat16),
                f"{pfx}.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
            }
        )
    tensors.update(
        {
            "language_model.model.layers.0.mlp.gate_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
            "language_model.model.layers.0.mlp.up_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
            "language_model.model.layers.0.mlp.down_proj.weight": torch.randn(8, 16, dtype=torch.bfloat16),
            "language_model.model.layers.1.mlp.gate.weight": torch.randn(2, 8, dtype=torch.float32),
            "language_model.model.layers.1.mlp.gate.e_score_correction_bias": torch.randn(2, dtype=torch.float32),
            "language_model.model.layers.1.mlp.shared_experts.gate_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
            "language_model.model.layers.1.mlp.shared_experts.up_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
            "language_model.model.layers.1.mlp.shared_experts.down_proj.weight": torch.randn(8, 4, dtype=torch.bfloat16),
        }
    )
    for expert in range(2):
        tensors.update(
            {
                f"language_model.model.layers.1.mlp.experts.{expert}.gate_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
                f"language_model.model.layers.1.mlp.experts.{expert}.up_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
                f"language_model.model.layers.1.mlp.experts.{expert}.down_proj.weight": torch.randn(8, 4, dtype=torch.bfloat16),
            }
        )
    st.save_file(tensors, checkpoint / "model.safetensors")

    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "auto",
            "--dry-run",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    names = {entry["name"] for entry in manifest["entries"]}
    entries = {entry["name"]: entry for entry in manifest["entries"]}

    assert manifest["model"] == "kimi_vl"
    assert manifest["template"]["name"] == "kimi_vl"
    assert manifest["config"]["layer_kinds"] == ["mla_dense_mlp", "mla_moe"]
    assert manifest["config"]["rotary_dim"] == 2
    assert manifest["config"]["mla_q_head_dim"] == 4
    assert manifest["config"]["layer_moe_policy"] == ["none", "routed_swiglu"]
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert entries["layer.1.moe_expert_gate"]["shape"] == [2, 4, 8]
    assert entries["layer.1.moe_expert_up"]["shape"] == [2, 4, 8]
    assert entries["layer.1.moe_expert_down"]["shape"] == [2, 8, 4]
    assert entries["layer.0.mla_kv_b_proj"]["dtype"] == "bf16"
    assert {
        "token_emb",
        "layer.0.mla_q_proj",
        "layer.0.mla_kv_a_proj",
        "layer.0.mla_kv_a_norm",
        "layer.0.mla_kv_b_proj",
        "layer.0.mlp_gate",
        "layer.1.moe_router",
        "layer.1.moe_router_bias",
        "layer.1.moe_expert_gate",
        "layer.1.moe_expert_up",
        "layer.1.moe_expert_down",
        "layer.1.moe_shared_gate",
        "final_ln_weight",
        "final_ln_bias",
        "output.weight",
    }.issubset(names)



def _write_tiny_qwen3vl_checkpoint(checkpoint: Path) -> None:
    torch, st = _require_torch_safetensors()
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3VLForConditionalGeneration"],
                "model_type": "qwen3_vl",
                "image_token_id": 151655,
                "vision_start_token_id": 151652,
                "vision_end_token_id": 151653,
                "tie_word_embeddings": False,
                "text_config": {
                    "model_type": "qwen3_vl_text",
                    "num_hidden_layers": 1,
                    "hidden_size": 8,
                    "intermediate_size": 16,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 4,
                    "vocab_size": 32,
                    "max_position_embeddings": 64,
                    "rope_theta": 5000000.0,
                    "rms_norm_eps": 1e-6,
                    "rope_scaling": {
                        "mrope_interleaved": True,
                        "mrope_section": [1, 1, 2],
                        "rope_type": "default",
                    },
                },
                "vision_config": {
                    "model_type": "qwen3_vl",
                    "depth": 1,
                    "hidden_size": 8,
                    "intermediate_size": 12,
                    "num_heads": 2,
                    "out_hidden_size": 8,
                    "patch_size": 2,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "num_position_embeddings": 4,
                    "deepstack_visual_indexes": [0],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (checkpoint / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_mean": [0.1, 0.2, 0.3],
                "image_std": [0.4, 0.5, 0.6],
                "min_pixels": 16,
                "max_pixels": 4096,
                "size": {"shortest_edge": 4},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_tiny_bpe_tokenizer(checkpoint, vocab_size=32)

    tensors = {
        "model.language_model.embed_tokens.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.input_layernorm.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.language_model.layers.0.post_attention_layernorm.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.v_proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.q_norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.k_norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(8, 16, dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "model.visual.patch_embed.proj.weight": torch.randn(8, 3, 2, 2, 2, dtype=torch.bfloat16),
        "model.visual.patch_embed.proj.bias": torch.randn(8, dtype=torch.bfloat16),
        "model.visual.pos_embed.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "model.visual.blocks.0.norm1.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.visual.blocks.0.norm1.bias": torch.zeros(8, dtype=torch.bfloat16),
        "model.visual.blocks.0.norm2.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.visual.blocks.0.norm2.bias": torch.zeros(8, dtype=torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(24, 8, dtype=torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.bias": torch.randn(24, dtype=torch.bfloat16),
        "model.visual.blocks.0.attn.proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.visual.blocks.0.attn.proj.bias": torch.randn(8, dtype=torch.bfloat16),
        "model.visual.blocks.0.mlp.linear_fc1.weight": torch.randn(12, 8, dtype=torch.bfloat16),
        "model.visual.blocks.0.mlp.linear_fc1.bias": torch.randn(12, dtype=torch.bfloat16),
        "model.visual.blocks.0.mlp.linear_fc2.weight": torch.randn(8, 12, dtype=torch.bfloat16),
        "model.visual.blocks.0.mlp.linear_fc2.bias": torch.randn(8, dtype=torch.bfloat16),
        "model.visual.merger.norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.visual.merger.norm.bias": torch.zeros(8, dtype=torch.bfloat16),
        "model.visual.merger.linear_fc1.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "model.visual.merger.linear_fc1.bias": torch.randn(32, dtype=torch.bfloat16),
        "model.visual.merger.linear_fc2.weight": torch.randn(8, 32, dtype=torch.bfloat16),
        "model.visual.merger.linear_fc2.bias": torch.randn(8, dtype=torch.bfloat16),
        "model.visual.deepstack_merger_list.0.norm.weight": torch.ones(32, dtype=torch.bfloat16),
        "model.visual.deepstack_merger_list.0.norm.bias": torch.zeros(32, dtype=torch.bfloat16),
        "model.visual.deepstack_merger_list.0.linear_fc1.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "model.visual.deepstack_merger_list.0.linear_fc1.bias": torch.randn(32, dtype=torch.bfloat16),
        "model.visual.deepstack_merger_list.0.linear_fc2.weight": torch.randn(8, 32, dtype=torch.bfloat16),
        "model.visual.deepstack_merger_list.0.linear_fc2.bias": torch.randn(8, dtype=torch.bfloat16),
    }
    st.save_file(tensors, checkpoint / "model.safetensors")


def test_qwen3vl_safetensors_auto_text_ignores_vision(tmp_path: Path) -> None:
    _require_torch_safetensors()
    checkpoint = tmp_path / "qwen3vl"
    out = tmp_path / "out_qwen3vl_text"
    out.mkdir()
    _write_tiny_qwen3vl_checkpoint(checkpoint)

    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "auto",
            "--dry-run",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    names = [entry["name"] for entry in manifest["entries"]]
    assert manifest["model"] == "qwen3vl"
    assert manifest["config"]["mrope_sections"] == [1, 1, 2, 0]
    assert manifest["config"]["mrope_interleaved"] is True
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert any(row["reason"] == "vision_tower_not_in_decoder_pass" for row in audit["ignored_source_tensors"])
    assert "layer.0.q_norm" in names
    assert "layer.0.k_norm" in names
    assert "output.weight" in names
    assert manifest["config"]["tie_word_embeddings"] is False
    assert manifest["config"]["num_deepstack_layers"] == 1
    assert manifest["config"]["decoder_norm_storage_boundary"] == "bf16"
    assert manifest["config"]["decoder_norm_reduction_policy"] == "pytorch_avx2_cascade_exact"
    assert manifest["config"]["decoder_qk_norm_reduction_policy"] == "pytorch_avx2_cascade_exact"
    assert manifest["config"]["decoder_prefill_projection_storage_boundary"] == "bf16"
    assert manifest["config"]["decoder_projection_reduction_policy"] == "pytorch_onednn_brgemm_exact"
    assert manifest["config"]["decoder_residual_storage_boundary"] == "bf16"
    assert manifest["config"]["decoder_mrope_storage_boundary"] == "pytorch_bf16_exact"
    assert manifest["config"]["decoder_swiglu_storage_boundary"] == "pytorch_bf16_exact"
    assert manifest["config"]["decode_kv_cache_dtype"] == "bf16"
    assert "decoder_decode_projection_storage_boundary" not in manifest["config"]

    real_out = tmp_path / "out_qwen3vl_text_real"
    real_out.mkdir()
    subprocess.run(
        [
            sys.executable, str(script),
            "--checkpoint", str(checkpoint),
            "--output", str(real_out / "weights.bump"),
            "--config-out", str(real_out / "config.json"),
            "--manifest-out", str(real_out / "weights_manifest.json"),
            "--arch", "auto",
        ],
        check=True,
    )
    real_manifest = json.loads((real_out / "weights_manifest.json").read_text(encoding="utf-8"))
    preview_offsets = {entry["name"]: entry["file_offset"] for entry in manifest["entries"]}
    real_offsets = {entry["name"]: entry["file_offset"] for entry in real_manifest["entries"]}
    assert preview_offsets == real_offsets
    assert (real_out / "weights.bump").stat().st_size > 0

    build_ir = Path("version/v8/scripts/build_ir_v8.py")
    lowered = out / "lowered_text.json"
    call = out / "call_text.json"
    layout = out / "layout_text.json"
    subprocess.run(
        [
            sys.executable, str(build_ir),
            "--manifest", str(out / "weights_manifest.json"),
            "--mode", "decode",
            "--output", str(out / "ir1_text.json"),
            "--layout-output", str(layout),
            "--lowered-output", str(lowered),
            "--call-output", str(call),
            "--context-len", "4",
        ],
        check=True,
    )
    text_ops = json.loads(lowered.read_text(encoding="utf-8"))["operations"]
    layer0_projection_ops = {
        op["op"]: op["kernel"] for op in text_ops
        if op.get("layer") == 0 and op.get("op") in {"q_proj", "k_proj", "v_proj"}
    }
    assert layer0_projection_ops == {
        "q_proj": "gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage",
        "k_proj": "gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage",
        "v_proj": "gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage",
    }
    rope_op = next(op for op in text_ops if op.get("layer") == 0 and op.get("op") == "rope_qk")
    assert rope_op["kernel"] == "mrope_qk_text_imrope_bf16_pytorch_storage"
    assert rope_op["resolved_contract"]["resolved_contract_id"] == (
        "text_imrope_bf16_input_pytorch_bf16_compute_bf16_output"
    )
    layer0_norm_ops = {
        op["op"]: op["kernel"] for op in text_ops
        if op.get("layer") == 0 and op.get("op") in {"rmsnorm", "qk_norm"}
    }
    assert layer0_norm_ops == {
        "rmsnorm": "rmsnorm_forward_pytorch_bf16_storage",
        "qk_norm": "qk_norm_forward_pytorch_bf16_storage",
    }
    attention_op = next(
        op for op in text_ops if op.get("layer") == 0 and op.get("op") == "attn"
    )
    assert attention_op["kernel"] == (
        "attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract"
    )
    assert attention_op["required_contract"]["tensor.kv.dtype"] == "bf16"
    cache_store = next(
        op for op in text_ops if op.get("layer") == 0 and op.get("op") == "kv_cache_store"
    )
    assert cache_store["kernel"] == "kv_cache_store_bf16"
    layout_doc = json.loads(layout.read_text(encoding="utf-8"))
    kv_cache = next(
        item
        for item in layout_doc["memory"]["activations"]["buffers"]
        if item["name"] == "kv_cache"
    )
    assert kv_cache["dtype"] == "bf16"
    assert not any(op.get("op") == "qkv_proj" for op in text_ops)

    prefill_lowered = out / "lowered_text_prefill.json"
    subprocess.run(
        [
            sys.executable, str(build_ir),
            "--manifest", str(out / "weights_manifest.json"),
            "--mode", "prefill",
            "--output", str(out / "ir1_text_prefill.json"),
            "--layout-output", str(out / "layout_text_prefill.json"),
            "--lowered-output", str(prefill_lowered),
            "--call-output", str(out / "call_text_prefill.json"),
            "--context-len", "4",
        ],
        check=True,
    )
    prefill_ops = json.loads(prefill_lowered.read_text(encoding="utf-8"))["operations"]
    prefill_attention = next(
        op for op in prefill_ops if op.get("layer") == 0 and op.get("op") == "attn"
    )
    assert prefill_attention["kernel"] == (
        "attention_forward_causal_head_major_gqa_prefill_full_bf16cache_pytorch_contract"
    )
    assert prefill_attention["required_contract"]["tensor.kv.dtype"] == "bf16"
    calls = json.loads((out / "call_text_prefill.json").read_text())["operations"]
    attention = next(i for i, op in enumerate(calls) if op["op"] == "attn")
    assert calls[attention]["prefill_history_scope"] == "prior_cache"
    assert calls[attention - 1]["function"] == "kv_cache_store_batch_bf16"
    assert any(op.get("kernel") == "kv_cache_store_batch_bf16" for op in prefill_ops)


def test_qwen3vl_safetensors_vision_maps_temporal_patch_split(tmp_path: Path) -> None:
    _require_torch_safetensors()
    checkpoint = tmp_path / "qwen3vl"
    out = tmp_path / "out_qwen3vl_vision"
    out.mkdir()
    _write_tiny_qwen3vl_checkpoint(checkpoint)

    script = Path("version/v8/scripts/convert_safetensors_to_bump_v8.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(out / "weights.bump"),
            "--config-out",
            str(out / "config.json"),
            "--manifest-out",
            str(out / "weights_manifest.json"),
            "--arch",
            "qwen3_vl_vision",
        ],
        check=True,
    )

    manifest = json.loads((out / "weights_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "conversion_audit.json").read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in manifest["entries"]}
    assert manifest["model"] == "qwen3_vl_vision"
    assert manifest["config"]["deepstack_layer_indices"] == [0]
    assert manifest["config"]["projector_total_out_dim"] == 16
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert entries["v.patch_embd.weight"]["shape"] == [8, 12]
    assert entries["v.patch_embd.weight.1"]["shape"] == [8, 12]
    assert entries["v.patch_embd.weight"]["transform"] == "qwen3vl_patch_temporal_0"
    assert entries["v.patch_embd.weight.1"]["transform"] == "qwen3vl_patch_temporal_1"
    assert entries["v.patch_embd.weight"]["size"] == 8 * 12 * 2
    assert entries["v.position_embd.weight"]["dtype"] == "fp32"
    assert entries["v.deepstack.0.fc1.weight"]["shape"] == [32, 32]
    assert "model.visual.patch_embed.proj.weight" in audit["source_to_targets"]
    assert audit["source_to_targets"]["model.visual.patch_embed.proj.weight"] == [
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
    ]
    assert manifest["config"]["rope_layout"] == "multi_section_2d"
    assert manifest["config"]["vision_mrope_n_dims"] == 4
    assert manifest["config"]["vision_mrope_sections"] == [1, 1, 0, 0]
    assert manifest["config"]["vision_mrope_storage_boundary"] == "bf16"
    assert manifest["config"]["position_interpolation_policy"] == "align_corners_bilinear"
    assert manifest["config"]["vision_position_storage_boundary"] == "bf16"
    assert manifest["config"]["vision_layernorm_storage_boundary"] == "bf16"
    assert manifest["config"]["vision_layernorm_reduction_policy"] == "pytorch_welford_exact"
    assert manifest["config"]["vision_projection_storage_boundary"] == "bf16"
    assert manifest["config"]["vision_attention_storage_boundary"] == "bf16"
    assert manifest["config"]["vision_residual_storage_boundary"] == "bf16"
    assert manifest["config"]["vision_activation_storage_boundary"] == "bf16"
    assert manifest["config"]["vision_patch_projection_reduction_policy"] == "pytorch_onednn_conv3d_exact"
    assert (out / "weights.bump").stat().st_size > 0

    build_ir = Path("version/v8/scripts/build_ir_v8.py")
    codegen = Path("version/v8/scripts/codegen_v8.py")
    lowered = out / "lowered_vision.json"
    call = out / "lowered_vision_call.json"
    layout = out / "layout_vision.json"
    generated_c = out / "generated_vision.c"
    subprocess.run(
        [
            sys.executable,
            str(build_ir),
            "--manifest",
            str(out / "weights_manifest.json"),
            "--mode",
            "prefill",
            "--output",
            str(out / "ir1_vision.json"),
            "--layout-output",
            str(layout),
            "--lowered-output",
            str(lowered),
            "--call-output",
            str(call),
            "--context-len",
            "4",
        ],
        check=True,
    )
    lowered_ops = json.loads(lowered.read_text(encoding="utf-8"))["operations"]
    kernels_by_op = {op["op"]: op.get("kernel") for op in lowered_ops}
    assert kernels_by_op["position_embeddings"] == "position_embeddings_add_tiled_2d_align_corners_bf16"
    call_ops = json.loads(call.read_text(encoding="utf-8"))["operations"]
    position_call = next(op for op in call_ops if op["op"] == "position_embeddings")
    assert position_call["function"] == "position_embeddings_add_tiled_2d_align_corners_bf16"
    assert position_call["resolved_contract"]["resolved_contract_id"] == "bf16_tiled_2d_align_corners_rne_residual"
    assert position_call["resolved_contract"]["kernel_id"] == "position_embeddings_add_tiled_2d_align_corners_bf16"
    rope_call = next(op for op in call_ops if op["op"] == "rope_qk")
    rope_args = {arg["name"]: arg["expr"] for arg in rope_call["args"]}
    assert rope_call["function"] == "mrope_qk_vision_bf16_pytorch_storage"
    assert rope_call["resolved_contract"]["resolved_contract_id"] == "vision_mrope_pytorch_mkl_fp32_input_fp32_compute_bf16_output"
    assert rope_call["resolved_contract"]["kernel_id"] == "mrope_qk_vision_bf16_pytorch_storage"
    assert rope_args["n_dims"] == "4"
    assert [rope_args[f"section_{i}"] for i in range(4)] == ["1", "1", "0", "0"]
    assert kernels_by_op["patch_projection_image"] == "patch_projection_image_bf16_pytorch_onednn_conv3d_storage"
    assert "patchify" not in kernels_by_op
    assert "patch_proj" not in kernels_by_op
    assert "patch_proj_aux" not in kernels_by_op
    assert "add_stream" not in kernels_by_op
    assert "patch_bias_add" not in kernels_by_op
    patch_projection_call = next(
        op for op in call_ops if op["op"] == "patch_projection_image"
    )
    assert patch_projection_call["function"] == "patch_projection_image_bf16_pytorch_onednn_conv3d_storage"
    assert patch_projection_call["resolved_contract"]["resolved_contract_id"] == "patch_projection_bf16_pytorch_onednn_conv3d_storage"
    assert patch_projection_call["resolved_contract"]["kernel_id"] == "patch_projection_image_bf16_pytorch_onednn_conv3d_storage"
    assert [
        checkpoint["id"]
        for checkpoint in patch_projection_call["semantic_checkpoints"]
    ] == ["vision.frontend.patch_bias.output"]
    for op_name in (
        "qkv_packed_proj",
        "out_proj",
        "mlp_up",
        "mlp_down",
        "projector_fc1",
        "projector_fc2",
    ):
        assert kernels_by_op[op_name] == "gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage", op_name

    subprocess.run(
        [
            sys.executable,
            str(codegen),
            "--ir",
            str(call),
            "--layout",
            str(layout),
            "--output",
            str(generated_c),
        ],
        check=True,
    )
    generated = generated_c.read_text(encoding="utf-8")
    assert "patch_projection_image_bf16_pytorch_onednn_conv3d_storage(" in generated
    assert "gemm_nt_bf16(" not in generated
    assert "gemm_naive_parallel(" not in generated
    assert "gemm_blocked_serial(" not in generated

    native_manifest = json.loads(
        (out / "weights_manifest.json").read_text(encoding="utf-8")
    )
    converter = _load_converter()
    converter._apply_vision_numerics_profile(
        native_manifest["config"], "qwen3_vl_vision", "native"
    )
    native_manifest_path = out / "weights_manifest_native.json"
    native_manifest_path.write_text(
        json.dumps(native_manifest, indent=2) + "\n", encoding="utf-8"
    )
    native_lowered = out / "lowered_vision_native.json"
    native_call = out / "lowered_vision_native_call.json"
    subprocess.run(
        [
            sys.executable,
            str(build_ir),
            "--manifest",
            str(native_manifest_path),
            "--mode",
            "prefill",
            "--output",
            str(out / "ir1_vision_native.json"),
            "--layout-output",
            str(out / "layout_vision_native.json"),
            "--lowered-output",
            str(native_lowered),
            "--call-output",
            str(native_call),
            "--context-len",
            "4",
        ],
        check=True,
    )
    native_calls = json.loads(native_call.read_text(encoding="utf-8"))["operations"]
    native_functions = {op.get("function") for op in native_calls}
    assert "patch_projection_image_bf16_native_storage" in native_functions
    rope = next(op for op in native_calls if op["op"] == "rope_qk")
    contract = rope["resolved_contract"]
    assert contract["kernel_id"] == "mrope_qk_vision_bf16_storage"
    assert contract["resolved_contract_id"] == "vision_mrope_fp32_input_fp32_compute_bf16_output"
    assert rope["function"] == contract["function"] == "mrope_qk_vision_bf16_storage_parallel_dispatch"
    assert "gemm_nt_bf16_native_bf16_storage" in native_functions
    assert (
        "attention_forward_full_head_major_gqa_sdpa_bf16_storage"
        in native_functions
    )
    assert "gelu_erf_bf16_storage" in native_functions
    assert not any(
        function
        and any(marker in function for marker in ("onednn", "mkl", "amx", "sleef"))
        for function in native_functions
    )


_RWKV7_NUM_LAYERS = 24

# RWKV-7 1.5B checkpoint inventory, declared independently of the model map so
# the importer contract is checked against the published tensor layout rather
# than against itself. The real ``rwkv-kernels`` index is untracked and may be
# absent, so the tests synthesize the headers from these names.
_RWKV7_GLOBAL_TENSORS = (
    "head.weight",
    "rwkv7.emb.weight",
    "rwkv7.ln_out.weight",
    "rwkv7.ln_out.bias",
)
_RWKV7_LAYER0_TENSORS = (
    "rwkv7.blocks.0.ln0.weight",
    "rwkv7.blocks.0.ln0.bias",
)
_RWKV7_LAYER_SUFFIXES = (
    "ln1.weight",
    "ln1.bias",
    "ln2.weight",
    "ln2.bias",
    "att.receptance.weight",
    "att.key.weight",
    "att.value.weight",
    "att.output.weight",
    "att.ln_x.weight",
    "att.ln_x.bias",
    "att.x_r",
    "att.x_w",
    "att.x_k",
    "att.x_v",
    "att.x_a",
    "att.x_g",
    "att.w0",
    "att.w1",
    "att.w2",
    "att.a0",
    "att.a1",
    "att.a2",
    "att.g1",
    "att.g2",
    "att.v0",
    "att.v1",
    "att.v2",
    "att.k_k",
    "att.k_a",
    "att.r_k",
    "ffn.x_k",
    "ffn.key.weight",
    "ffn.value.weight",
)


def _rwkv7_inventory_names(num_layers: int = _RWKV7_NUM_LAYERS) -> set[str]:
    names = set(_RWKV7_GLOBAL_TENSORS) | set(_RWKV7_LAYER0_TENSORS)
    for layer in range(num_layers):
        names.update(
            f"rwkv7.blocks.{layer}.{suffix}" for suffix in _RWKV7_LAYER_SUFFIXES
        )
    return names


def _rwkv7_headers(
    converter, names: set[str] | None = None
) -> dict[str, object]:
    shard = Path("model.safetensors")
    return {
        name: converter.HeaderTensor(name, "BF16", [], shard)
        for name in (names if names is not None else _rwkv7_inventory_names())
    }


def _load_build_ir():
    scripts = str((ROOT / "version" / "v8" / "scripts").resolve())
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    path = ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"
    spec = importlib.util.spec_from_file_location("build_ir_v8_rwkv7_contract_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_index_audit():
    path = ROOT / "version" / "v8" / "scripts" / "audit_safetensors_index_v8.py"
    spec = importlib.util.spec_from_file_location("audit_safetensors_index_v8_rwkv7_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_codegen():
    path = ROOT / "version" / "v8" / "scripts" / "codegen_v8.py"
    spec = importlib.util.spec_from_file_location("codegen_v8_rwkv7_prefill_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_rwkv7_contract_covers_1p5b_inventory() -> None:
    converter = _load_converter()
    names = _rwkv7_inventory_names()
    assert len(names) == 798
    headers = _rwkv7_headers(converter, names)

    refs = converter._refs_from_safetensors_contract(
        "rwkv7", {"num_layers": _RWKV7_NUM_LAYERS}, headers
    )
    assert refs is not None
    assert len(refs) == 798
    targets = [ref.ck_name for ref in refs]
    assert len(set(targets)) == len(targets) == 798
    consumed = {src for ref in refs for src in ref.source_names}
    assert consumed == names

    target_set = set(targets)
    assert {"token_emb", "final_ln_weight", "final_ln_bias", "lm_head"} <= target_set
    assert "rwkv7.blocks.0.ln0.weight" in target_set
    assert "rwkv7.blocks.0.ln0.bias" in target_set
    assert "rwkv7.blocks.1.ln0.weight" not in target_set
    assert "rwkv7.blocks.23.att.r_k" in target_set


def test_rwkv7_weight_aliases_bind_every_indexed_weight() -> None:
    converter = _load_converter()
    build_ir = _load_build_ir()
    refs = converter._refs_from_safetensors_contract(
        "rwkv7", {"num_layers": _RWKV7_NUM_LAYERS}, _rwkv7_headers(converter)
    )
    assert refs is not None
    manifest_names = {ref.ck_name for ref in refs}

    rwkv7_ops = [
        op for op in build_ir.TEMPLATE_OP_WEIGHTS if str(op).startswith("rwkv7_")
    ]
    assert "rwkv7_ln0" in rwkv7_ops
    for op in rwkv7_ops:
        for weight_key in build_ir.TEMPLATE_OP_WEIGHTS[op]:
            patterns = build_ir.WEIGHT_PATTERNS.get(weight_key, [weight_key])
            for layer in (0, 1, 23):
                candidates = [
                    pattern.replace("{L}", str(layer)) for pattern in patterns
                ]
                assert any(
                    candidate in manifest_names for candidate in candidates
                ), f"{op}.{weight_key} does not bind at layer {layer}: {candidates}"

    assert build_ir.TEMPLATE_TO_KERNEL_OP["rwkv7_ln0"] == "layernorm"
    assert build_ir.OP_DATAFLOW["rwkv7_ln0"]["inputs"] == {"input": "main_stream"}


def test_rwkv7_config_builder_derives_layer_kinds(tmp_path: Path) -> None:
    converter = _load_converter()
    hf_config = {
        "model_type": "rwkv7",
        "num_hidden_layers": 24,
        "hidden_size": 2048,
        "num_heads": 32,
        "head_size": 64,
        "hidden_ratio": 4,
        "vocab_size": 65536,
        "context_length": 4096,
        "decay_rank": 32,
        "key_rank": 32,
        "value_rank": 32,
        "gate_rank": 32,
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_config), encoding="utf-8")

    config = converter._build_config(tmp_path, "rwkv7", None)

    assert config["num_layers"] == 24
    assert config["embed_dim"] == 2048
    assert config["num_heads"] == 32
    assert config["head_dim"] == 64
    assert config["intermediate_size"] == 8192
    assert config["layer_kinds"] == ["layer_0"] + ["layer_gt0"] * 23
    assert config["tie_word_embeddings"] is False
    assert config["decay_rank"] == 32
    assert config["rms_eps"] == 1e-5


def test_rwkv7_config_builder_normalizes_upstream_rank_and_norm_names(
    tmp_path: Path,
) -> None:
    converter = _load_converter()
    hf_config = {
        "model_type": "rwkv7",
        "num_hidden_layers": 24,
        "hidden_size": 2048,
        "num_attention_heads": 32,
        "head_dim": 64,
        "hidden_ratio": 4,
        "vocab_size": 65536,
        "context_length": 4096,
        "layer_norm_epsilon": 2e-5,
        "hidden_act": "sqrelu",
        "decay_low_rank_dim": 96,
        "a_low_rank_dim": 96,
        "v_low_rank_dim": 64,
        "gate_low_rank_dim": 256,
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_config), encoding="utf-8")

    config = converter._build_config(tmp_path, "rwkv7", None)

    assert config["decay_rank"] == 96
    assert config["key_rank"] == 96
    assert config["value_rank"] == 64
    assert config["gate_rank"] == 256
    assert config["head_dim"] == 64
    assert config["layer_norm_eps"] == 2e-5
    assert config["rms_eps"] == 2e-5
    assert config["activation"] == "squared_relu"


def test_rwkv7_config_builder_derives_ranks_from_tensor_shapes(
    tmp_path: Path,
) -> None:
    converter = _load_converter()
    hf_config = {
        "model_type": "rwkv7",
        "num_hidden_layers": 2,
        "hidden_size": 16,
        "head_size": 4,
        "num_heads": 4,
        "hidden_ratio": 4,
        "vocab_size": 16,
        "context_length": 4096,
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_config), encoding="utf-8")

    def header(name: str, shape: tuple[int, ...]):
        return converter.HeaderTensor(
            name, "BF16", list(shape), Path("model.safetensors")
        )

    headers = {}
    ranks = {"w": 6, "a": 7, "v": 5, "g": 9}
    for layer in range(2):
        for suffix, rank in ranks.items():
            headers[f"rwkv7.blocks.{layer}.att.{suffix}1"] = header(
                f"rwkv7.blocks.{layer}.att.{suffix}1", (16, rank)
            )
            headers[f"rwkv7.blocks.{layer}.att.{suffix}2"] = header(
                f"rwkv7.blocks.{layer}.att.{suffix}2", (rank, 16)
            )

    config = converter._build_config(tmp_path, "rwkv7", None, headers)

    assert config["decay_rank"] == 6
    assert config["key_rank"] == 7
    assert config["value_rank"] == 5
    assert config["gate_rank"] == 9


def test_rwkv7_config_builder_rejects_rank_shape_mismatch(tmp_path: Path) -> None:
    converter = _load_converter()
    hf_config = {
        "model_type": "rwkv7",
        "num_hidden_layers": 2,
        "hidden_size": 16,
        "head_size": 4,
        "num_heads": 4,
        "hidden_ratio": 4,
        "vocab_size": 16,
        "context_length": 4096,
        "decay_rank": 6,
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_config), encoding="utf-8")
    headers = {
        "rwkv7.blocks.0.att.w1": converter.HeaderTensor(
            "rwkv7.blocks.0.att.w1", "BF16", [16, 7], Path("model.safetensors")
        ),
        "rwkv7.blocks.0.att.w2": converter.HeaderTensor(
            "rwkv7.blocks.0.att.w2", "BF16", [7, 16], Path("model.safetensors")
        ),
    }

    with pytest.raises(SystemExit, match="decay_rank"):
        converter._build_config(tmp_path, "rwkv7", None, headers)


def test_rwkv7_tokenizer_contract_declares_world_trie(tmp_path: Path) -> None:
    converter = _load_converter()
    _write_rwkv7_synthetic_tokenizer(tmp_path, 4)

    payloads, contract, _special = converter._tokenizer_payloads_from_json(
        tmp_path, 4
    )

    assert contract is not None
    assert contract["tokenizer_type"] == "rwkv_world_trie"
    assert contract["backend"] == "rwkv_world_trie"
    assert contract["vocab_source_type"] == "wordpiece"
    payload_names = {name for name, *_rest in payloads}
    assert {"vocab_offsets", "vocab_strings"} <= payload_names


def _rwkv7_full_byte_vocab(*, omit_byte: int | None = None) -> dict[str, int]:
    converter = _load_converter()
    decoder = converter._rwkv_world_byte_decoder()
    encoder = {byte: character for character, byte in decoder.items()}
    tokens = ["<|endoftext|>"] + [
        encoder[byte] for byte in range(256) if byte != omit_byte
    ]
    return {token: index for index, token in enumerate(tokens)}


def _write_rwkv7_tokenizer_document(tmp_path: Path, vocab: dict[str, int]) -> None:
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({
            "normalizer": None,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "use_regex": False,
            },
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "WordPiece",
                "unk_token": "<|endoftext|>",
                "continuing_subword_prefix": "",
                "vocab": vocab,
            },
        }),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"backend": "rwkv_world_trie"}), encoding="utf-8"
    )


def test_rwkv7_tokenizer_validation_accepts_full_byte_vocab(tmp_path: Path) -> None:
    converter = _load_converter()
    vocab = _rwkv7_full_byte_vocab()
    _write_rwkv7_tokenizer_document(tmp_path, vocab)

    payloads, contract, _special = converter._tokenizer_payloads_from_json(
        tmp_path, len(vocab)
    )
    assert contract is not None
    assert contract["tokenizer_type"] == "rwkv_world_trie"
    assert {name for name, *_rest in payloads} >= {"vocab_offsets", "vocab_strings"}


def test_rwkv7_tokenizer_validation_rejects_missing_singleton_byte(
    tmp_path: Path,
) -> None:
    converter = _load_converter()
    vocab = _rwkv7_full_byte_vocab(omit_byte=0x00)
    _write_rwkv7_tokenizer_document(tmp_path, vocab)

    with pytest.raises(SystemExit, match="missing singleton bytes"):
        converter._tokenizer_payloads_from_json(tmp_path, len(vocab))


def test_rwkv7_tokenizer_validation_rejects_non_bytelevel_piece(
    tmp_path: Path,
) -> None:
    converter = _load_converter()
    vocab = {"<|endoftext|>": 0, "A": 1, "\u2603": 2}
    _write_rwkv7_tokenizer_document(tmp_path, vocab)

    with pytest.raises(SystemExit, match="not ByteLevel encoded"):
        converter._tokenizer_payloads_from_json(tmp_path, len(vocab))


def test_rwkv7_tokenizer_validation_rejects_prefix_rank_inversion(
    tmp_path: Path,
) -> None:
    converter = _load_converter()
    # "A" (id 2) is a proper prefix of "AB" (id 1); the reference "highest id"
    # rule would stop at "A", so greedy longest-match is not equivalent.
    vocab = {"<|endoftext|>": 0, "AB": 1, "A": 2}
    _write_rwkv7_tokenizer_document(tmp_path, vocab)

    with pytest.raises(SystemExit, match="longest-match encoding"):
        converter._tokenizer_payloads_from_json(tmp_path, len(vocab))


def test_rwkv7_circuit_declares_ln0_header_and_provider_contracts() -> None:
    circuit_path = ROOT / "version" / "v8" / "circuits" / "rwkv7.json"
    circuit = json.loads(circuit_path.read_text(encoding="utf-8"))
    header = circuit["block_types"]["decoder"]["header"]
    assert any(
        isinstance(op, dict) and op.get("op") == "rwkv7_ln0" for op in header
    )

    requirements = circuit["contract"]["provider_numerical_requirements"]
    for op in (
        "rwkv7_time_mix_shifts",
        "rwkv7_lora_gates",
        "rwkv7_vgate_produce",
        "rwkv7_vgate_vmix",
        "rwkv7_kk_factor",
        "rwkv7_norm_kk",
        "rwkv7_scale_k",
        "rwkv7_wkv_decode",
        "rwkv7_channelmix_decode",
    ):
        accepted = requirements[op]
        if isinstance(accepted, str):
            accepted = [accepted]
        assert accepted and all(item.startswith("rwkv7_") for item in accepted), op


def test_optional_provider_output_ports_are_null_bound_when_circuit_omits_them() -> None:
    build_ir = _load_build_ir()
    validated = {
        "interface_validation": {
            "status": "validated",
            "outputs": {"v_out": "v_mix_vec", "v_first_out": "v_first"},
        }
    }
    declared = build_ir._declared_provider_output_ports(validated)
    assert declared == {"v_out", "v_first_out"}
    assert build_ir._kernel_output_is_null_bound(
        {"name": "v_gate", "consumption": "optional"}, declared
    )
    assert not build_ir._kernel_output_is_null_bound(
        {"name": "v_out", "consumption": "required"}, declared
    )
    assert not build_ir._kernel_output_is_null_bound(
        {"name": "v_gate", "consumption": "required"}, declared
    )

    legacy = {"graph_slots": {"outputs": {"out": "next"}}}
    legacy_declared = build_ir._declared_provider_output_ports(legacy)
    assert legacy_declared == {"out"}
    assert build_ir._kernel_output_is_null_bound(
        {"name": "rstd", "consumption": "optional"}, legacy_declared
    )

    undeclared = build_ir._declared_provider_output_ports({})
    assert undeclared is None
    assert not build_ir._kernel_output_is_null_bound(
        {"name": "rstd", "consumption": "optional"}, undeclared
    )


def test_rwkv7_kernel_weight_ports_are_bound() -> None:
    build_ir = _load_build_ir()
    circuit = json.loads(
        (ROOT / "version" / "v8" / "circuits" / "rwkv7.json").read_text(
            encoding="utf-8"
        )
    )
    circuit_kernels = circuit.get("kernels", {})
    kernel_map_dir = ROOT / "version" / "v8" / "kernel_maps"

    checked = 0
    for op, weight_keys in build_ir.TEMPLATE_OP_WEIGHTS.items():
        if not str(op).startswith("rwkv7_") or not weight_keys:
            continue
        kernel_op = build_ir.TEMPLATE_TO_KERNEL_OP.get(op)
        if kernel_op in (None, "matmul"):
            # matmul providers bind the single manifest matrix through
            # ``_first_weight``; no per-port name mapping is required.
            continue
        candidates = [
            circuit_kernels.get(op),
            f"{kernel_op}_f32",
            kernel_op,
            "layernorm_forward",
        ]
        kernel_path = next(
            (
                kernel_map_dir / f"{name}.json"
                for name in candidates
                if name and (kernel_map_dir / f"{name}.json").exists()
            ),
            None,
        )
        assert kernel_path is not None, f"no kernel map for {op} ({kernel_op})"
        kernel = json.loads(kernel_path.read_text(encoding="utf-8"))

        weight_ports = {
            weight["name"]
            for weight in kernel.get("weights", [])
            if isinstance(weight, dict) and weight.get("name")
        }
        weight_ports.update(
            str(param["name"])
            for param in kernel.get("call_abi", {}).get("params", [])
            if str(param.get("source", "")).startswith("weight")
            and param.get("name")
        )
        for port in weight_ports:
            if port in {"_first_weight", "_bias"}:
                continue
            assert port in weight_keys or any(
                build_ir.WEIGHT_TO_KERNEL_INPUT.get(key) == port
                for key in weight_keys
            ), f"{op} cannot bind kernel weight port {port!r}: {weight_keys}"
            checked += 1
    assert checked >= 20


def test_rwkv7_providers_certify_every_declared_phase() -> None:
    build_ir = _load_build_ir()
    circuit = json.loads(
        (ROOT / "version" / "v8" / "circuits" / "rwkv7.json").read_text(
            encoding="utf-8"
        )
    )
    requirements = circuit["contract"]["provider_numerical_requirements"]
    kernel_maps = ROOT / "version" / "v8" / "kernel_maps"

    kernel_ops = {
        build_ir.TEMPLATE_TO_KERNEL_OP[op] for op in requirements
    }
    assert "rwkv7_wkv_decode" in kernel_ops

    checked = 0
    for kernel_op in sorted(kernel_ops):
        if not str(kernel_op).startswith("rwkv7_"):
            continue
        path = kernel_maps / f"{kernel_op}_f32.json"
        assert path.exists(), f"missing kernel map: {path}"
        kernel = json.loads(path.read_text(encoding="utf-8"))
        selection_phases = set(kernel["selection"]["phases"])
        capability_phases = set(kernel["numerical_capabilities"][0]["phases"])
        # The circuit declares decode and prefill for every RWKV-7 provider;
        # the selection gate only reads ``selection.phases``, so a capability
        # promoted for prefill must also be promoted for selection.
        assert {"decode", "prefill"} <= selection_phases, (kernel_op, selection_phases)
        assert selection_phases == capability_phases, (
            kernel_op,
            selection_phases,
            capability_phases,
        )
        checked += 1
    assert checked == 9


def test_rwkv7_prefill_uses_token_serial_decode_path() -> None:
    converter = _load_converter()
    build_ir = _load_build_ir()
    codegen = _load_codegen()
    circuit = json.loads(
        (ROOT / "version" / "v8" / "circuits" / "rwkv7.json").read_text(
            encoding="utf-8"
        )
    )
    contract = converter._safetensors_arch_contract("rwkv7")

    # T=1 RWKV-7 ops are reused token-serially; any other policy value makes
    # codegen take the generated batched-prefill path.
    assert circuit["flags"]["prefill_policy"] == "sequential_decode"
    assert contract["config"]["prefill_policy"] == "sequential_decode"
    assert (
        codegen._uses_generated_batched_prefill({"config": contract["config"]})
        is False
    )
    assert (
        codegen._uses_generated_batched_prefill({"config": circuit["flags"]})
        is False
    )
    assert (
        codegen._uses_generated_batched_prefill(
            {"config": {"prefill_policy": "batched"}}
        )
        is True
    )

    manifest: dict[str, object] = {"config": {}}
    build_ir._apply_prefill_policy_override(manifest, "sequential_decode")
    assert manifest["config"]["prefill_policy"] == "sequential_decode"


def test_rwkv7_circuit_uses_canonical_matmul_ports_and_alias_safe_residuals() -> None:
    circuit = json.loads(
        (ROOT / "version" / "v8" / "circuits" / "rwkv7.json").read_text(
            encoding="utf-8"
        )
    )
    projections = {
        "rwkv7_r_proj",
        "rwkv7_k_proj",
        "rwkv7_v_proj",
        "rwkv7_out_proj",
    }
    for ops in circuit["block_types"]["decoder"]["body"]["ops_by_kind"].values():
        for item in ops:
            if not isinstance(item, dict):
                continue
            op = item.get("op")
            if op in projections:
                slots = item["graph_slots"]
                assert set(slots["inputs"]) == {"A"}
                assert set(slots["outputs"]) == {"C"}
            if op == "residual_add":
                slots = item["graph_slots"]
                # ck_residual_add_token_major may alias input a, not input b.
                assert slots["inputs"]["a"] == "main_stream"
                assert slots["outputs"]["out"] == "main_stream"


def test_rwkv7_contract_expands_to_declared_index_inventory() -> None:
    converter = _load_converter()
    contract = converter._safetensors_arch_contract("rwkv7")
    assert contract["aliases"] == ["rwkv7"]
    assert contract["index_contract"] == {
        "tensor_count": 798,
        "shard_count": 4,
        "layer_count": _RWKV7_NUM_LAYERS,
    }
    assert len(contract["required_tensor_patterns"]) == 39
    assert len(contract["tensor_refs"]) == 39

    # The declared patterns must describe exactly the synthetic checkpoint
    # layout, so the 798/4/24 inventory is validated without the real index.
    expanded_patterns = {
        pattern.replace("{L}", str(layer))
        for pattern in contract["required_tensor_patterns"]
        for layer in (
            range(_RWKV7_NUM_LAYERS) if "{L}" in pattern else (0,)
        )
    }
    assert expanded_patterns == _rwkv7_inventory_names()

    headers = _rwkv7_headers(converter)
    refs = converter._refs_from_safetensors_contract(
        "rwkv7", {"num_layers": _RWKV7_NUM_LAYERS}, headers
    )
    assert refs is not None
    assert len(refs) == 798
    assert len({ref.ck_name for ref in refs}) == 798
    assert len({src for ref in refs for src in ref.source_names}) == 798

    by_name = {ref.ck_name: ref for ref in refs}
    assert by_name["token_emb"].source_names == ("rwkv7.emb.weight",)
    assert by_name["final_ln_weight"].source_names == ("rwkv7.ln_out.weight",)
    assert by_name["final_ln_bias"].source_names == ("rwkv7.ln_out.bias",)
    assert by_name["lm_head"].source_names == ("head.weight",)
    assert by_name["rwkv7.blocks.0.ln0.weight"].source_names == (
        "rwkv7.blocks.0.ln0.weight",
    )
    assert "rwkv7.blocks.1.ln0.weight" not in by_name


def test_rwkv7_index_audit_attributes_blocks_to_layers(tmp_path: Path) -> None:
    audit = _load_index_audit()

    # ``LAYER_RE`` accepts ``rwkv7.blocks.{L}`` in addition to ``layers.{L}``,
    # otherwise RWKV-7 indexes report ``layer_count = 0``.
    assert audit.LAYER_RE.search("rwkv7.blocks.12.att.r_k").group(1) == "12"
    assert audit.LAYER_RE.search("rwkv7.blocks.12.ffn.x_k").group(1) == "12"
    # Vision blocks are not decoder layers and must stay unmatched.
    assert audit.LAYER_RE.search("model.visual.blocks.12.attn.qkv.weight") is None

    assert audit._family("rwkv7.emb.weight") == "rwkv7_embedding"
    assert audit._family("rwkv7.ln_out.weight") == "rwkv7_final_norm"
    assert audit._family("rwkv7.blocks.3.att.r_k") == "rwkv7_attention"
    assert audit._family("rwkv7.blocks.3.ffn.x_k") == "rwkv7_channelmix"
    assert audit._family("rwkv7.blocks.3.ln1.weight") == "rwkv7_norm"
    assert audit._family("head.weight") == "head.weight"

    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "rwkv7.emb.weight": "model-00001-of-00004.safetensors",
                    "rwkv7.blocks.0.ln0.weight": "model-00001-of-00004.safetensors",
                    "rwkv7.blocks.0.att.r_k": "model-00001-of-00004.safetensors",
                    "rwkv7.blocks.23.att.r_k": "model-00004-of-00004.safetensors",
                    "head.weight": "model-00004-of-00004.safetensors",
                    "model.visual.blocks.12.attn.qkv.weight": (
                        "model-00004-of-00004.safetensors"
                    ),
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = audit.audit_index(index_path)
    assert report["layer_count"] == 2
    assert sorted(report["layers"]) == ["0", "23"]
    assert report["layers"]["0"]["families"] == {
        "rwkv7_attention": 1,
        "rwkv7_norm": 1,
    }
    assert report["tensor_count"] == 6
    assert report["shard_count"] == 2


@pytest.mark.parametrize("override,message", [
    ({"hidden_ratio": -1}, "hidden_ratio"),
    ({"hidden_ratio": 1.1}, "hidden_ratio"),
    ({"hidden_ratio": float("nan")}, "hidden_ratio"),
    ({"intermediate_size": 12, "hidden_ratio": 4}, "hidden_ratio"),
    ({"hidden_act": "silu"}, "squared_relu"),
    ({"tie_word_embeddings": True}, "untied"),
    ({"layer_norm_eps": 0}, "epsilon"),
    ({"layer_norm_eps": float("inf")}, "epsilon"),
    ({"decay_rank": 0}, "decay_rank"),
    ({"gate_rank": 1.5}, "gate_rank"),
    ({"head_size": 3}, "geometry"),
])
def test_rwkv7_rejects_config_incompatible_with_circuit(tmp_path, override, message):
    config = dict(model_type="rwkv7", num_hidden_layers=2, hidden_size=8,
                  head_size=4, num_heads=2, hidden_ratio=4, vocab_size=16,
                  context_length=4096)
    config.update(override)
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(SystemExit, match=message):
        _load_converter()._build_config(tmp_path, "rwkv7", None)


@pytest.mark.parametrize("source_dtype", ["bf16", "fp32"])
def test_rwkv7_real_conversion_preserves_nonzero_weights(tmp_path, source_dtype):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "out"
    output.mkdir()
    config = dict(model_type="rwkv7", num_hidden_layers=2, hidden_size=8,
                  head_size=4, num_heads=2, hidden_ratio=4, vocab_size=16,
                  context_length=4096,
                  decay_rank=2, key_rank=2, value_rank=2, gate_rank=2)
    (checkpoint / "config.json").write_text(json.dumps(config))
    _write_rwkv7_synthetic_tokenizer(checkpoint, 16)
    tensors = {}
    for index, name in enumerate(sorted(_rwkv7_inventory_names(2))):
        shape = (8,)
        if name in ("head.weight", "rwkv7.emb.weight"):
            shape = (16, 8)
        elif name.endswith(("receptance.weight", "att.key.weight", "att.value.weight", "output.weight")):
            shape = (8, 8)
        elif name.endswith("ffn.key.weight"):
            shape = (32, 8)
        elif name.endswith("ffn.value.weight"):
            shape = (8, 32)
        elif name.endswith((".w1", ".a1", ".v1", ".g1")):
            shape = (8, 2)
        elif name.endswith((".w2", ".a2", ".v2", ".g2")):
            shape = (2, 8)
        elif name.endswith(".r_k"):
            shape = (2, 4)
        values = (torch.arange(math.prod(shape)).reshape(shape) - 7) / 17 + index / 8
        tensors[name] = values.bfloat16() if source_dtype == "bf16" else values.float()
    st.save_file(tensors, checkpoint / "model.safetensors")
    subprocess.run([
        sys.executable, str(CONVERTER_PATH), "--checkpoint", str(checkpoint),
        "--output", str(output / "weights.bump"), "--config-out", str(output / "config.json"),
        "--manifest-out", str(output / "weights_manifest.json"), "--arch", "auto",
    ], cwd=ROOT, check=True, capture_output=True, text=True)
    manifest = json.loads((output / "weights_manifest.json").read_text())
    audit = json.loads((output / "conversion_audit.json").read_text())
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert manifest["tokenizer_contract"]["tokenizer_type"] == "rwkv_world_trie"
    entries = {entry["name"]: entry for entry in manifest["entries"]}
    data = (output / "weights.bump").read_bytes()
    for name, dtype in (
        ("rwkv7.blocks.0.att.w1", "fp32"),
        ("rwkv7.blocks.1.att.w2", "fp32"),
        ("rwkv7.blocks.0.ffn.key.weight", source_dtype),
        ("rwkv7.blocks.1.ffn.value.weight", source_dtype),
        ("rwkv7.blocks.1.att.r_k", "fp32"),
    ):
        entry = entries[name]
        assert entry["dtype"] == dtype
        assert entry["shape"] == list(tensors[name].shape)
        if dtype == "bf16":
            expected = tensors[name].view(torch.uint16).numpy().ravel()
            actual = np.frombuffer(data, dtype="<u2", count=tensors[name].numel(),
                                   offset=entry["file_offset"])
            np.testing.assert_array_equal(actual, expected)
        else:
            actual = np.frombuffer(data, dtype="<f4", count=tensors[name].numel(),
                                   offset=entry["file_offset"])
            np.testing.assert_array_equal(actual, tensors[name].float().numpy().ravel())


@pytest.mark.parametrize("missing", [
    "rwkv7.blocks.0.ln0.weight", "rwkv7.blocks.1.att.w2", "head.weight",
])
def test_rwkv7_missing_required_weight_fails_closed(missing):
    converter = _load_converter()
    headers = _rwkv7_headers(converter, _rwkv7_inventory_names(2) - {missing})
    with pytest.raises(SystemExit, match="Missing required safetensors tensor"):
        converter._refs_from_safetensors_contract("rwkv7", {"num_layers": 2}, headers)


def _rwkv7_bytelevel_piece(raw: bytes) -> str:
    """Encode raw bytes as the GPT-2 ByteLevel string the C trie stores."""
    values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    characters = list(values)
    extra = 0
    for byte in range(256):
        if byte not in values:
            values.append(byte)
            characters.append(256 + extra)
            extra += 1
    byte_to_char = {byte: chr(codepoint) for byte, codepoint in zip(values, characters)}
    return "".join(byte_to_char[byte] for byte in raw)


def _rwkv7_synthetic_pieces(count: int) -> list[bytes]:
    """Return prefix-rank-safe byte pieces: all singletons, then longer ones."""
    pieces = [bytes([byte]) for byte in range(256)]
    length = 2
    while len(pieces) < count:
        for value in range(256**length):
            raw = value.to_bytes(length, "big")
            pieces.append(raw)
            if len(pieces) >= count:
                break
        length += 1
    return pieces[:count]


def _write_rwkv7_synthetic_tokenizer(
    directory: Path, vocab: int = 16, *, backend: str = "rwkv_world_trie"
) -> None:
    tokens = ["<|endoftext|>"] + [
        _rwkv7_bytelevel_piece(raw)
        for raw in _rwkv7_synthetic_pieces(vocab - 1)
    ]
    (directory / "tokenizer.json").write_text(
        json.dumps({
            "normalizer": None,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "use_regex": False,
            },
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "WordPiece",
                "unk_token": "<|endoftext|>",
                "continuing_subword_prefix": "",
                "vocab": {token: index for index, token in enumerate(tokens)},
            },
        }),
        encoding="utf-8",
    )
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"backend": backend}), encoding="utf-8"
    )


def _write_rwkv7_synthetic_checkpoint(
    tmp_path: Path,
    *,
    layers: int = 2,
    hidden: int = 8,
    heads: int = 2,
    vocab: int = 16,
    ranks: tuple[int, int, int, int] = (2, 2, 2, 2),
    include_ranks_in_config: bool = True,
) -> Path:
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    import math

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    head_size = hidden // heads
    config = dict(
        model_type="rwkv7",
        num_hidden_layers=layers,
        hidden_size=hidden,
        head_size=head_size,
        num_heads=heads,
        hidden_ratio=4,
        vocab_size=vocab,
        context_length=4096,
        decay_rank=ranks[0],
        key_rank=ranks[1],
        value_rank=ranks[2],
        gate_rank=ranks[3],
    )
    if not include_ranks_in_config:
        for rank_key in ("decay_rank", "key_rank", "value_rank", "gate_rank"):
            config.pop(rank_key, None)
    (checkpoint / "config.json").write_text(json.dumps(config))
    _write_rwkv7_synthetic_tokenizer(checkpoint, vocab)

    tensors = {}
    rank_for = {".w1": ranks[0], ".w2": ranks[0],
                ".a1": ranks[1], ".a2": ranks[1],
                ".g1": ranks[3], ".g2": ranks[3],
                ".v1": ranks[2], ".v2": ranks[2]}
    for index, name in enumerate(sorted(_rwkv7_inventory_names(layers))):
        shape = (hidden,)
        if name in ("head.weight", "rwkv7.emb.weight"):
            shape = (vocab, hidden)
        elif name.endswith(("receptance.weight", "att.key.weight",
                            "att.value.weight", "output.weight")):
            shape = (hidden, hidden)
        elif name.endswith("ffn.key.weight"):
            shape = (hidden * 4, hidden)
        elif name.endswith("ffn.value.weight"):
            shape = (hidden, hidden * 4)
        elif name.endswith(tuple(rank_for)) and name.endswith((".w1", ".a1", ".v1", ".g1")):
            shape = (hidden, rank_for[name[-3:]])
        elif name.endswith(tuple(rank_for)) and name.endswith((".w2", ".a2", ".v2", ".g2")):
            shape = (rank_for[name[-3:]], hidden)
        elif name.endswith(".r_k"):
            shape = (heads, head_size)
        tensors[name] = (
            (torch.arange(math.prod(shape)).reshape(shape) - 7) / 16 + index / 8
        ).to(torch.bfloat16)
    st.save_file(tensors, checkpoint / "model.safetensors")
    return checkpoint


def test_rwkv7_recurrent_state_does_not_allocate_token_kv_cache() -> None:
    build_ir = _load_build_ir()
    circuit = json.loads(
        (ROOT / "version" / "v8" / "circuits" / "rwkv7.json").read_text(encoding="utf-8")
    )
    assert build_ir._template_uses_kv_cache(circuit, {}) is False

    token_cache = {
        "contract": {"attention_contract": {"kv_layout": "token_major"}}
    }
    assert build_ir._template_uses_kv_cache(token_cache, {}) is True


def test_rwkv7_kernel_maps_use_real_config_dims_and_scratch() -> None:
    build_ir = _load_build_ir()
    kernel_maps = ROOT / "version" / "v8" / "kernel_maps"
    expected_dim_sources = {
        "rwkv7_time_mix_shifts_f32.json": {"dim": "embed_dim"},
        "rwkv7_kk_factor_f32.json": {"dim": "embed_dim"},
        "rwkv7_scale_k_f32.json": {"dim": "embed_dim"},
        "rwkv7_lora_gates_f32.json": {
            "dim": "embed_dim",
            "rank_w": "decay_rank",
            "rank_a": "key_rank",
            "rank_g": "gate_rank",
        },
        "rwkv7_vgate_vmix_f32.json": {
            "dim": "embed_dim",
            "rank_v": "value_rank",
        },
        "rwkv7_channelmix_decode_f32.json": {
            "dim": "embed_dim",
            "hidden_dim": "intermediate_size",
        },
        "rwkv7_wkv_decode_f32.json": {
            "norm_eps": "layer_norm_eps",
        },
    }
    forbidden = {"dim", "rank_w", "rank_a", "rank_g", "rank_v",
                 "hidden_dim", "normalization_epsilon"}
    for filename, mapping in expected_dim_sources.items():
        kernel = json.loads((kernel_maps / filename).read_text(encoding="utf-8"))
        params = {
            param["name"]: param
            for param in kernel.get("call_abi", {}).get("params", [])
        }
        for port, config_key in mapping.items():
            source = params[port]["source"]
            assert source == f"dim:{config_key}", (filename, port, source)
        for param in params.values():
            source = str(param.get("source", ""))
            if not source.startswith("dim:"):
                continue
            key = source.split(":", 1)[1]
            if key in forbidden:
                raise AssertionError(f"{filename} still uses stale dim source {source!r}")

    channelmix = json.loads(
        (kernel_maps / "rwkv7_channelmix_decode_f32.json").read_text(encoding="utf-8")
    )
    scratch = {entry["name"]: entry for entry in channelmix["scratch"]}
    assert scratch["scratch"]["size_resolution"] == "required"
    assert scratch["scratch"]["size_bytes"] == "(H + I) * 4"
    params = {p["name"]: p for p in channelmix["call_abi"]["params"]}
    assert params["scratch"]["source"] == "scratch:scratch"
    assert params["scratch_elems"]["source"] == "scratch_elements:scratch"

    config = {
        "embed_dim": 128,
        "num_heads": 2,
        "head_dim": 64,
        "intermediate_size": 512,
        "vocab_size": 32,
    }
    for op in (
        "rwkv7_r_proj",
        "rwkv7_k_proj",
        "rwkv7_v_proj",
        "rwkv7_out_proj",
    ):
        assert build_ir.compute_matmul_dims(op, config) == (128, 128)


def test_rwkv7_wkv_binds_rk_as_per_layer_weight() -> None:
    build_ir = _load_build_ir()
    kernel = json.loads(
        (ROOT / "version" / "v8" / "kernel_maps"
         / "rwkv7_wkv_decode_f32.json").read_text(encoding="utf-8")
    )
    param = next(p for p in kernel["call_abi"]["params"] if p["name"] == "rk")
    assert param["source"] == "weight:rk"
    assert param["ports"] == ["weight:rk"]
    assert "rk" not in {entry["name"] for entry in kernel["inputs"]}
    assert "rk" in {entry["name"] for entry in kernel["weights"]}
    assert build_ir.WEIGHT_TO_KERNEL_INPUT["attn_wkv_rk"] == "rk"
    assert build_ir.OP_DATAFLOW["rwkv7_wkv_decode"]["inputs"].get("rk") is None


def test_rwkv7_circuit_declares_every_graph_slot() -> None:
    build_ir = _load_build_ir()
    circuit = json.loads(
        (ROOT / "version" / "v8" / "circuits" / "rwkv7.json").read_text(encoding="utf-8")
    )
    assert circuit["contract"]["runtime_defaults"]["require_declared_activation_slots"] is True
    config = {"require_declared_activation_slots": True}
    build_ir._validate_declared_activation_slots(circuit, config, source="test")

    declared = set(build_ir._template_activation_bindings(circuit))
    declared.update(circuit["activation_buffers"])
    declared.update({"kv_cache", "logits"})
    slots = {
        slot.split(":", 1)[1] if slot.startswith("external:") else slot
        for slot in build_ir._iter_template_graph_slots(circuit)
    }
    assert slots <= declared

    footer = circuit["block_types"]["decoder"]["footer"]
    logits_op = next(item for item in footer if isinstance(item, dict) and item.get("op") == "logits")
    assert logits_op["graph_slots"] == {
        "inputs": {"A": "main_stream"},
        "outputs": {"C": "logits"},
    }

    broken = copy.deepcopy(circuit)
    broken["activation_buffers"].pop("xr_lane")
    with pytest.raises(RuntimeError, match="HARD CIRCUIT ACTIVATION SLOT FAULT"):
        build_ir._validate_declared_activation_slots(broken, config, source="test")


@pytest.mark.parametrize("layout_mode", ["region", "packed"])
def test_rwkv7_lower_3_binds_layer0_vgate_nulls_and_channelmix_scratch(
    tmp_path: Path, layout_mode: str,
) -> None:
    checkpoint = _write_rwkv7_synthetic_checkpoint(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    subprocess.run([
        sys.executable, str(CONVERTER_PATH), "--checkpoint", str(checkpoint),
        "--output", str(output / "weights.bump"),
        "--config-out", str(output / "config.json"),
        "--manifest-out", str(output / "weights_manifest.json"),
        "--arch", "auto",
    ], cwd=ROOT, check=True, capture_output=True, text=True)

    run = subprocess.run([
        sys.executable,
        str(ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"),
        "--manifest", str(output / "weights_manifest.json"),
        "--mode", "prefill",
        "--output", str(output / "ir1.json"),
        "--layout-output", str(output / "layout.json"),
        "--lowered-output", str(output / "lowered.json"),
        "--call-output", str(output / "lowered_call.json"),
        "--context-len", "8",
        "--layout-mode", layout_mode,
        "--logits-layout", "auto",
    ], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-4000:]

    call_ir = json.loads((output / "lowered_call.json").read_text(encoding="utf-8"))
    assert call_ir.get("errors") == []
    assert [op["idx"] for op in call_ir["operations"] if op.get("errors")] == []

    def args_of(op_name: str, layer: int) -> dict[str, dict]:
        op = next(
            item for item in call_ir["operations"]
            if item["op"] == op_name and item["layer"] == layer
        )
        return {arg["name"]: arg for arg in op["args"]}

    def buffer_of(arg: dict) -> str:
        expr = str(arg.get("expr", ""))
        marker = expr.find("A_")
        return expr[marker:].split(")", 1)[0].strip() if marker >= 0 else expr

    embedding = args_of("dense_embedding_lookup", -1)
    ln0 = args_of("rwkv7_ln0", -1)
    ln1 = args_of("layernorm", 0)
    assert buffer_of(embedding["token_ids"]) == "A_TOKEN_IDS"
    assert buffer_of(embedding["output"]) == buffer_of(ln0["input"]) == "A_LAYER_INPUT"
    assert buffer_of(ln0["output"]) == buffer_of(ln1["input"]) == "A_EMBEDDED_INPUT"
    assert buffer_of(ln1["output"]) == "A_LAYER_INPUT"

    layer0_vgate = args_of("rwkv7_vgate_produce", 0)
    for port in ("v_first", "xv", "v1", "v2", "v0"):
        assert layer0_vgate[port]["expr"] == "NULL", (port, layer0_vgate[port])

    wkv_args = args_of("rwkv7_wkv_decode", 0)
    assert wkv_args["rk"]["source"] == "weight:rk"
    assert "W_RWKV7_BLOCKS_0_ATT_R_K" in wkv_args["rk"]["expr"]
    assert wkv_args["state_in"]["source"] == "activation:state_in"

    channelmix = args_of("rwkv7_channelmix_decode", 0)
    assert channelmix["scratch"]["source"] == "scratch:scratch"
    assert channelmix["scratch"]["expr"] != "NULL"
    assert channelmix["scratch_elems"]["expr"] == "40"  # C=8, I=32
    # Each layer owns its recurrent slice; v_first is shared within a token.
    lowered = json.loads((output / "lowered.json").read_text())
    def lowered_op(name, layer):
        return next(op for op in lowered["operations"] if op["op"] == name and op["layer"] == layer)
    for name, port, stride in (
        ("rwkv7_time_mix_shifts", "shift_in", 8 * 4),
        ("rwkv7_channelmix_decode", "shift_in", 8 * 4),
        ("rwkv7_wkv_decode", "state_in", 2 * 4 * 4 * 4),
    ):
        offsets = [lowered_op(name, layer)["activations"][port]["activation_offset"] for layer in (0, 1)]
        assert offsets[1] - offsets[0] == stride, (name, offsets)
    producer = lowered_op("rwkv7_vgate_produce", 0)["outputs"]["v_first_out"]
    consumer = lowered_op("rwkv7_vgate_vmix", 1)["activations"]["v_first"]
    assert producer["activation_offset"] == consumer["activation_offset"]
    assert args_of("rwkv7_wkv_decode", 0)["state_in"]["expr"] != args_of("rwkv7_wkv_decode", 1)["state_in"]["expr"]

    # Every live graph edge owns a distinct activation region.  The regression
    # this guards against collapses RWKV intermediates onto A_LAYER_INPUT.
    time_mix = args_of("rwkv7_time_mix_shifts", 0)
    lane_ports = ("xr", "xw", "xk", "xv", "xa", "xg")
    lane_buffers = [buffer_of(time_mix[port]) for port in lane_ports]
    assert len(set(lane_buffers)) == len(lane_ports), lane_buffers
    assert all(name != buffer_of(time_mix["x"]) for name in lane_buffers)
    assert buffer_of(time_mix["shift_out"]) == buffer_of(time_mix["shift_in"])

    projection_outputs = []
    for name, input_port in (
        ("rwkv7_r_proj", "xr_lane"),
        ("rwkv7_k_proj", "xk_lane"),
        ("rwkv7_v_proj", "xv_lane"),
    ):
        projection = args_of(name, 0)
        assert buffer_of(projection["C"]) != buffer_of(projection["A"]), name
        assert buffer_of(projection["A"]) == buffer_of(time_mix[input_port[:-5]]), name
        projection_outputs.append(buffer_of(projection["C"]))
    assert len(set(projection_outputs)) == len(projection_outputs), projection_outputs

    lora = args_of("rwkv7_lora_gates", 0)
    lora_outputs = [buffer_of(lora[port]) for port in ("w_log", "a_out", "g_out")]
    lora_inputs = [buffer_of(lora[port]) for port in ("xw", "xa", "xg")]
    assert len(set(lora_outputs)) == 3, lora_outputs
    assert not set(lora_outputs) & set(lora_inputs), (lora_inputs, lora_outputs)

    wkv = args_of("rwkv7_wkv_decode", 0)
    wkv_inputs = [buffer_of(wkv[port]) for port in ("r", "w_log", "k", "v", "kk", "a", "g")]
    assert buffer_of(wkv["y_out"]) not in set(wkv_inputs) | {buffer_of(wkv["state_in"])}
    assert buffer_of(wkv["state_in"]) == buffer_of(wkv["state_out"])

    out_proj = args_of("rwkv7_out_proj", 0)
    assert buffer_of(out_proj["C"]) != buffer_of(out_proj["A"])
    assert buffer_of(out_proj["A"]) == buffer_of(wkv["y_out"])

    residual = args_of("residual_add", 0)
    assert buffer_of(residual["a"]) != buffer_of(residual["b"])
    assert buffer_of(residual["out"]) == buffer_of(residual["a"])

    # Capacity belongs to the named scratch only, never to other scratch regions.
    build_ir = _load_build_ir()
    candidate = copy.deepcopy(lowered)
    cm = next(op for op in candidate["operations"] if op["op"] == "rwkv7_channelmix_decode")
    cm["scratch"].append({"name": "unrelated", "size": 4096, "dtype": "fp32", "scratch_offset": 0})
    def capacity_call():
        result = build_ir.generate_ir_lower_3(candidate, "prefill")
        return next(op for op in result["operations"] if op["idx"] == cm["idx"])
    call = capacity_call()
    assert not call["errors"]
    assert next(arg["expr"] for arg in call["args"] if arg["name"] == "scratch_elems") == "40"
    named = next(item for item in cm["scratch"] if item["name"] == "scratch")
    named["size"] = 159
    assert any("invalid scratch byte extent" in error for error in capacity_call()["errors"])
    cm["scratch"].remove(named)
    assert any("missing scratch elements" in error for error in capacity_call()["errors"])


def test_rwkv7_ranks_derived_from_tensor_shapes_reach_lower_3(
    tmp_path: Path,
) -> None:
    ranks = (2, 3, 4, 5)
    checkpoint = _write_rwkv7_synthetic_checkpoint(
        tmp_path, ranks=ranks, include_ranks_in_config=False
    )
    output = tmp_path / "out"
    output.mkdir()
    subprocess.run([
        sys.executable, str(CONVERTER_PATH), "--checkpoint", str(checkpoint),
        "--output", str(output / "weights.bump"),
        "--config-out", str(output / "config.json"),
        "--manifest-out", str(output / "weights_manifest.json"),
        "--arch", "auto",
    ], cwd=ROOT, check=True, capture_output=True, text=True)

    manifest = json.loads(
        (output / "weights_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["config"]["decay_rank"] == ranks[0]
    assert manifest["config"]["key_rank"] == ranks[1]
    assert manifest["config"]["value_rank"] == ranks[2]
    assert manifest["config"]["gate_rank"] == ranks[3]

    run = subprocess.run([
        sys.executable,
        str(ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"),
        "--manifest", str(output / "weights_manifest.json"),
        "--mode", "prefill",
        "--output", str(output / "ir1.json"),
        "--layout-output", str(output / "layout.json"),
        "--lowered-output", str(output / "lowered.json"),
        "--call-output", str(output / "lowered_call.json"),
        "--context-len", "8",
        "--logits-layout", "auto",
    ], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:]

    call_ir = json.loads((output / "lowered_call.json").read_text(encoding="utf-8"))
    assert call_ir.get("errors") == []
    assert [op["idx"] for op in call_ir["operations"] if op.get("errors")] == []

@pytest.mark.parametrize("declaration", [
    {"shape": [2, 8], "scope": "unknown"},
    {"shape": [3, 8], "scope": "layer"},
    {"shape": [2], "scope": "layer"},
])
def test_declared_layer_scope_rejects_invalid_geometry(declaration):
    with pytest.raises(RuntimeError, match="CIRCUIT BUFFER"):
        _load_build_ir()._template_activation_buffer_specs(
            {"activation_buffers": {"state": declaration}}, {"num_layers": 2}
        )


def test_rwkv7_rank_alias_conflict_is_rejected():
    converter = _load_converter()
    with pytest.raises(SystemExit, match="conflicting config aliases"):
        converter._resolve_rwkv7_ranks(
            {"embed_dim": 8}, {"decay_rank": 2, "decay_lora_rank": 3}, {}, None, 2
        )


@pytest.mark.parametrize("shape", [(8,), (8, 2, 1), (7, 2), (8, 0)])
def test_rwkv7_rank_tensor_geometry_is_checked(shape):
    from types import SimpleNamespace
    converter = _load_converter()
    with pytest.raises(SystemExit, match="invalid low-rank tensor geometry"):
        converter._rwkv7_shape_ranks(
            {"rwkv7.blocks.0.att.w1": SimpleNamespace(shape=shape)},
            1, (("att.w1", -1),), 8,
        )


def test_named_tokenizer_padding_overrides_model_default(tmp_path: Path) -> None:
    converter = _load_converter()
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"ordinary": 0, "<end>": 1}}, "added_tokens": []}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"pad_token": "<end>"}))
    (tmp_path / "config.json").write_text(json.dumps({"pad_token_id": 0}))
    (tmp_path / "generation_config.json").write_text(json.dumps({"pad_token_id": 1}))
    special = converter._special_tokens_from_tokenizer_config(tmp_path, "bpe", vocab_size=2)
    assert special["pad_token_id"] == 1
    # An internally contradictory tokenizer remains invalid.
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "pad_token": "<end>", "pad_token_id": 0}))
    with pytest.raises(ValueError, match="pad_token ID conflicts"):
        converter._special_tokens_from_tokenizer_config(tmp_path, "bpe", vocab_size=2)

@pytest.mark.parametrize('policy,expected_dtype,width', [('fp32','fp32',4), ('bf16','bf16',2), ('preserve','fp32',4)])
def test_concatenated_weight_shape_matches_serialized_extent(monkeypatch, policy, expected_dtype, width):
    import io
    torch = pytest.importorskip('torch')
    converter = _load_converter()
    tensors = {'gate': torch.arange(6, dtype=torch.float32).reshape(2,3),
               'up': torch.arange(9, dtype=torch.float32).reshape(3,3) + 10}
    headers = {name: converter.HeaderTensor(name, 'F32', list(value.shape), Path('unused'))
               for name, value in tensors.items()}
    ref = converter.TensorRef('projection', ('gate','up'))
    monkeypatch.setattr(converter, '_load_tensor', lambda directory, headers, name: tensors[name])
    expected = (expected_dtype, 15 * width, [5,3])
    assert converter._entry_size_from_header(ref, headers, policy) == expected
    stream = io.BytesIO()
    assert converter._write_ref(converter.HashingWriter(stream), Path('.'), headers, ref, policy, 'qwen3') == expected
    oracle = converter._torch_to_bytes(torch.cat(list(tensors.values()), dim=0), policy)[0]
    assert stream.getvalue() == oracle


def test_concatenation_rejects_inconsistent_shapes_and_types():
    converter = _load_converter()
    ref = converter.TensorRef('projection', ('a','b'))
    headers = {'a': converter.HeaderTensor('a','F32',[2,3],Path('unused')),
               'b': converter.HeaderTensor('b','F32',[2,4],Path('unused'))}
    with pytest.raises(ValueError, match='incompatible concatenated'):
        converter._entry_size_from_header(ref, headers, 'fp32')
    headers['b'] = converter.HeaderTensor('b','BF16',[2,3],Path('unused'))
    with pytest.raises(ValueError, match='different dtypes'):
        converter._entry_size_from_header(ref, headers, 'preserve')
    wrong = converter.TensorRef('projection', ('a','b'), shape=(2,3))
    with pytest.raises(ValueError, match='source extent'):
        converter._entry_size_from_header(wrong, headers, 'fp32')


def test_gemma4_per_layer_gqa_geometry_survives_import_and_lowering():
    from version.v8.scripts.build_ir_v8 import _materialize_compact_kv_layout, apply_layer_attention_dims

    converter = _load_converter()
    raw = {
        "num_hidden_layers": 2, "num_attention_heads": 32, "num_key_value_heads": 16,
        "head_dim": 256, "sliding_window": 1024, "layer_types": ["sliding_attention", "full_attention"],
        "per_layer_config": {"01": {"head_dim": 512, "num_key_value_heads": 4}},
    }
    stem = "model.language_model.layers.1.self_attn."
    widths = {"q_proj": 16384, "k_proj": 2048}
    headers = {
        stem + name + ".weight": converter.HeaderTensor(name, "BF16", [width, 5376], Path("weights"))
        for name, width in widths.items()
    }
    config = {"num_layers": 2, "num_heads": 32, "num_kv_heads": 16, "head_dim": 256, "embed_dim": 5376}
    config.update(converter._build_gemma4_attention_plan_from_hf(raw, headers))
    assert config["layer_num_kv_heads"] == [16, 4]
    assert config["layer_k_head_dim"] == [256, 512]
    assert config["layer_k_cache_offset"] == [0, 8192]
    assert config["layer_v_cache_offset"] == [4096, 10240]
    assert config["kv_cache_token_stride_total"] == 12288
    _materialize_compact_kv_layout(config)
    for name in ("k_proj", "v_proj", "kv_cache_store", "rope_qk", "attn"):
        params = {}
        apply_layer_attention_dims(name, params, 1, config)
        assert params["num_kv_heads"] == 4
        assert params.get("k_dim", params.get("output_dim")) == 2048

    headers[stem + "k_proj.weight"].shape[0] = 4096
    with pytest.raises(SystemExit, match="declared head geometry differs"):
        converter._build_gemma4_attention_plan_from_hf(raw, headers)


@pytest.mark.parametrize("case", [
    "valid_tied", "unindexed_multiple", "indexed_duplicate", "wrong_shard",
    "missing_tensor", "extra_tensor", "missing_shard", "duplicate_index_key",
])
def test_checkpoint_shard_inventory(tmp_path, case):
    from safetensors.numpy import save_file

    converter = _load_converter()
    first, second = "part1.safetensors", "part2.safetensors"
    weight_map = {"embedding": first, "norm": second}
    weight = np.arange(4, dtype=np.float32)
    save_file({"embedding": weight}, tmp_path / first)
    other = {"norm": weight}
    if case in {"unindexed_multiple", "indexed_duplicate"}:
        other["embedding"] = weight
    if case == "extra_tensor":
        other["router"] = weight
    save_file(other, tmp_path / second)
    if case == "missing_tensor":
        weight_map["router"] = second
    if case == "wrong_shard":
        weight_map.update(embedding=second, norm=first)
    if case == "missing_shard":
        (tmp_path / second).unlink()
    index = tmp_path / "model.safetensors.index.json"
    if case != "unindexed_multiple":
        index.write_text(json.dumps({"weight_map": weight_map}))
    if case == "duplicate_index_key":
        index.write_text('{"weight_map":{"embedding":"part1.safetensors","embedding":"part2.safetensors"}}')
    errors = {
        "unindexed_multiple": "Ambiguous safetensors checkpoint.*part1.*part2.*explicit weight_map",
        "indexed_duplicate": "Duplicate tensor 'embedding'.*part1.*part2",
        "wrong_shard": "tensor 'embedding' assigned to part2.*found in .*part1",
        "missing_tensor": "tensor 'router' missing from part2",
        "extra_tensor": "unindexed tensor 'router'.*part2",
        "missing_shard": "Missing checkpoint shard: .*part2",
        "duplicate_index_key": "duplicate JSON key 'embedding'",
    }
    if case in errors:
        with pytest.raises(SystemExit, match=errors[case]):
            converter._load_safetensors_headers(tmp_path)
        return

    # An indexed checkpoint can coexist with a separately packaged adapter.
    save_file({"embedding": weight}, tmp_path / "adapter.safetensors")
    headers = converter._load_safetensors_headers(tmp_path)
    refs = [converter.TensorRef(target, (source,)) for target, source in [
        ("token_emb", "embedding"), ("output", "embedding"), ("final_norm", "norm")
    ]]
    audit = converter._build_source_audit("llama", headers, refs)
    assert audit["verdict"] == "pass"
    assert audit["consumed_source_count"] == 2
    assert audit["source_to_targets"]["embedding"] == ["output", "token_emb"]


def test_decision_readout_sidecar_changes_the_import_contract(tmp_path):
    converter = _load_converter()
    hf = {"modeling_overrides": {"attention": {
        "full_attention": "block_bidirectional", "linear_attention": "causal"}}}
    path = tmp_path / "readout.json"
    for count in (2, 5):
        path.write_text(json.dumps({"readout": "slot_lm", "n_slots": count}))
        config = converter._qwen35_decision_config(hf, 8, model_dir=tmp_path)
        assert config["decision_slot_capacity"] == count
        assert config["decision_readout"] == "slot_lm"

    path.write_text(json.dumps({"readout": "head", "n_slots": 2}))
    with pytest.raises(ValueError, match="unsupported decision readout"):
        converter._qwen35_decision_config(hf, 8, model_dir=tmp_path)
    hf["modeling_overrides"]["readout"] = "slot_lm"
    with pytest.raises(ValueError, match="conflicting readout"):
        converter._qwen35_decision_config(hf, 8, model_dir=tmp_path)


def test_tied_head_shard_inventory_checks_each_alias(tmp_path):
    from safetensors.numpy import save_file

    converter = _load_converter()
    config = {"num_layers": 1, "embed_dim": 2, "intermediate_size": 2,
              "num_heads": 1, "layer_types": ["full_attention"], "tie_word_embeddings": True}
    prefix = "model.language_model."
    head = np.arange(4, dtype=np.float32).reshape(2, 2)
    aliases = ("lm_head.weight", prefix + "lm_head.weight")
    tensors = {prefix + "embed_tokens.weight": head, prefix + "norm.weight": head[0]}
    for name in ("input_layernorm", "post_attention_layernorm", "mlp.up_proj", "mlp.gate_proj",
                 "mlp.down_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                 "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm"):
        tensors[prefix + "layers.0." + name + ".weight"] = head.copy()
    for name in aliases:
        tensors[name] = head.copy()
    path = tmp_path / "model.safetensors"
    save_file(tensors, path)
    headers = converter._load_safetensors_headers(tmp_path)
    refs = converter._qwen35_text_refs(config, headers)
    audit = converter._build_source_audit("qwen35", headers, refs)
    assert audit["verdict"] == "pass"
    verified = {r["source"] for r in audit["ignored_source_tensors"]
                if r["reason"] == "verified_duplicate_of_tied_token_embedding"}
    assert verified == set(aliases)
    tensors[aliases[-1]][-1, -1] += 1
    save_file(tensors, path)
    with pytest.raises(ValueError, match=aliases[-1]):
        converter._qwen35_text_refs(config, converter._load_safetensors_headers(tmp_path))


def test_decision_readout_sidecar_invalidates_cached_conversion(tmp_path, monkeypatch):
    from version.v8.scripts import ck_run_v8

    checkpoint = tmp_path / "checkpoint"
    output = tmp_path / "output"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({
        "modeling_overrides": {"attention": {
            "full_attention": "block_bidirectional", "linear_attention": "causal"}}
    }))
    sidecar = checkpoint / "readout.json"
    sidecar.write_text(json.dumps({"readout": "slot_lm", "n_slots": 2}))
    converted = []

    def convert(command, **_kwargs):
        config = _load_converter()._qwen35_decision_config(
            json.loads((checkpoint / "config.json").read_text()), 8, model_dir=checkpoint)
        converted.append(config["decision_slot_capacity"])
        for flag in ("--output", "--config-out", "--manifest-out"):
            Path(command[command.index(flag) + 1]).write_text(json.dumps(config))

    monkeypatch.setattr(ck_run_v8, "run_cmd", convert)
    ck_run_v8.step_convert_safetensors(checkpoint, output)
    ck_run_v8.step_convert_safetensors(checkpoint, output)
    assert converted == [2]

    sidecar.write_text(json.dumps({"readout": "slot_lm", "n_slots": 5}))
    ck_run_v8.step_convert_safetensors(checkpoint, output)
    assert converted == [2, 5]

    sidecar.write_text(json.dumps({"readout": "head", "n_slots": 2}))
    with pytest.raises(ValueError, match="unsupported decision readout"):
        ck_run_v8.step_convert_safetensors(checkpoint, output)
    assert converted == [2, 5]


def test_pinned_chat_sidecar_drives_generated_single_turn(tmp_path):
    import hashlib
    import os

    converter = _load_converter()
    from version.v8.dsl_compiler.configuration import _generate_chat_contract_c_api

    template = converter._load_safetensors_template_for_arch("qwen35")
    variants = template["contract"]["chat_contract_by_template_sha256"]
    digest = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
    path = tmp_path / "chat_template.jinja"
    assert converter.pinned_chat_contract(tmp_path, template) is None
    path.write_text("unknown")
    assert converter.pinned_chat_contract(tmp_path, template) is None
    source = os.environ.get("CK_DAISYROSE_BF16_CHECKPOINT")
    if source:
        path.write_bytes((Path(source) / path.name).read_bytes())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    else:
        variants[hashlib.sha256(path.read_bytes()).hexdigest()] = variants[digest]
    contract = converter.pinned_chat_contract(tmp_path, template)
    assert contract["thinking_mode_default"] == "suppressed"
    code = "#include <string.h>\n#define CK_EXPORT\n" + _generate_chat_contract_c_api(contract)
    library = tmp_path / "format.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(library)],
                   input=code, text=True, check=True)
    render = ctypes.CDLL(str(library)).ck_model_format_chat
    render.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    for system in ("", "Be precise."):
        user = "Reply with exactly: hello"
        expected = (f"<|im_start|>system\n{system}<|im_end|>\n" if system else "")
        expected += f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if source:
            from jinja2.sandbox import SandboxedEnvironment
            messages = ([dict(role="system", content=system)] if system else []) + [dict(role="user", content=user)]
            assert SandboxedEnvironment().from_string(path.read_text()).render(
                messages=messages, enable_thinking=False, add_generation_prompt=True) == expected
        output = ctypes.create_string_buffer(512)
        n = render(system.encode(), user.encode(), output, len(output))
        assert n == len(expected.encode()) and output.value.decode() == expected
