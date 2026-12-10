from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "version/v8/scripts/inspect_cohere_asr_v2_v8.py"
INVENTORY = ROOT / "version/v8/contracts/cohere_asr_v2_inventory.json"
PLAN = ROOT / "version/v8/contracts/cohere_asr_v2_bringup_plan.json"
PROVIDER_AUDIT = ROOT / "version/v8/contracts/cohere_asr_v2_provider_audit.json"


def load_module():
    spec = importlib.util.spec_from_file_location("cohere_asr_v2_intake", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def tensor_header(module, variant):
    offset = 0
    result = {}
    item_sizes = {"BF16": 2, "I64": 8}
    for name, (dtype, shape) in module.expected_tensors(variant).items():
        elements = 1
        for extent in shape:
            elements *= extent
        end = offset + elements * item_sizes[dtype]
        result[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        offset = end
    return result


def model_config(variant):
    return {
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "dtype": "bfloat16",
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder",
            "hidden_size": variant["encoder_width"],
            "num_hidden_layers": variant["encoder_layers"],
            "num_attention_heads": 8,
            "intermediate_size": variant["encoder_intermediate_width"],
            "hidden_act": "silu",
            "attention_bias": False,
            "mlp_bias": True,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "convolution_bias": True,
            "conv_kernel_size": 9,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 256,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": 128,
            "attention_output_bias": True,
            "feed_forward_residual_scale": 0.5,
            "qk_norm": True,
            "subsampling_act": "silu",
        },
        "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "vocab_size": 16384,
            "hidden_size": 1024,
            "num_hidden_layers": variant["decoder_layers"],
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 3072,
            "hidden_act": "silu",
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "attention_bias": False,
            "mlp_bias": False,
            "max_position_embeddings": 4096,
            "pad_token_id": 2,
            "bos_token_id": 4,
            "eos_token_id": 3,
            "encoder_hidden_size": variant["encoder_width"],
        },
        "vocab_size": 16384,
        "tie_word_embeddings": True,
        "is_encoder_decoder": True,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "decoder_start_token_id": 13764,
        "alignment_head_config": {
            "model_type": "cohere_asr_v2_alignment_head",
            "word_timestamp_layer": 8,
            "vocab_size": 14965,
            "word_boundary_layer": variant["word_boundary_layer"],
            "hidden_size": 256,
            "kernel_size": 5,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }


def test_bringup_plan_orders_contract_kernels_circuits_stitching_and_e2e():
    assert load_module().ROOT == ROOT
    plan = load(PLAN)
    assert plan["schema"] == "cke.model_bringup_plan.v1"
    ids = [gate["id"] for gate in plan["gates"]]
    assert ids == [
        "G0_reference_freeze",
        "G1_tensor_and_operation_inventory",
        "G2_kernel_contract_audit",
        "G3_declarative_circuits",
        "G4_stitching_and_lowering",
        "G5_strict_conversion",
        "G6_small_composition_tests",
        "G7_nano_xray",
        "G8_nano_e2e",
        "G9_2b_e2e",
        "G10_capability_matrix",
        "G11_long_audio_and_production",
    ]
    circuit_gate = plan["gates"][3]
    assert [row["name"] for row in circuit_gate["components"]] == [
        "cohere_asr_v2_frontend",
        "cohere_asr_v2_encoder",
        "cohere_asr_v2_decoder",
        "cohere_asr_v2_alignment",
    ]
    stitching = "\n".join(plan["gates"][4]["checks"])
    assert "4 KV heads" in stitching
    assert "Cross-attention" in stitching and "no RoPE" in stitching
    assert "before encoder final RMSNorm" in stitching


def test_provider_audit_references_real_maps_and_functions():
    audit = load(PROVIDER_AUDIT)
    assert audit["status"] == "native_provider_composition_verified_promotion_gaps_open"
    assert audit["blocking_gaps_before_generated_host_promotion"]

    maps_root = ROOT / "version/v8/kernel_maps"
    for operation in audit["operations"]:
        assert operation["classification"] in audit["classification"]
        for map_name in operation.get("candidate_maps", []):
            map_path = maps_root / map_name
            assert map_path.is_file(), (operation["id"], map_name)
            kernel_map = load(map_path)
            function = kernel_map["impl"]["function"]
            assert any(
                function in (ROOT / source).read_text(encoding="utf-8")
                for source in kernel_map["impl"]["sources"]
            ), (map_name, function)


def test_provider_audit_does_not_overclaim_attention_or_allocation_freedom():
    audit = load(PROVIDER_AUDIT)
    operations = {entry["id"]: entry for entry in audit["operations"]}
    assert operations["encoder.bidirectional_attention"]["classification"] == "needs_model_oracle"
    assert operations["decoder.cross_attention"]["classification"] == "needs_model_oracle"
    assert operations["frontend.length_seeded_dither"]["classification"] == "new_contract"
    assert "does not prove" in audit["memory_policy"]["external_libraries"]


@pytest.mark.parametrize(
    ("name", "count", "bf16", "i64"),
    [
        ("cohere-transcribe-2.0", 1827, 1779, 48),
        ("cohere-transcribe-2.0-nano", 939, 915, 24),
    ],
)
def test_expected_tensor_inventory_is_complete(name, count, bf16, i64):
    module = load_module()
    variant = load(INVENTORY)["variants"][name]
    expected = module.expected_tensors(variant)
    assert len(expected) == count
    assert sum(dtype == "BF16" for dtype, _ in expected.values()) == bf16
    assert sum(dtype == "I64" for dtype, _ in expected.values()) == i64
    assert expected["transf_decoder._decoder.layers.0.self_attention.k_proj.weight"][1] == (512, 1024)
    assert expected["transf_decoder._decoder.layers.0.cross_attention.k_proj.weight"][1] == (1024, 1024)
    assert expected["aux_ctc.boundary_head.enc_proj.weight"][1] == (256, variant["encoder_width"])


@pytest.mark.parametrize("name", ["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"])
def test_config_and_tensor_header_validation_accept_pinned_variants(name):
    module = load_module()
    inventory = load(INVENTORY)
    variant = inventory["variants"][name]
    module.validate_config(model_config(variant), variant)
    summary = module.validate_tensors(tensor_header(module, variant), variant)
    assert summary["tensor_count"] == variant["tensor_count"]
    assert summary["dtype_counts"] == {"BF16": variant["bf16_tensor_count"], "I64": variant["i64_tensor_count"]}


def test_tensor_validation_rejects_missing_unexpected_wrong_shape_and_gap():
    module = load_module()
    variant = load(INVENTORY)["variants"]["cohere-transcribe-2.0-nano"]
    valid = tensor_header(module, variant)
    missing = dict(valid)
    missing.pop("encoder.final_norm.weight")
    with pytest.raises(ValueError, match="missing="):
        module.validate_tensors(missing, variant)
    unexpected = dict(valid)
    unexpected["unexpected.weight"] = {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
    with pytest.raises(ValueError, match="unexpected="):
        module.validate_tensors(unexpected, variant)
    wrong_shape = {key: dict(value) for key, value in valid.items()}
    wrong_shape["encoder.final_norm.weight"]["shape"] = [1]
    with pytest.raises(ValueError, match="encoder.final_norm.weight.shape"):
        module.validate_tensors(wrong_shape, variant)
    gap = {key: dict(value) for key, value in valid.items()}
    first = next(iter(gap))
    gap[first]["data_offsets"] = [2, gap[first]["data_offsets"][1] + 2]
    with pytest.raises(ValueError, match="contiguous offset"):
        module.validate_tensors(gap, variant)


def test_config_validation_rejects_first_generation_cohere_contract():
    module = load_module()
    variant = load(INVENTORY)["variants"]["cohere-transcribe-2.0-nano"]
    config = model_config(variant)
    config["model_type"] = "cohere-transcribe"
    with pytest.raises(ValueError, match="config.model_type"):
        module.validate_config(config, variant)


def test_inventory_does_not_claim_inference_support():
    inventory = load(INVENTORY)
    assert inventory["status"] == "strict_intake"
    assert "native CKE inference" in inventory["unsupported_until_certified"]
    dispositions = {row["operation"]: row["disposition"] for row in inventory["operation_reuse"]}
    assert dispositions["encoder_bidirectional_rope_qk_norm_attention"] == "new_composition"
    assert dispositions["word_boundary_head"] == "missing_contract"
