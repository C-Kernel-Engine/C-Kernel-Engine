from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
CONVERTER = ROOT / "version/v8/scripts/convert_safetensors_to_bump_v8.py"
MODEL_MAP = ROOT / "version/v8/model_maps/safetensors_ck_map.json"
CIRCUIT = ROOT / "version/v8/circuits/cohere_asr_v2.json"


def load_converter():
    spec = importlib.util.spec_from_file_location("cohere_asr_v2_converter", CONVERTER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def nano_config():
    return {
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "dtype": "bfloat16",
        "tie_word_embeddings": True,
        "decoder_start_token_id": 13764,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "pad_token_id": 2,
        "encoder_config": {
            "hidden_size": 768,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "intermediate_size": 2304,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "subsampling_factor": 8,
            "subsampling_conv_channels": 256,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": 128,
            "conv_kernel_size": 9,
        },
        "decoder_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 3072,
            "max_position_embeddings": 4096,
            "vocab_size": 16384,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "alignment_head_config": {
            "word_timestamp_layer": 8,
            "word_boundary_layer": 18,
            "vocab_size": 14965,
            "hidden_size": 256,
            "kernel_size": 5,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }


def processor_config():
    return {
        "feature_extractor": {
            "max_audio_clip_s": 35,
            "overlap_chunk_second": 5,
            "sampling_rate": 16000,
            "preemphasis": 0.97,
            "dither": 1e-5,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
        }
    }


def test_converter_detects_and_builds_nano_runtime_contract(tmp_path: Path):
    converter = load_converter()
    (tmp_path / "config.json").write_text(json.dumps(nano_config()), encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(json.dumps(processor_config()), encoding="utf-8")
    config = converter._build_config(tmp_path, "cohere_asr_v2", None)
    assert converter._infer_arch(nano_config()) == "cohere_asr_v2"
    assert config["num_layers"] == 24
    assert config["head_dim"] == 96
    assert config["decoder_num_layers"] == 4
    assert config["decoder_num_kv_heads"] == 4
    assert config["audio_max_source_frames"] == 560000
    assert config["audio_feature_frames"] == 3501
    assert config["audio_activation_profile"] == "circuit_declared"
    assert config["audio_sample_extent"] == 560000
    assert config["audio_log_epsilon"] == 2.0**-24
    assert config["audio_normalization_epsilon"] == 1.0e-5
    assert config["encoder_memory_length"] == 438
    assert config["dynamic_encoder_memory_length"] is True
    assert config["audio_subsampling_output_frames"] == 438
    assert config["audio_subsampling_workspace_bytes"] == 1_209_871_552
    assert config["audio_fastconformer_block_workspace_bytes"] == 79_897_280
    assert config["audio_word_boundary_layer"] == 18
    assert config["production_kernel_heap_allocation"] is False


def test_converter_copies_alignment_tokenizer_sidecars(tmp_path: Path):
    converter = load_converter()
    model = tmp_path / "model"
    output = tmp_path / "output"
    (model / "alignment_tokenizer").mkdir(parents=True)
    output.mkdir()
    (model / "processor_config.json").write_text(
        '{"processor_class":"CohereAsrV2Processor"}', encoding="utf-8"
    )
    for name, payload in (
        ("tokenizer.json", '{"version":"1.0"}'),
        ("tokenizer_config.json", '{"tokenizer_class":"PreTrainedTokenizerFast"}'),
    ):
        (model / "alignment_tokenizer" / name).write_text(payload, encoding="utf-8")
    converter._copy_tokenizer_sidecars(model, output)
    assert (output / "alignment_tokenizer" / "tokenizer.json").is_file()
    assert (output / "alignment_tokenizer" / "tokenizer_config.json").is_file()
    assert (output / "processor_config.json").is_file()


def test_converter_builds_full_2b_transcription_geometry(tmp_path: Path):
    converter = load_converter()
    source = nano_config()
    source["encoder_config"].update(
        hidden_size=1280, intermediate_size=3840, num_hidden_layers=48,
    )
    source["decoder_config"].update(encoder_hidden_size=1280, num_hidden_layers=8)
    source["alignment_head_config"]["word_boundary_layer"] = 24
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(
        json.dumps(processor_config()), encoding="utf-8"
    )
    policy = tmp_path / "policy.json"
    policy.write_text(
        '{"artifact_scope":"audio_transcription","audio_decoder_token_capacity":256}',
        encoding="utf-8",
    )

    config = converter._build_config(tmp_path, "cohere_asr_v2", policy)

    assert (config["num_layers"], config["embed_dim"], config["head_dim"]) == (
        48, 1280, 160,
    )
    assert config["decoder_num_layers"] == 8
    assert config["audio_encoder_projection_size"] == config["decoder_hidden_size"] == 1024
    assert config["dynamic_encoder_memory_length"] is True
    assert config["external_activation_slots"] == [
        "audio_decoder_token_ids", "audio_decoder_encoder",
    ]
    assert config["audio_word_boundary_layer"] == 24
    assert config["audio_decoder_token_capacity"] == 256
    assert config["audio_transformer_decoder_block_workspace_bytes"] == 27_489_408
    assert config["audio_transformer_decoder_finalize_workspace_bytes"] == 9_965_632


def test_converter_identity_mapping_is_complete_except_training_counter():
    converter = load_converter()
    headers = {
        "encoder.layers.0.self_attn.linear_q.weight": converter.HeaderTensor(
            "encoder.layers.0.self_attn.linear_q.weight", "BF16", [768, 768], Path("model.safetensors")
        ),
        "encoder.layers.0.norm_self_att.weight": converter.HeaderTensor(
            "encoder.layers.0.norm_self_att.weight", "BF16", [768], Path("model.safetensors")
        ),
        "encoder.layers.0.conv.batch_norm.num_batches_tracked": converter.HeaderTensor(
            "encoder.layers.0.conv.batch_norm.num_batches_tracked", "I64", [], Path("model.safetensors")
        ),
    }
    refs = converter._cohere_asr_v2_refs({}, headers)
    assert [ref.ck_name for ref in refs] == [
        "encoder.layers.0.norm_self_att.weight",
        "encoder.layers.0.self_attn.linear_q.weight",
    ]
    assert all(ref.ck_name == ref.source_names[0] for ref in refs)
    assert refs[1].role == "linear_weight"
    contract = converter._safetensors_arch_contract("cohere_asr_v2")
    assert converter._contract_ignored_source_tensor(
        contract, "encoder.layers.0.conv.batch_norm.num_batches_tracked"
    ) == "inference_batch_norm_uses_running_statistics_only"


def test_cohere_mapper_distinguishes_inference_buffers_from_parameters():
    converter = load_converter()
    headers = {
        "preprocessor.featurizer.fb": converter.HeaderTensor(
            "preprocessor.featurizer.fb", "BF16", [128, 257], Path("model.safetensors")
        ),
        "encoder.layers.0.conv.batch_norm.running_mean": converter.HeaderTensor(
            "encoder.layers.0.conv.batch_norm.running_mean", "BF16", [768], Path("model.safetensors")
        ),
        "encoder.layers.0.self_attn.linear_q.weight": converter.HeaderTensor(
            "encoder.layers.0.self_attn.linear_q.weight", "BF16", [768, 768], Path("model.safetensors")
        ),
    }
    refs = converter._cohere_asr_v2_refs({}, headers)
    assert {ref.ck_name: ref.role for ref in refs} == {
        "encoder.layers.0.conv.batch_norm.running_mean": "inference_buffer",
        "encoder.layers.0.self_attn.linear_q.weight": "linear_weight",
        "preprocessor.featurizer.fb": "inference_buffer",
    }


def test_cohere_mapper_accepts_declared_non_weight_parameter_and_frontend_buffer():
    converter = load_converter()
    headers = {
        "aux_ctc.boundary_head.sub": converter.HeaderTensor(
            "aux_ctc.boundary_head.sub", "BF16", [8, 256], Path("model.safetensors")
        ),
        "preprocessor.featurizer.window": converter.HeaderTensor(
            "preprocessor.featurizer.window", "BF16", [400], Path("model.safetensors")
        ),
    }
    refs = converter._cohere_asr_v2_refs({}, headers)
    assert {ref.ck_name: ref.role for ref in refs} == {
        "aux_ctc.boundary_head.sub": "parameter",
        "preprocessor.featurizer.window": "inference_buffer",
    }


def test_cohere_mapper_rejects_undeclared_tensor_inside_owned_namespace():
    converter = load_converter()
    headers = {
        "encoder.layers.0.quantization_scale": converter.HeaderTensor(
            "encoder.layers.0.quantization_scale", "F32", [1], Path("model.safetensors")
        )
    }
    with pytest.raises(SystemExit, match="undeclared tensor inside an owned namespace"):
        converter._cohere_asr_v2_refs({}, headers)


@pytest.mark.parametrize(
    ("rules", "message"),
    [
        ({"suffix": ".weight", "role": "parameter"}, "must be a list"),
        ([{"suffix": ".weight", "role": "workspace"}], "require role"),
        ([{"exact": "x", "suffix": ".x", "role": "parameter"}], "exactly one"),
    ],
)
def test_source_tensor_role_contract_rejects_malformed_rules(rules, message):
    converter = load_converter()
    with pytest.raises(SystemExit, match=message):
        converter._contract_source_tensor_role({"source_tensor_roles": rules}, "x")


def test_cohere_mapper_rejects_unknown_tensor_even_in_canonical_model_file():
    converter = load_converter()
    headers = {
        "optimizer.state.encoder_momentum": converter.HeaderTensor(
            "optimizer.state.encoder_momentum", "BF16", [4], Path("model.safetensors")
        )
    }
    with pytest.raises(SystemExit, match="outside its owned inference namespaces"):
        converter._cohere_asr_v2_refs({}, headers)


def test_canonical_model_file_excludes_auxiliary_safetensors(tmp_path: Path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    converter = load_converter()
    safetensors.save_file({"model.weight": torch.ones(2)}, tmp_path / "model.safetensors")
    safetensors.save_file({"calibration.scale": torch.ones(1)}, tmp_path / "fp8_scales.safetensors")
    headers = converter._load_safetensors_headers(tmp_path)
    assert set(headers) == {"model.weight"}


def test_unindexed_multiple_safetensors_are_rejected_as_ambiguous(tmp_path: Path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    converter = load_converter()
    safetensors.save_file({"left.weight": torch.ones(2)}, tmp_path / "left.safetensors")
    safetensors.save_file({"right.scale": torch.ones(1)}, tmp_path / "right.safetensors")
    with pytest.raises(SystemExit, match="Ambiguous safetensors checkpoint.*explicit weight_map"):
        converter._load_safetensors_headers(tmp_path)


def test_circuit_declares_four_components_and_all_kernel_maps_exist():
    circuit = json.loads(CIRCUIT.read_text(encoding="utf-8"))
    assert circuit["status"] == (
        "native_kernel_composition_generated_host_lowering_in_progress"
    )
    assert circuit["contract"]["components"] == [
        "cohere_asr_v2_frontend", "cohere_asr_v2_encoder",
        "cohere_asr_v2_decoder", "cohere_asr_v2_alignment",
    ]
    assert circuit["contract"]["decoder"]["cross_query_and_source_extents"] == "independent"
    maps = ROOT / "version/v8/kernel_maps"
    for provider in circuit["kernels"].values():
        assert (maps / f"{provider}.json").is_file(), provider


def test_model_map_requires_alignment_and_decoder_tensor_families():
    model_map = json.loads(MODEL_MAP.read_text(encoding="utf-8"))["architectures"]["cohere_asr_v2"]
    assert model_map["tensor_mapper"] == "cohere_asr_v2"
    families = model_map["required_tensor_families"]
    assert "transf_decoder._decoder.layers.{L}.cross_attention.k_proj.weight" in families
    assert "aux_ctc.boundary_head.classifier.weight" in families
    assert model_map["owned_source_prefixes"] == [
        "preprocessor.", "encoder.", "transf_decoder.", "aux_ctc."
    ]
