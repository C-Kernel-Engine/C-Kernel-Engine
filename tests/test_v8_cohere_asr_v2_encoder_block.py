from __future__ import annotations

import json
import importlib.util
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CIRCUIT = ROOT / "version/v8/circuits/cohere_asr_v2.json"
MAP = ROOT / "version/v8/kernel_maps/audio_fastconformer_block_pytorch_bf16_storage_workspace.json"
FINALIZER_MAP = ROOT / "version/v8/kernel_maps/audio_encoder_finalize_pytorch_bf16_storage_workspace.json"
SOURCE = ROOT / "src/kernels/gemm_kernels_bf16.c"
CODEGEN = ROOT / "version/v8/scripts/codegen_v8.py"


def _load_codegen():
    sys.path.insert(0, str(CODEGEN.parent))
    spec = importlib.util.spec_from_file_location("cohere_asr_v2_codegen_test", CODEGEN)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_circuit_declares_all_source_native_bf16_block_tensors():
    circuit = json.loads(CIRCUIT.read_text(encoding="utf-8"))
    assert circuit["kernels"]["audio_fastconformer_block"] == (
        "audio_fastconformer_block_pytorch_bf16_storage_workspace"
    )
    operation = circuit["block_types"]["encoder"]["body"]["ops"][0]
    assert operation["op"] == "audio_fastconformer_block"
    assert len(operation["weight_refs"]) == 33
    assert operation["weight_refs"]["q_norm_weight"] == (
        "encoder.layers.{L}.self_attn.q_norm.weight"
    )
    assert operation["weight_refs"]["conv_bn_variance"] == (
        "encoder.layers.{L}.conv.batch_norm.running_var"
    )
    assert operation["graph_slots"] == {
        "inputs": {"input": "audio_encoder_tokens"},
        "outputs": {"output": "audio_encoder_tokens"},
    }


def test_block_map_keeps_every_model_tensor_in_bf16_storage():
    provider = json.loads(MAP.read_text(encoding="utf-8"))
    assert provider["selection"]["status"] == "candidate"
    assert len(provider["weights"]) == 33
    assert {weight["dtype"] for weight in provider["weights"]} == {"bf16"}
    assert provider["scratch"][0]["size_bytes"] == (
        "audio_fastconformer_block_workspace_bytes"
    )
    params = provider["call_abi"]["params"]
    assert [row["name"] for row in params[1:34]] == [
        weight["name"] for weight in provider["weights"]
    ]
    assert "external-library allocation freedom is not claimed" in provider["notes"]


def test_compound_block_has_no_explicit_heap_calls_and_rejects_small_workspace():
    source = SOURCE.read_text(encoding="utf-8")
    match = re.search(
        r"int audio_fastconformer_block_pytorch_bf16_storage_workspace\(.*?\n}\n",
        source,
        re.DOTALL,
    )
    assert match is not None
    body = match.group(0)
    assert not re.search(r"\b(?:malloc|calloc|realloc|free)\s*\(", body)
    assert "workspace_bytes < required_bytes" in body
    assert "return -3" in body
    assert "ck_fastconformer_expand_bf16_vector" in body
    assert "attention_forward_cross_head_major_gqa_pytorch_eager" in body


def test_codegen_uses_selected_block_workspace_query_and_optional_relative_input():
    source = CODEGEN.read_text(encoding="utf-8")
    assert (
        'provider_function ==\n        "audio_fastconformer_block_pytorch_bf16_storage_workspace"'
        in source
    )
    assert (
        "audio_fastconformer_block_pytorch_bf16_storage_workspace_bytes"
        in source
    )
    assert "uses_asr_v2_bf16" in source


def test_circuit_declares_exact_final_norm_and_bridge_footer():
    circuit = json.loads(CIRCUIT.read_text(encoding="utf-8"))
    assert circuit["kernels"]["audio_encoder_finalize"] == (
        "audio_encoder_finalize_pytorch_bf16_storage_workspace"
    )
    footer = circuit["block_types"]["encoder"]["footer"]
    assert footer == [{
        "id": "encoder_finalize",
        "op": "audio_encoder_finalize",
        "when": {
            "config_key": "artifact_scope",
            "in": ["audio_encoder", "audio_transcription"],
        },
        "params": {
            "workspace_bytes_from_config": "audio_encoder_finalize_workspace_bytes",
            "frames_from_config": "audio_subsampling_output_frames",
            "hidden_size_from_config": "hidden_size",
            "output_size_from_config": "audio_encoder_projection_size",
            "rms_norm_epsilon_from_config": "rms_norm_eps",
        },
        "graph_slots": {
            "inputs": {"input": "audio_encoder_tokens"},
            "outputs": {"output": "audio_encoder_output"},
        },
        "weight_refs": {
            "norm_weight": "encoder.final_norm.weight",
            "projection_weight":
                "transf_decoder._decoder.encoder_bridge.weight",
        },
    }]


def test_finalizer_map_and_provider_keep_tensor_scratch_caller_owned():
    provider = json.loads(FINALIZER_MAP.read_text(encoding="utf-8"))
    assert [weight["dtype"] for weight in provider["weights"]] == ["bf16", "bf16"]
    assert provider["scratch"][0]["size_resolution"] == "required"
    assert provider["numerical_capabilities"][0]["contract_id"] == (
        "audio_encoder_finalize_pytorch_bf16_storage_onednn_3_12"
    )
    source = SOURCE.read_text(encoding="utf-8")
    match = re.search(
        r"int audio_encoder_finalize_pytorch_bf16_storage_workspace\(.*?\n}\n",
        source,
        re.DOTALL,
    )
    assert match is not None
    body = match.group(0)
    assert not re.search(r"\b(?:malloc|calloc|realloc|free)\s*\(", body)
    assert "workspace_bytes < required" in body
    assert "rmsnorm_forward_pytorch_bf16_storage" in body
    assert '#include "ck_bf16_projection.h"' in source
    assert "ck_bf16_projection(" in body
    assert "(uint16_t *)gemm_input_raw" in body
    assert "(uint16_t *)gemm_output_raw" in body
    header = SOURCE.with_name("ck_bf16_projection.h").read_text(encoding="utf-8")
    portable, default = header.split("#if defined(CK_PORTABLE_BF16)", 1)[1].split("#else", 1)
    assert "gemm_nt_bf16_parallel_dispatch(" in portable
    assert not re.search(r"\b(?:malloc|calloc|realloc|free)\s*\(", portable)
    assert (
        "#define ck_bf16_projection "
        "gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_workspace"
        in default
    )


def test_full_asr_v2_encoder_codegen_omits_relative_positions_and_runs_finalizer():
    codegen = _load_codegen()
    ops = [
        {"op": "audio_fastconformer_subsampling"},
        {"op": "audio_fastconformer_block", "layer": 0},
        {"op": "audio_fastconformer_block", "layer": 1},
        {"op": "audio_encoder_finalize"},
    ]
    config = {
        "audio_feature_frames": 744,
        "audio_subsampling_output_frames": 93,
        "audio_feature_channels": 128,
        "hidden_size": 768,
        "audio_encoder_projection_size": 1024,
        "audio_subsampling_factor": 8,
    }
    generated = codegen._emit_audio_encoder_entrypoint(ops, config)
    assert "relative_positions" not in generated
    assert "ck_model_prepare_audio_relative_positions" not in generated
    assert "0, hidden_a, NULL, encoded_frames" in generated
    assert "1, hidden_b, NULL, encoded_frames" in generated
    assert "ck_model_audio_encoder_finalize_workspace_bytes" in generated
    assert "ck_model_run_audio_encoder_finalize" in generated
    assert "ck_model_run_audio_encoder_alignment" not in generated
    config.update(audio_word_timestamp_layer=0, audio_word_boundary_layer=1)
    tapped = codegen._emit_audio_encoder_entrypoint(ops, config)
    assert "if (timestamp_tap) memcpy(timestamp_tap, hidden_b" in tapped
    assert "if (boundary_tap) memcpy(boundary_tap, hidden_a" in tapped
    assert "tap_elements < (size_t)capacity * 768u" in tapped


def test_existing_relative_position_encoder_codegen_sequence_is_preserved():
    codegen = _load_codegen()
    ops = [
        {"op": "audio_fastconformer_subsampling"},
        {"op": "audio_relative_position"},
        {"op": "audio_fastconformer_block", "layer": 0},
        {"op": "audio_encoder_projection"},
    ]
    config = {
        "audio_feature_frames": 744,
        "audio_subsampling_output_frames": 93,
        "audio_feature_channels": 128,
        "hidden_size": 768,
        "audio_encoder_projection_size": 1024,
        "audio_subsampling_factor": 8,
    }
    generated = codegen._emit_audio_encoder_entrypoint(ops, config)
    assert "ck_model_prepare_audio_relative_positions" in generated
    assert "0, hidden_a, relative_positions, encoded_frames" in generated
    assert "ck_model_run_audio_encoder_projection" in generated
    assert "ck_model_run_audio_encoder_finalize" not in generated
