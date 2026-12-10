from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CIRCUIT = ROOT / "version/v8/circuits/cohere_asr_v2.json"
MAP = ROOT / "version/v8/kernel_maps/audio_fastconformer_subsampling_pytorch_bf16_storage_workspace.json"
SOURCE = ROOT / "src/kernels/gemm_kernels_bf16.c"
CODEGEN = ROOT / "version/v8/scripts/codegen_v8.py"


def test_circuit_selects_source_native_bf16_subsampling_provider():
    circuit = json.loads(CIRCUIT.read_text(encoding="utf-8"))
    assert circuit["kernels"]["audio_fastconformer_subsampling"] == (
        "audio_fastconformer_subsampling_pytorch_bf16_storage_workspace"
    )
    operation = circuit["block_types"]["encoder"]["subsampling"][0]
    assert operation["op"] == "audio_fastconformer_subsampling"
    assert operation["graph_slots"] == {
        "inputs": {"features": "audio_features_normalized"},
        "outputs": {"output": "audio_encoder_tokens"},
    }
    assert len(operation["weight_refs"]) == 12
    assert set(operation["weight_refs"].values()) == {
        "encoder.pre_encode.conv.0.weight", "encoder.pre_encode.conv.0.bias",
        "encoder.pre_encode.conv.2.weight", "encoder.pre_encode.conv.2.bias",
        "encoder.pre_encode.conv.3.weight", "encoder.pre_encode.conv.3.bias",
        "encoder.pre_encode.conv.5.weight", "encoder.pre_encode.conv.5.bias",
        "encoder.pre_encode.conv.6.weight", "encoder.pre_encode.conv.6.bias",
        "encoder.pre_encode.out.weight", "encoder.pre_encode.out.bias",
    }


def test_map_preserves_bf16_matrix_and_bias_storage():
    provider = json.loads(MAP.read_text(encoding="utf-8"))
    assert provider["selection"]["status"] == "candidate"
    assert {weight["dtype"] for weight in provider["weights"]} == {"bf16"}
    sources = {row["name"]: row["source"] for row in provider["call_abi"]["params"]}
    for name in ("conv0_bias", "depthwise1_bias", "pointwise1_bias",
                 "depthwise2_bias", "pointwise2_bias", "linear_bias"):
        assert sources[name] == f"weight:{name}"
    assert provider["scratch"][0]["size_bytes"] == "audio_subsampling_workspace_bytes"
    assert "external-library allocation freedom is not claimed" in provider["notes"]


def test_compound_provider_has_no_explicit_heap_calls_and_checks_capacity():
    source = SOURCE.read_text(encoding="utf-8")
    match = re.search(
        r"int audio_fastconformer_subsampling_pytorch_bf16_storage_workspace\(.*?\n}\n",
        source,
        re.DOTALL,
    )
    assert match is not None
    body = match.group(0)
    assert not re.search(r"\b(?:malloc|calloc|realloc|free)\s*\(", body)
    assert "workspace_bytes < required" in body
    assert "ck_fastconformer_size_product" in body
    assert "bf16_to_float" in body


def test_codegen_queries_selected_bf16_provider_workspace():
    source = CODEGEN.read_text(encoding="utf-8")
    assert (
        'provider_function == "audio_fastconformer_subsampling_pytorch_bf16_storage_workspace"'
        in source
    )
    assert "audio_fastconformer_subsampling_pytorch_bf16_storage_workspace_bytes" in source
