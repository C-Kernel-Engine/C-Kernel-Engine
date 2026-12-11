from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "version" / "v8"
CIRCUIT = V8 / "circuits" / "cohere_asr_v2.json"
BLOCK_MAP = V8 / "kernel_maps" / "audio_transformer_decoder_block_pytorch_bf16_storage_workspace.json"
FINAL_MAP = V8 / "kernel_maps" / "audio_transformer_decoder_finalize_pytorch_bf16_storage_workspace.json"
SOURCE = ROOT / "src" / "kernels" / "gemm_kernels_bf16.c"
BUILD_IR = V8 / "scripts" / "build_ir_v8.py"
CODEGEN = V8 / "scripts" / "codegen_v8.py"


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_decoder_circuit_owns_all_layers_and_exact_block_weights():
    circuit = json.loads(CIRCUIT.read_text(encoding="utf-8"))
    decoder = circuit["block_types"]["decoder"]
    assert decoder["layers_from_config"] == "decoder_num_layers"
    assert decoder["when"]["in"] == ["audio_decoder", "audio_transcription"]
    operation = decoder["body"]["ops"][0]
    assert operation["op"] == "audio_transformer_decoder_block"
    assert len(operation["weight_refs"]) == 18
    assert operation["weight_refs"]["cross_k_weight"] == (
        "transf_decoder._decoder.layers.{L}.cross_attention.k_proj.weight"
    )
    assert decoder["footer"][0]["op"] == "audio_transformer_decoder_finalize"


def test_decoder_maps_declare_caller_owned_workspace_and_true_capabilities():
    block = json.loads(BLOCK_MAP.read_text(encoding="utf-8"))
    finalizer = json.loads(FINAL_MAP.read_text(encoding="utf-8"))
    assert len(block["weights"]) == 18
    assert {row["dtype"] for row in block["weights"]} == {"bf16"}
    assert block["scratch"][0]["size_resolution"] == "required"
    assert finalizer["scratch"][0]["size_resolution"] == "required"
    assert "avx512f" in block["impl"]["variants"][0]["requires"]
    assert "onednn" in json.dumps(block).lower()


def test_decoder_compound_provider_has_no_explicit_heap_and_checks_capacity():
    source = SOURCE.read_text(encoding="utf-8")
    match = re.search(
        r"static int ck_audio_transformer_decoder_block\(.*?\n}\n",
        source,
        re.DOTALL,
    )
    assert match is not None
    body = match.group(0)
    assert not re.search(r"\b(?:malloc|calloc|realloc|free)\s*\(", body)
    assert "workspace_bytes < required" in body
    assert "encoder_frames" in body
    assert "kv_temporary" in body


def test_declarative_condition_membership_is_fail_closed(monkeypatch):
    monkeypatch.syspath_prepend(str(BUILD_IR.parent))
    build_ir = _module(BUILD_IR, "cohere_decoder_build_ir")
    item = {"when": {"config_key": "artifact_scope", "in": ["a", "b"]}}
    assert build_ir._template_item_is_active(item, {"artifact_scope": "a"})
    assert not build_ir._template_item_is_active(item, {"artifact_scope": "c"})
    invalid = {"when": {"config_key": "artifact_scope", "in": []}}
    try:
        build_ir._template_item_is_active(invalid, {"artifact_scope": "a"})
    except RuntimeError as error:
        assert "nonempty list" in str(error)
    else:
        raise AssertionError("empty membership condition did not fail closed")


def test_codegen_exposes_bounded_generated_decoder_and_unified_scope():
    source = CODEGEN.read_text(encoding="utf-8")
    assert "ck_model_run_audio_decoder" in source
    assert "ck_model_audio_decoder_workspace_bytes" in source
    assert "ck_model_run_audio_decoder_last" in source
    assert "ck_model_audio_decoder_cached_prefill" in source
    assert "ck_model_audio_decoder_cached_step" in source
    assert "last_only ? 1 : token_count" in source
    assert "token_count > {token_capacity}" in source
    assert '"audio_transcription"' in source
    assert "_AUDIO_DECODER_BLOCK_OPS" in source
