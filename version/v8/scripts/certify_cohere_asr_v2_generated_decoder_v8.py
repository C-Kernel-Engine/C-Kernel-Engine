#!/usr/bin/env python3
"""Certify generated-C Cohere ASR v2 greedy decoding on a pinned fixture."""

from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

import certify_parakeet_generated_frontend_v8 as common


F32P = ctypes.POINTER(ctypes.c_float)
I32P = ctypes.POINTER(ctypes.c_int32)
SCRIPT_DIR = Path(__file__).resolve().parent
V8_ROOT = SCRIPT_DIR.parent
COMPILER_SOURCES = {
    "circuit": V8_ROOT / "circuits" / "cohere_asr_v2.json",
    "decoder_block_map": V8_ROOT / "kernel_maps" /
        "audio_transformer_decoder_block_pytorch_bf16_storage_workspace.json",
    "decoder_finalizer_map": V8_ROOT / "kernel_maps" /
        "audio_transformer_decoder_finalize_pytorch_bf16_storage_workspace.json",
    "numerical_contracts": V8_ROOT / "contracts" / "numerical_execution.json",
    "build_ir": SCRIPT_DIR / "build_ir_v8.py",
    "codegen": SCRIPT_DIR / "codegen_v8.py",
    "codegen_core": SCRIPT_DIR / "codegen_core_v8.py",
    "converter": SCRIPT_DIR / "convert_safetensors_to_bump_v8.py",
    "certifier": Path(__file__).resolve(),
}


def _fixture(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as fixture:
        required = {"decoder_input_ids", "encoder_bridge", "generated_sequences"}
        missing = sorted(required.difference(fixture.files))
        if missing:
            raise ValueError(f"fixture missing decoder tensors: {missing}")
        prompt = np.ascontiguousarray(fixture["decoder_input_ids"][0], dtype=np.int32)
        encoder = np.ascontiguousarray(fixture["encoder_bridge"][0])
        expected = np.ascontiguousarray(
            fixture["generated_sequences"][0], dtype=np.int32
        )
    if prompt.ndim != 1 or prompt.size == 0:
        raise ValueError("decoder_input_ids must be a nonempty vector")
    if encoder.dtype != np.float32 or encoder.ndim != 2 or encoder.size == 0:
        raise ValueError("encoder_bridge must be nonempty float32 [frames, width]")
    if expected.ndim != 1 or expected.size <= prompt.size:
        raise ValueError("generated_sequences must extend the decoder prompt")
    if not np.array_equal(expected[: prompt.size], prompt):
        raise ValueError("generated sequence does not begin with decoder prompt")
    if not np.isfinite(encoder).all():
        raise ValueError("encoder bridge contains non-finite values")
    return prompt, encoder, expected


def _bind(library: ctypes.CDLL) -> None:
    library.ck_model_init_with_manifest.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    library.ck_model_init_with_manifest.restype = ctypes.c_int
    library.ck_model_free.argtypes = []
    library.ck_model_audio_decoder_token_capacity.restype = ctypes.c_int
    library.ck_model_audio_decoder_encoder_frame_capacity.restype = ctypes.c_int
    library.ck_model_audio_decoder_vocab_size.restype = ctypes.c_int
    library.ck_model_audio_decoder_workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    library.ck_model_audio_decoder_workspace_bytes.restype = ctypes.c_size_t
    library.ck_model_run_audio_decoder.argtypes = [
        I32P, ctypes.c_int, F32P, ctypes.c_int, F32P, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    library.ck_model_run_audio_decoder.restype = ctypes.c_int


def _call(
    library: ctypes.CDLL,
    tokens: np.ndarray,
    encoder: np.ndarray,
    logits: np.ndarray,
    workspace: np.ndarray,
    workspace_bytes: int,
) -> tuple[int, float]:
    started = time.perf_counter()
    status = int(library.ck_model_run_audio_decoder(
        tokens.ctypes.data_as(I32P), tokens.size,
        encoder.ctypes.data_as(F32P), encoder.shape[0],
        logits.ctypes.data_as(F32P), logits.shape[0],
        ctypes.c_void_p(workspace.ctypes.data), workspace_bytes,
    ))
    return status, time.perf_counter() - started


def certify(
    runtime_dir: Path,
    weights: Path,
    manifest_map: Path,
    fixture_path: Path,
    build_manifest_path: Path,
) -> dict[str, object]:
    runtime_dir = runtime_dir.resolve()
    common._validate_build_manifest(
        build_manifest_path, runtime_dir, manifest_map, COMPILER_SOURCES
    )
    prompt, encoder, expected = _fixture(fixture_path)
    library = ctypes.CDLL(str(runtime_dir / "libmodel.so"))
    loaded = common._verify_loaded_libraries(
        library,
        runtime_dir,
        {
            "model_library": "ck_model_run_audio_decoder",
            "engine_library":
                "audio_transformer_decoder_block_pytorch_bf16_storage_workspace",
        },
    )
    _bind(library)
    init_status = int(library.ck_model_init_with_manifest(
        str(weights.resolve()).encode(), str(manifest_map.resolve()).encode()
    ))
    statuses: dict[str, int] = {"primary": -999, "repeat": -999,
                               "undersized": -999, "null": -999}
    timings: list[float] = []
    actual = prompt.tolist()
    repeat_exact = False
    finite = False
    undersized_unchanged = False
    workspace_bytes = 0
    token_capacity = int(library.ck_model_audio_decoder_token_capacity())
    encoder_capacity = int(
        library.ck_model_audio_decoder_encoder_frame_capacity()
    )
    vocab_size = int(library.ck_model_audio_decoder_vocab_size())
    try:
        if init_status == 0:
            workspace_bytes = int(library.ck_model_audio_decoder_workspace_bytes(
                token_capacity, encoder.shape[0]
            ))
            if workspace_bytes <= 1 or vocab_size <= 0:
                raise RuntimeError("generated runtime returned invalid decoder geometry")
            workspace = np.empty(workspace_bytes, dtype=np.uint8)
            logits = np.empty((token_capacity, vocab_size), dtype=np.float32)
            last_logits: np.ndarray | None = None
            while len(actual) < min(expected.size, token_capacity):
                tokens = np.ascontiguousarray(actual, dtype=np.int32)
                status, elapsed = _call(
                    library, tokens, encoder, logits, workspace, workspace_bytes
                )
                statuses["primary"] = status
                timings.append(elapsed)
                if status != 0:
                    break
                last_logits = logits[tokens.size - 1].copy()
                if not np.isfinite(last_logits).all():
                    break
                next_token = int(np.argmax(last_logits))
                actual.append(next_token)
                if next_token == 3:
                    break
            finite = last_logits is not None and bool(np.isfinite(last_logits).all())
            if statuses["primary"] == 0 and last_logits is not None:
                tokens = np.ascontiguousarray(actual[:-1], dtype=np.int32)
                repeated = np.empty_like(logits)
                status, elapsed = _call(
                    library, tokens, encoder, repeated, workspace, workspace_bytes
                )
                statuses["repeat"] = status
                timings.append(elapsed)
                repeat_exact = bool(
                    status == 0 and np.array_equal(
                        repeated[tokens.size - 1].view(np.uint32),
                        last_logits.view(np.uint32),
                    )
                )
                rejected = np.full_like(logits, np.float32(123.5))
                statuses["undersized"], _ = _call(
                    library, tokens, encoder, rejected, workspace,
                    max(0, int(library.ck_model_audio_decoder_workspace_bytes(
                        tokens.size, encoder.shape[0]
                    )) - 1),
                )
                undersized_unchanged = bool(
                    np.all(rejected == np.float32(123.5))
                )
                statuses["null"] = int(library.ck_model_run_audio_decoder(
                    tokens.ctypes.data_as(I32P), tokens.size,
                    encoder.ctypes.data_as(F32P), encoder.shape[0],
                    rejected.ctypes.data_as(F32P), rejected.shape[0],
                    None, workspace_bytes,
                ))
    finally:
        library.ck_model_free()

    actual_array = np.asarray(actual, dtype=np.int32)
    common_length = min(actual_array.size, expected.size)
    differences = np.flatnonzero(
        actual_array[:common_length] != expected[:common_length]
    )
    first_divergence = (
        int(differences[0]) if differences.size else
        common_length if actual_array.size != expected.size else None
    )
    checks = {
        "init_success": init_status == 0,
        "capacity_covers_fixture": token_capacity >= expected.size,
        "encoder_capacity_covers_fixture": encoder_capacity >= encoder.shape[0],
        "all_logits_finite": finite,
        "greedy_trajectory_exact": first_divergence is None,
        "eos_reached": bool(actual_array.size and actual_array[-1] == 3),
        "repeat_last_step_bit_exact": repeat_exact,
        "undersized_workspace_rejected": statuses["undersized"] == -2,
        "undersized_output_unchanged": undersized_unchanged,
        "null_workspace_rejected": statuses["null"] == -1,
    }
    return {
        "schema": "cke.cohere_asr_v2.generated_decoder_certification.v1",
        "status": "pass" if all(checks.values()) else "fail",
        "scope": "generated_c_embedding_4_decoder_blocks_final_norm_tied_head_greedy",
        "checks": checks,
        "statuses": {"init": init_status, **statuses},
        "trajectory": {
            "prompt": prompt.tolist(),
            "actual": actual_array.tolist(),
            "expected": expected.tolist(),
            "first_divergence": first_divergence,
        },
        "execution": {
            "token_capacity": token_capacity,
            "encoder_frame_capacity": encoder_capacity,
            "encoder_frames": encoder.shape[0],
            "vocab_size": vocab_size,
            "workspace_bytes_at_capacity": workspace_bytes,
            "decoder_calls": len(timings),
            "decoder_seconds": sum(timings),
            "mean_call_seconds": sum(timings) / len(timings) if timings else None,
            "timing_classification": "diagnostic_full_history_recompute",
        },
        "identity": {
            "weights": common._identity(weights),
            "manifest_map": common._identity(manifest_map),
            "fixture": common._identity(fixture_path),
            "build_manifest": common._identity(build_manifest_path),
            "loaded_libraries": {
                name: common._identity(path) for name, path in loaded.items()
            },
        },
        "allocation_claim": {
            "tensor_scratch": "caller_owned_and_capacity_checked",
            "production_kernel_explicit_heap_calls":
                "none_in_generated_decoder_compound_provider",
            "external_library_execution":
                "oneDNN object creation may allocate and remains outside this claim",
        },
        "limitations": [
            "This correctness path recomputes the complete decoder history per token",
            "The generated decoder is bounded to its declared token capacity",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--manifest-map", type=Path, required=True)
    parser.add_argument("--snapshot-build-manifest", type=Path)
    parser.add_argument("--build-manifest", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.snapshot_build_manifest:
        manifest = common.create_build_manifest(
            args.runtime_dir, args.manifest_map, COMPILER_SOURCES
        )
        args.snapshot_build_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot_build_manifest.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(manifest, indent=2))
        return 0
    missing = [
        name for name in ("build_manifest", "weights", "fixture", "output")
        if getattr(args, name) is None
    ]
    if missing:
        parser.error("certification requires: " + ", ".join(missing))
    try:
        report = certify(
            args.runtime_dir, args.weights, args.manifest_map,
            args.fixture, args.build_manifest,
        )
    except Exception as error:
        report = {
            "schema": "cke.cohere_asr_v2.generated_decoder_certification.v1",
            "status": "error",
            "error": {"type": type(error).__name__, "message": str(error)},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
