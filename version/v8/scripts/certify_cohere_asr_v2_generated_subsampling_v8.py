#!/usr/bin/env python3
from __future__ import annotations

"""Certify generated-C Cohere ASR v2 BF16 subsampling against pinned X-Ray."""

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

import certify_parakeet_generated_frontend_v8 as common


F32P = ctypes.POINTER(ctypes.c_float)
SCRIPT_DIR = Path(__file__).resolve().parent
V8_ROOT = SCRIPT_DIR.parent
COMPILER_SOURCES = {
    "circuit": V8_ROOT / "circuits" / "cohere_asr_v2.json",
    "build_ir": SCRIPT_DIR / "build_ir_v8.py",
    "codegen": SCRIPT_DIR / "codegen_v8.py",
    "codegen_core": SCRIPT_DIR / "codegen_core_v8.py",
    "converter": SCRIPT_DIR / "convert_safetensors_to_bump_v8.py",
    "certifier": Path(__file__).resolve(),
}


def _fixture(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    with np.load(path, allow_pickle=False) as fixture:
        for key in ("input_features", "attention_mask", "encoder_module__subsampler"):
            if key not in fixture:
                raise ValueError(f"fixture missing {key}")
        features = fixture["input_features"]
        mask = fixture["attention_mask"]
        expected = fixture["encoder_module__subsampler"]
    if features.dtype != np.float32 or features.ndim != 3 or features.shape[0] != 1:
        raise ValueError("input_features must be float32 [1, frames, channels]")
    if mask.shape != features.shape[:2] or mask.dtype not in (np.bool_, np.int64):
        raise ValueError("attention_mask must match the feature-frame extent")
    if expected.dtype != np.float32 or expected.ndim != 3 or expected.shape[0] != 1:
        raise ValueError("encoder_module__subsampler must be float32 [1, frames, hidden]")
    live = int(np.count_nonzero(mask[0]))
    if live <= 0 or not np.all(mask[0, :live]) or np.any(mask[0, live:]):
        raise ValueError("attention_mask must contain one contiguous live prefix")
    return np.ascontiguousarray(features[0]), np.ascontiguousarray(expected[0]), live


def _comparison(actual: np.ndarray, expected: np.ndarray) -> dict[str, object]:
    if actual.shape != expected.shape:
        return {"shape_exact": False, "actual_shape": list(actual.shape),
                "expected_shape": list(expected.shape)}
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    actual_bits = actual.view(np.uint32)
    expected_bits = expected.view(np.uint32)
    return {
        "shape_exact": True,
        "finite": bool(np.isfinite(actual).all()),
        "bit_exact": bool(np.array_equal(actual_bits, expected_bits)),
        "different_values": int(np.count_nonzero(actual_bits != expected_bits)),
        "max_abs": float(np.max(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
    }


def certify(runtime_dir: Path, weights: Path, manifest_map: Path,
            fixture_path: Path, build_manifest_path: Path) -> dict[str, object]:
    runtime_dir = runtime_dir.resolve()
    common._validate_build_manifest(
        build_manifest_path, runtime_dir, manifest_map, COMPILER_SOURCES
    )
    features, expected, live_frames = _fixture(fixture_path)
    library = ctypes.CDLL(str(runtime_dir / "libmodel.so"))
    loaded = common._verify_loaded_libraries(
        library,
        runtime_dir,
        {
            "model_library": "ck_model_run_audio_subsampling",
            "engine_library":
                "audio_fastconformer_subsampling_pytorch_bf16_storage_workspace",
            "tokenizer_library": "ck_tokenizer_create",
        },
    )
    library.ck_model_init_with_manifest.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    library.ck_model_init_with_manifest.restype = ctypes.c_int
    library.ck_model_free.argtypes = []
    library.ck_model_audio_subsampling_workspace_bytes.argtypes = [ctypes.c_int]
    library.ck_model_audio_subsampling_workspace_bytes.restype = ctypes.c_size_t
    library.ck_model_run_audio_subsampling.argtypes = [
        F32P, ctypes.c_int, ctypes.c_int, F32P, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_size_t,
    ]
    library.ck_model_run_audio_subsampling.restype = ctypes.c_int

    init_status = int(library.ck_model_init_with_manifest(
        str(weights.resolve()).encode(), str(manifest_map.resolve()).encode()
    ))
    output = np.full_like(expected, np.nan)
    repeated = np.full_like(expected, np.nan)
    unaligned_output = np.full_like(expected, np.nan)
    undersized_output = np.full_like(expected, np.float32(123.5))
    output_frames = ctypes.c_int(-1)
    repeated_frames = ctypes.c_int(-1)
    unaligned_frames = ctypes.c_int(-1)
    undersized_frames = ctypes.c_int(-1)
    workspace_bytes = 0
    statuses = {"init": init_status, "run": -1, "repeat": -1,
                "unaligned": -1, "undersized": -1, "null": -1}
    elapsed = 0.0
    try:
        if init_status == 0:
            workspace_bytes = int(
                library.ck_model_audio_subsampling_workspace_bytes(features.shape[0])
            )
            if workspace_bytes <= 1:
                raise RuntimeError("generated runtime returned invalid workspace extent")
            workspace = np.empty(workspace_bytes, np.uint8)
            raw_unaligned = np.empty(workspace_bytes + 1, np.uint8)
            started = time.perf_counter()
            call_prefix = (
                features.ctypes.data_as(F32P), features.shape[0], live_frames,
            )
            statuses["run"] = int(library.ck_model_run_audio_subsampling(
                *call_prefix, output.ctypes.data_as(F32P), output.shape[0],
                ctypes.byref(output_frames), workspace.ctypes.data, workspace_bytes
            ))
            statuses["repeat"] = int(library.ck_model_run_audio_subsampling(
                *call_prefix, repeated.ctypes.data_as(F32P), repeated.shape[0],
                ctypes.byref(repeated_frames), workspace.ctypes.data, workspace_bytes
            ))
            statuses["unaligned"] = int(library.ck_model_run_audio_subsampling(
                *call_prefix, unaligned_output.ctypes.data_as(F32P),
                unaligned_output.shape[0], ctypes.byref(unaligned_frames),
                raw_unaligned[1:].ctypes.data, workspace_bytes
            ))
            statuses["undersized"] = int(library.ck_model_run_audio_subsampling(
                *call_prefix, undersized_output.ctypes.data_as(F32P),
                undersized_output.shape[0], ctypes.byref(undersized_frames),
                workspace.ctypes.data, workspace_bytes - 1
            ))
            statuses["null"] = int(library.ck_model_run_audio_subsampling(
                *call_prefix, undersized_output.ctypes.data_as(F32P),
                undersized_output.shape[0], ctypes.byref(undersized_frames),
                None, workspace_bytes
            ))
            elapsed = time.perf_counter() - started
    finally:
        library.ck_model_free()

    comparison = _comparison(output, expected)
    repeat_comparison = _comparison(repeated, expected)
    unaligned_comparison = _comparison(unaligned_output, expected)
    checks = {
        "init_success": statuses["init"] == 0,
        "run_success": statuses["run"] == 0,
        "repeat_success": statuses["repeat"] == 0,
        "unaligned_workspace_success": statuses["unaligned"] == 0,
        "undersized_workspace_rejected": statuses["undersized"] == -3,
        "null_workspace_rejected": statuses["null"] == -1,
        "undersized_output_unchanged": bool(
            np.all(undersized_output == np.float32(123.5))
        ),
        "output_frames_exact": output_frames.value == expected.shape[0],
        "repeat_frames_exact": repeated_frames.value == expected.shape[0],
        "unaligned_frames_exact": unaligned_frames.value == expected.shape[0],
        "output_bit_exact": comparison.get("bit_exact") is True,
        "repeat_bit_exact": repeat_comparison.get("bit_exact") is True,
        "unaligned_bit_exact": unaligned_comparison.get("bit_exact") is True,
    }
    return {
        "schema": "cke.cohere_asr_v2.generated_subsampling_certification.v1",
        "status": "pass" if all(checks.values()) else "fail",
        "scope": "generated_c_subsampling_from_pinned_reference_features",
        "checks": checks,
        "statuses": statuses,
        "numerical": {"primary": comparison, "repeat": repeat_comparison,
                      "unaligned_workspace": unaligned_comparison},
        "execution": {"elapsed_seconds": elapsed,
                      "feature_frames": features.shape[0],
                      "live_feature_frames": live_frames,
                      "subsampling_frames": output_frames.value,
                      "workspace_bytes": workspace_bytes},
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
            "production_kernel_explicit_heap_calls": "none_in_compound_provider",
            "external_library_execution":
                "oneDNN object creation may allocate and remains outside this claim",
        },
        "claim_boundary": {
            "frontend": "separately_certified",
            "subsampling": "certified_pinned_nano_short_fixture",
            "encoder_blocks": "not_generated_by_this_bundle",
            "decoder": "not_generated_by_this_bundle",
            "alignment": "not_generated_by_this_bundle",
            "standalone_transcription": "python_hosted_native_composition_only",
        },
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
    missing = [name for name in ("build_manifest", "weights", "fixture", "output")
               if getattr(args, name) is None]
    if missing:
        parser.error("certification requires: " + ", ".join(missing))
    report = certify(
        args.runtime_dir, args.weights, args.manifest_map,
        args.fixture, args.build_manifest
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
