#!/usr/bin/env python3
from __future__ import annotations

"""Certify the complete generated-C Cohere ASR v2 Nano encoder."""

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
    "subsampling_map": V8_ROOT / "kernel_maps" /
        "audio_fastconformer_subsampling_pytorch_bf16_storage_workspace.json",
    "block_map": V8_ROOT / "kernel_maps" /
        "audio_fastconformer_block_pytorch_bf16_storage_workspace.json",
    "finalizer_map": V8_ROOT / "kernel_maps" /
        "audio_encoder_finalize_pytorch_bf16_storage_workspace.json",
    "numerical_contracts": V8_ROOT / "contracts" / "numerical_execution.json",
    "build_ir": SCRIPT_DIR / "build_ir_v8.py",
    "codegen": SCRIPT_DIR / "codegen_v8.py",
    "codegen_core": SCRIPT_DIR / "codegen_core_v8.py",
    "converter": SCRIPT_DIR / "convert_safetensors_to_bump_v8.py",
    "certifier": Path(__file__).resolve(),
}


def _fixture(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    with np.load(path, allow_pickle=False) as fixture:
        required = {"input_features", "attention_mask", "encoder_bridge"}
        missing = sorted(required.difference(fixture.files))
        if missing:
            raise ValueError(f"fixture missing complete-encoder tensors: {missing}")
        features = np.ascontiguousarray(fixture["input_features"][0])
        mask = np.ascontiguousarray(fixture["attention_mask"][0])
        expected = np.ascontiguousarray(fixture["encoder_bridge"][0])
    if features.dtype != np.float32 or features.ndim != 2:
        raise ValueError("input_features must be float32 [frames, mel_bins]")
    if expected.dtype != np.float32 or expected.ndim != 2:
        raise ValueError("encoder_bridge must be float32 [frames, decoder_width]")
    if mask.ndim != 1 or mask.shape[0] != features.shape[0]:
        raise ValueError("attention_mask must cover every feature frame")
    live_frames = int(np.count_nonzero(mask))
    if live_frames <= 0 or not bool(np.all(mask[:live_frames])) or bool(
        np.any(mask[live_frames:])
    ):
        raise ValueError("attention_mask must describe one contiguous live prefix")
    if not np.isfinite(features).all() or not np.isfinite(expected).all():
        raise ValueError("complete-encoder fixture contains non-finite values")
    return features, expected, live_frames


def _comparison(actual: np.ndarray, expected: np.ndarray) -> dict[str, object]:
    if actual.shape != expected.shape:
        return {
            "shape_exact": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
        }
    actual_bits = actual.view(np.uint32)
    expected_bits = expected.view(np.uint32)
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "shape_exact": True,
        "finite": bool(np.isfinite(actual).all()),
        "bit_exact": bool(np.array_equal(actual_bits, expected_bits)),
        "different_values": int(np.count_nonzero(actual_bits != expected_bits)),
        "max_abs": float(np.max(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
    }


def _run(library: ctypes.CDLL, features: np.ndarray, live_frames: int,
         output_capacity: int, output_width: int, workspace_pointer: int,
         workspace_bytes: int) -> tuple[int, int, np.ndarray, float]:
    output = np.empty((output_capacity, output_width), dtype=np.float32)
    output_frames = ctypes.c_int(-1)
    started = time.perf_counter()
    status = int(library.ck_model_run_audio_encoder(
        features.ctypes.data_as(F32P), features.shape[0], live_frames,
        output.ctypes.data_as(F32P), output_capacity,
        ctypes.byref(output_frames), ctypes.c_void_p(workspace_pointer),
        workspace_bytes,
    ))
    elapsed = time.perf_counter() - started
    frames = int(output_frames.value)
    actual = output[:frames].copy() if 0 <= frames <= output_capacity else output[:0]
    return status, frames, actual, elapsed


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
            "model_library": "ck_model_run_audio_encoder",
            "engine_library":
                "audio_fastconformer_block_pytorch_bf16_storage_workspace",
        },
    )
    library.ck_model_init_with_manifest.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    library.ck_model_init_with_manifest.restype = ctypes.c_int
    library.ck_model_free.argtypes = []
    library.ck_model_audio_encoder_workspace_bytes.argtypes = [
        ctypes.c_int, ctypes.c_int,
    ]
    library.ck_model_audio_encoder_workspace_bytes.restype = ctypes.c_size_t
    library.ck_model_run_audio_encoder.argtypes = [
        F32P, ctypes.c_int, ctypes.c_int, F32P, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_size_t,
    ]
    library.ck_model_run_audio_encoder.restype = ctypes.c_int

    init_status = int(library.ck_model_init_with_manifest(
        str(weights.resolve()).encode(), str(manifest_map.resolve()).encode()
    ))
    workspace_bytes = 0
    statuses = {"primary": -999, "repeat": -999, "unaligned": -999,
                "undersized": -999, "null": -999}
    frames = {"primary": -1, "repeat": -1, "unaligned": -1}
    comparisons: dict[str, dict[str, object]] = {}
    timings: dict[str, float] = {}
    undersized_unchanged = False
    try:
        if init_status == 0:
            output_capacity = expected.shape[0]
            output_width = expected.shape[1]
            workspace_bytes = int(library.ck_model_audio_encoder_workspace_bytes(
                features.shape[0], output_capacity
            ))
            if workspace_bytes <= 1:
                raise RuntimeError("generated runtime returned invalid encoder workspace")
            workspace = np.empty(workspace_bytes, dtype=np.uint8)
            unaligned = np.empty(workspace_bytes + 1, dtype=np.uint8)
            for name, pointer in (
                ("primary", workspace.ctypes.data),
                ("repeat", workspace.ctypes.data),
                ("unaligned", unaligned[1:].ctypes.data),
            ):
                status, count, actual, elapsed = _run(
                    library, features, live_frames, output_capacity, output_width,
                    pointer, workspace_bytes,
                )
                statuses[name] = status
                frames[name] = count
                timings[f"{name}_seconds"] = elapsed
                comparisons[name] = _comparison(actual, expected)

            rejected = np.full(
                (output_capacity, output_width), np.float32(123.5), np.float32
            )
            rejected_frames = ctypes.c_int(-1)
            statuses["undersized"] = int(library.ck_model_run_audio_encoder(
                features.ctypes.data_as(F32P), features.shape[0], live_frames,
                rejected.ctypes.data_as(F32P), output_capacity,
                ctypes.byref(rejected_frames), workspace.ctypes.data,
                workspace_bytes - 1,
            ))
            undersized_unchanged = bool(
                rejected_frames.value == -1 and
                np.all(rejected == np.float32(123.5))
            )
            statuses["null"] = int(library.ck_model_run_audio_encoder(
                features.ctypes.data_as(F32P), features.shape[0], live_frames,
                rejected.ctypes.data_as(F32P), output_capacity,
                ctypes.byref(rejected_frames), None, workspace_bytes,
            ))
    finally:
        library.ck_model_free()

    checks = {
        "init_success": init_status == 0,
        "primary_call_succeeds": statuses["primary"] == 0,
        "repeat_call_succeeds": statuses["repeat"] == 0,
        "unaligned_workspace_call_succeeds": statuses["unaligned"] == 0,
        "output_frame_count_exact": all(
            frames[name] == expected.shape[0]
            for name in ("primary", "repeat", "unaligned")
        ),
        "primary_output_bit_exact": comparisons.get("primary", {}).get(
            "bit_exact"
        ) is True,
        "repeat_output_bit_exact": comparisons.get("repeat", {}).get(
            "bit_exact"
        ) is True,
        "unaligned_workspace_output_bit_exact": comparisons.get(
            "unaligned", {}
        ).get("bit_exact") is True,
        "undersized_workspace_rejected": statuses["undersized"] == -2,
        "undersized_output_unchanged": undersized_unchanged,
        "null_workspace_rejected": statuses["null"] == -1,
    }
    return {
        "schema": "cke.cohere_asr_v2.generated_encoder_certification.v1",
        "status": "pass" if all(checks.values()) else "fail",
        "scope": "generated_c_subsampling_24_blocks_final_norm_encoder_bridge",
        "checks": checks,
        "statuses": {"init": init_status, **statuses},
        "frames": frames,
        "numerical": comparisons,
        "execution": {
            **timings,
            "feature_frames": features.shape[0],
            "live_feature_frames": live_frames,
            "encoder_frames": expected.shape[0],
            "decoder_width": expected.shape[1],
            "workspace_bytes": workspace_bytes,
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
                "none_in_generated_encoder_compound_providers",
            "external_library_execution":
                "oneDNN object creation may allocate and remains outside this claim",
        },
        "claim_boundary": {
            "frontend": "separately_certified",
            "encoder": "certified_pinned_nano_short_fixture_complete_path",
            "decoder": "not_generated_by_this_bundle",
            "alignment": "not_generated_by_this_bundle",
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
    missing = [
        name for name in ("build_manifest", "weights", "fixture", "output")
        if getattr(args, name) is None
    ]
    if missing:
        parser.error("certification requires: " + ", ".join(missing))
    report = certify(
        args.runtime_dir, args.weights, args.manifest_map,
        args.fixture, args.build_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
