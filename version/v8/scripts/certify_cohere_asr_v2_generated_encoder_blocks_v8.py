#!/usr/bin/env python3
from __future__ import annotations

"""Certify generated-C Cohere ASR v2 Nano encoder blocks against pinned X-Ray."""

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
    "kernel_map": V8_ROOT / "kernel_maps" /
        "audio_fastconformer_block_pytorch_bf16_storage_workspace.json",
    "numerical_contracts": V8_ROOT / "contracts" / "numerical_execution.json",
    "build_ir": SCRIPT_DIR / "build_ir_v8.py",
    "codegen": SCRIPT_DIR / "codegen_v8.py",
    "codegen_core": SCRIPT_DIR / "codegen_core_v8.py",
    "converter": SCRIPT_DIR / "convert_safetensors_to_bump_v8.py",
    "certifier": Path(__file__).resolve(),
}


def _fixture(path: Path) -> list[np.ndarray]:
    with np.load(path, allow_pickle=False) as fixture:
        names = [f"encoder_hidden_{layer:02d}" for layer in range(25)]
        missing = [name for name in names if name not in fixture]
        if missing:
            raise ValueError(f"fixture missing encoder checkpoints: {missing}")
        values = [np.ascontiguousarray(fixture[name][0]) for name in names]
    shape = values[0].shape
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("encoder checkpoints must be [frames, hidden]")
    for layer, value in enumerate(values):
        if value.dtype != np.float32 or value.shape != shape:
            raise ValueError(
                f"encoder checkpoint {layer} has {value.dtype}/{value.shape}, "
                f"expected float32/{shape}"
            )
        if not np.isfinite(value).all():
            raise ValueError(f"encoder checkpoint {layer} is non-finite")
    return values


def _comparison(actual: np.ndarray, expected: np.ndarray) -> dict[str, object]:
    if actual.shape != expected.shape:
        return {"shape_exact": False, "actual_shape": list(actual.shape),
                "expected_shape": list(expected.shape)}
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


def _run_layers(library: ctypes.CDLL, checkpoints: list[np.ndarray],
                workspace_pointer: int, workspace_bytes: int
                ) -> tuple[list[dict[str, object]], list[int], float]:
    value = checkpoints[0].copy()
    output = np.empty_like(value)
    comparisons: list[dict[str, object]] = []
    statuses: list[int] = []
    started = time.perf_counter()
    for layer in range(24):
        status = int(library.ck_model_run_audio_fastconformer_block(
            layer, value.ctypes.data_as(F32P), None, value.shape[0],
            output.ctypes.data_as(F32P), ctypes.c_void_p(workspace_pointer),
            workspace_bytes,
        ))
        statuses.append(status)
        comparisons.append({"layer": layer, **_comparison(
            output, checkpoints[layer + 1]
        )})
        value, output = output, value
    return comparisons, statuses, time.perf_counter() - started


def certify(runtime_dir: Path, weights: Path, manifest_map: Path,
            fixture_path: Path, build_manifest_path: Path) -> dict[str, object]:
    runtime_dir = runtime_dir.resolve()
    common._validate_build_manifest(
        build_manifest_path, runtime_dir, manifest_map, COMPILER_SOURCES
    )
    checkpoints = _fixture(fixture_path)
    library = ctypes.CDLL(str(runtime_dir / "libmodel.so"))
    loaded = common._verify_loaded_libraries(
        library,
        runtime_dir,
        {
            "model_library": "ck_model_run_audio_fastconformer_block",
            "engine_library":
                "audio_fastconformer_block_pytorch_bf16_storage_workspace",
        },
    )
    library.ck_model_init_with_manifest.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    library.ck_model_init_with_manifest.restype = ctypes.c_int
    library.ck_model_free.argtypes = []
    library.ck_model_audio_fastconformer_block_workspace_bytes.argtypes = [
        ctypes.c_int,
    ]
    library.ck_model_audio_fastconformer_block_workspace_bytes.restype = ctypes.c_size_t
    library.ck_model_run_audio_fastconformer_block.argtypes = [
        ctypes.c_int, F32P, ctypes.c_void_p, ctypes.c_int, F32P,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    library.ck_model_run_audio_fastconformer_block.restype = ctypes.c_int

    init_status = int(library.ck_model_init_with_manifest(
        str(weights.resolve()).encode(), str(manifest_map.resolve()).encode()
    ))
    primary: list[dict[str, object]] = []
    repeated: list[dict[str, object]] = []
    primary_statuses: list[int] = []
    repeated_statuses: list[int] = []
    elapsed = repeat_elapsed = 0.0
    workspace_bytes = 0
    edge_statuses = {"unaligned": -999, "in_place": -999,
                     "undersized": -999, "null": -999}
    unaligned_comparison: dict[str, object] = {}
    in_place_comparison: dict[str, object] = {}
    unchanged = False
    try:
        if init_status == 0:
            frames = checkpoints[0].shape[0]
            workspace_bytes = int(
                library.ck_model_audio_fastconformer_block_workspace_bytes(frames)
            )
            if workspace_bytes <= 1:
                raise RuntimeError("generated runtime returned invalid block workspace")
            workspace = np.empty(workspace_bytes, np.uint8)
            unaligned = np.empty(workspace_bytes + 1, np.uint8)
            primary, primary_statuses, elapsed = _run_layers(
                library, checkpoints, workspace.ctypes.data, workspace_bytes
            )
            repeated, repeated_statuses, repeat_elapsed = _run_layers(
                library, checkpoints, workspace.ctypes.data, workspace_bytes
            )
            edge_output = np.empty_like(checkpoints[0])
            edge_statuses["unaligned"] = int(
                library.ck_model_run_audio_fastconformer_block(
                    0, checkpoints[0].ctypes.data_as(F32P), None, frames,
                    edge_output.ctypes.data_as(F32P),
                    ctypes.c_void_p(unaligned[1:].ctypes.data), workspace_bytes,
                )
            )
            unaligned_comparison = _comparison(edge_output, checkpoints[1])
            in_place = checkpoints[0].copy()
            edge_statuses["in_place"] = int(
                library.ck_model_run_audio_fastconformer_block(
                    0, in_place.ctypes.data_as(F32P), None, frames,
                    in_place.ctypes.data_as(F32P), workspace.ctypes.data,
                    workspace_bytes,
                )
            )
            in_place_comparison = _comparison(in_place, checkpoints[1])
            rejected = np.full_like(checkpoints[0], np.float32(123.5))
            edge_statuses["undersized"] = int(
                library.ck_model_run_audio_fastconformer_block(
                    0, checkpoints[0].ctypes.data_as(F32P), None, frames,
                    rejected.ctypes.data_as(F32P), workspace.ctypes.data,
                    workspace_bytes - 1,
                )
            )
            unchanged = bool(np.all(rejected == np.float32(123.5)))
            edge_statuses["null"] = int(
                library.ck_model_run_audio_fastconformer_block(
                    0, checkpoints[0].ctypes.data_as(F32P), None, frames,
                    rejected.ctypes.data_as(F32P), None, workspace_bytes,
                )
            )
    finally:
        library.ck_model_free()

    checks = {
        "init_success": init_status == 0,
        "all_primary_calls_succeed": primary_statuses == [0] * 24,
        "all_repeat_calls_succeed": repeated_statuses == [0] * 24,
        "all_24_primary_layers_bit_exact": len(primary) == 24 and all(
            row.get("bit_exact") is True for row in primary
        ),
        "all_24_repeat_layers_bit_exact": len(repeated) == 24 and all(
            row.get("bit_exact") is True for row in repeated
        ),
        "unaligned_workspace_bit_exact": (
            edge_statuses["unaligned"] == 0 and
            unaligned_comparison.get("bit_exact") is True
        ),
        "exact_input_output_alias_bit_exact": (
            edge_statuses["in_place"] == 0 and
            in_place_comparison.get("bit_exact") is True
        ),
        "undersized_workspace_rejected": edge_statuses["undersized"] == -3,
        "undersized_output_unchanged": unchanged,
        "null_workspace_rejected": edge_statuses["null"] == -1,
    }
    return {
        "schema": "cke.cohere_asr_v2.generated_encoder_blocks_certification.v1",
        "status": "pass" if all(checks.values()) else "fail",
        "scope": "generated_c_24_block_encoder_seeded_from_pinned_subsampler_output",
        "checks": checks,
        "statuses": {"init": init_status, "primary": primary_statuses,
                     "repeat": repeated_statuses, **edge_statuses},
        "numerical": {"primary": primary, "repeat": repeated,
                      "unaligned_workspace": unaligned_comparison,
                      "exact_input_output_alias": in_place_comparison},
        "execution": {"primary_seconds": elapsed,
                      "repeat_seconds": repeat_elapsed,
                      "frames": checkpoints[0].shape[0],
                      "hidden_size": checkpoints[0].shape[1],
                      "layers": 24, "workspace_bytes": workspace_bytes},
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
            "subsampling": "separately_certified",
            "encoder_blocks": "certified_pinned_nano_short_fixture_all_24_layers",
            "encoder_final_norm_and_bridge": "not_generated_by_this_bundle",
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
    missing = [name for name in ("build_manifest", "weights", "fixture", "output")
               if getattr(args, name) is None]
    if missing:
        parser.error("certification requires: " + ", ".join(missing))
    report = certify(
        args.runtime_dir, args.weights, args.manifest_map,
        args.fixture, args.build_manifest
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
