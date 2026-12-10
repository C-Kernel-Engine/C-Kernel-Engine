#!/usr/bin/env python3
"""Run one generated-C Cohere ASR v2 WAV-to-transcript trajectory."""

from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

import certify_parakeet_generated_frontend_v8 as provenance
from run_cohere_asr_v2_nano_e2e_v8 import decode_token_ids


U8P = ctypes.POINTER(ctypes.c_uint8)
F32P = ctypes.POINTER(ctypes.c_float)
I32P = ctypes.POINTER(ctypes.c_int32)


def _bind(library: ctypes.CDLL) -> None:
    library.ck_model_init_with_manifest.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    library.ck_model_init_with_manifest.restype = ctypes.c_int
    library.ck_model_free.argtypes = []
    library.ck_model_prepare_audio_wav_features.argtypes = [
        U8P, ctypes.c_size_t, F32P, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(provenance.CKAudioWavInfo),
    ]
    library.ck_model_prepare_audio_wav_features.restype = ctypes.c_int
    library.ck_model_audio_encoder_output_dim.restype = ctypes.c_int
    library.ck_model_audio_encoder_frame_capacity.restype = ctypes.c_int
    library.ck_model_audio_encoder_workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    library.ck_model_audio_encoder_workspace_bytes.restype = ctypes.c_size_t
    library.ck_model_run_audio_encoder.argtypes = [
        F32P, ctypes.c_int, ctypes.c_int, F32P, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_size_t,
    ]
    library.ck_model_run_audio_encoder.restype = ctypes.c_int
    library.ck_model_audio_decoder_token_capacity.restype = ctypes.c_int
    library.ck_model_audio_decoder_vocab_size.restype = ctypes.c_int
    library.ck_model_audio_decoder_workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    library.ck_model_audio_decoder_workspace_bytes.restype = ctypes.c_size_t
    library.ck_model_run_audio_decoder.argtypes = [
        I32P, ctypes.c_int, F32P, ctypes.c_int, F32P, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    library.ck_model_run_audio_decoder.restype = ctypes.c_int


def _load_fixture(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as fixture:
        required = {
            "input_features", "attention_mask", "encoder_bridge",
            "decoder_input_ids", "generated_sequences",
        }
        missing = sorted(required.difference(fixture.files))
        if missing:
            raise ValueError(f"fixture missing generated E2E tensors: {missing}")
        values = {name: np.ascontiguousarray(fixture[name][0]) for name in required}
    if values["input_features"].dtype != np.float32:
        raise ValueError("input_features must use FP32")
    if values["encoder_bridge"].dtype != np.float32:
        raise ValueError("encoder_bridge must use FP32")
    values["decoder_input_ids"] = values["decoder_input_ids"].astype(
        np.int32, copy=False
    )
    values["generated_sequences"] = values["generated_sequences"].astype(
        np.int32, copy=False
    )
    return values


def _comparison(actual: np.ndarray, expected: np.ndarray) -> dict[str, object]:
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "shape_exact": actual.shape == expected.shape,
        "finite": bool(np.isfinite(actual).all()),
        "bit_exact": bool(
            actual.shape == expected.shape
            and np.array_equal(actual.view(np.uint32), expected.view(np.uint32))
        ),
        "max_abs": float(np.max(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
    }


def run(
    runtime_dir: Path,
    weights: Path,
    manifest_map: Path,
    wav_path: Path,
    fixture_path: Path,
    frontend_fixture_path: Path,
    tokenizer_path: Path,
) -> dict[str, object]:
    runtime_dir = runtime_dir.resolve()
    fixture = _load_fixture(fixture_path)
    with np.load(frontend_fixture_path, allow_pickle=False) as frontend_fixture:
        if "input_features" not in frontend_fixture.files:
            raise ValueError("frontend fixture is missing input_features")
        frontend_expected = np.ascontiguousarray(
            frontend_fixture["input_features"][0]
        )
    if frontend_expected.shape != fixture["input_features"].shape:
        raise ValueError("frontend and complete fixtures disagree on feature geometry")
    library = ctypes.CDLL(str(runtime_dir / "libmodel.so"))
    loaded = provenance._verify_loaded_libraries(
        library,
        runtime_dir,
        {
            "model_library": "ck_model_run_audio_decoder",
            "engine_library":
                "audio_transformer_decoder_block_pytorch_bf16_storage_workspace",
            "tokenizer_library": "ck_tokenizer_create",
        },
    )
    _bind(library)
    init_status = int(library.ck_model_init_with_manifest(
        str(weights.resolve()).encode(), str(manifest_map.resolve()).encode()
    ))
    statuses = {"frontend": -999, "encoder": -999, "decoder": -999}
    timings = {"frontend_seconds": 0.0, "encoder_seconds": 0.0,
               "decoder_seconds": 0.0}
    features = np.empty_like(fixture["input_features"])
    encoder = np.empty_like(fixture["encoder_bridge"])
    produced_features = ctypes.c_int(-1)
    produced_encoder = ctypes.c_int(-1)
    info = provenance.CKAudioWavInfo()
    actual_tokens = fixture["decoder_input_ids"].tolist()
    try:
        if init_status == 0:
            wav = np.frombuffer(wav_path.read_bytes(), dtype=np.uint8)
            started = time.perf_counter()
            statuses["frontend"] = int(library.ck_model_prepare_audio_wav_features(
                wav.ctypes.data_as(U8P), wav.size,
                features.ctypes.data_as(F32P), features.shape[0],
                ctypes.byref(produced_features), ctypes.byref(info),
            ))
            timings["frontend_seconds"] = time.perf_counter() - started
            live_frames = int(np.count_nonzero(fixture["attention_mask"]))
            if statuses["frontend"] == 0:
                encoder_workspace_bytes = int(
                    library.ck_model_audio_encoder_workspace_bytes(
                        produced_features.value, encoder.shape[0]
                    )
                )
                encoder_workspace = np.empty(encoder_workspace_bytes, np.uint8)
                started = time.perf_counter()
                statuses["encoder"] = int(library.ck_model_run_audio_encoder(
                    features.ctypes.data_as(F32P), produced_features.value,
                    live_frames, encoder.ctypes.data_as(F32P), encoder.shape[0],
                    ctypes.byref(produced_encoder),
                    ctypes.c_void_p(encoder_workspace.ctypes.data),
                    encoder_workspace_bytes,
                ))
                timings["encoder_seconds"] = time.perf_counter() - started
            if statuses["encoder"] == 0:
                token_capacity = int(library.ck_model_audio_decoder_token_capacity())
                vocab_size = int(library.ck_model_audio_decoder_vocab_size())
                decoder_workspace_bytes = int(
                    library.ck_model_audio_decoder_workspace_bytes(
                        token_capacity, produced_encoder.value
                    )
                )
                decoder_workspace = np.empty(decoder_workspace_bytes, np.uint8)
                logits = np.empty((token_capacity, vocab_size), np.float32)
                started = time.perf_counter()
                for _ in range(token_capacity - len(actual_tokens)):
                    ids = np.ascontiguousarray(actual_tokens, dtype=np.int32)
                    statuses["decoder"] = int(library.ck_model_run_audio_decoder(
                        ids.ctypes.data_as(I32P), ids.size,
                        encoder.ctypes.data_as(F32P), produced_encoder.value,
                        logits.ctypes.data_as(F32P), logits.shape[0],
                        ctypes.c_void_p(decoder_workspace.ctypes.data),
                        decoder_workspace_bytes,
                    ))
                    if statuses["decoder"] != 0:
                        break
                    next_token = int(np.argmax(logits[ids.size - 1]))
                    actual_tokens.append(next_token)
                    if next_token == 3:
                        break
                timings["decoder_seconds"] = time.perf_counter() - started
    finally:
        library.ck_model_free()

    expected_tokens = fixture["generated_sequences"].tolist()
    common = min(len(actual_tokens), len(expected_tokens))
    first_divergence = next(
        (i for i in range(common) if actual_tokens[i] != expected_tokens[i]),
        common if len(actual_tokens) != len(expected_tokens) else None,
    )
    feature_numerical = _comparison(features, frontend_expected)
    encoder_numerical = _comparison(encoder, fixture["encoder_bridge"])
    transcript = decode_token_ids(
        tokenizer_path, actual_tokens[len(fixture["decoder_input_ids"]):]
    )
    checks = {
        "init_success": init_status == 0,
        "frontend_success": statuses["frontend"] == 0,
        "frontend_frames_exact": produced_features.value == features.shape[0],
        "frontend_within_contract": bool(
            feature_numerical["finite"]
            and feature_numerical["max_abs"] <= 5.0e-2
            and feature_numerical["rmse"] <= 5.0e-4
        ),
        "encoder_success": statuses["encoder"] == 0,
        "encoder_frames_exact": produced_encoder.value == encoder.shape[0],
        "decoder_success": statuses["decoder"] == 0,
        "greedy_trajectory_exact": first_divergence is None,
        "eos_reached": bool(actual_tokens and actual_tokens[-1] == 3),
        "transcript_nonempty": bool(transcript.strip()),
    }
    return {
        "schema": "cke.cohere_asr_v2.generated_waveform_e2e.v1",
        "status": "pass" if all(checks.values()) else "fail",
        "scope": "one_generated_library_wav_frontend_encoder_decoder_greedy",
        "checks": checks,
        "statuses": {"init": init_status, **statuses},
        "numerical": {
            "frontend": feature_numerical,
            "encoder_bridge": encoder_numerical,
            "contract": {
                "frontend_max_abs": 5.0e-2,
                "frontend_rmse": 5.0e-4,
                "full_pipeline_token_trajectory": "exact",
            },
        },
        "tokens": {
            "prompt": fixture["decoder_input_ids"].tolist(),
            "actual": actual_tokens,
            "expected": expected_tokens,
            "first_divergence": first_divergence,
        },
        "transcript": transcript,
        "timing": {
            **timings,
            "wall_seconds": sum(timings.values()),
            "audio_seconds": info.frames / info.sample_rate if info.sample_rate else None,
        },
        "audio": provenance._identity(wav_path),
        "runtime": {
            "weights": provenance._identity(weights),
            "manifest_map": provenance._identity(manifest_map),
            "generated_c": provenance._identity(runtime_dir / "model_v8.c"),
            "loaded_libraries": {
                name: provenance._identity(path) for name, path in loaded.items()
            },
        },
        "reference": {
            "complete": provenance._identity(fixture_path),
            "frontend": provenance._identity(frontend_fixture_path),
        },
        "harness_contract": {
            "transcript_field": "transcript",
            "audio_seconds_field": "timing.audio_seconds",
            "wall_seconds_field": "timing.wall_seconds",
            "quality_review": "external_audio_comparison_lane",
        },
        "limitations": [
            "The generated decoder recomputes full causal history per token",
            "Word alignment heads remain host-orchestrated and are not part of this generated library",
            "This report certifies one pinned short English fixture; quality is a separate lane",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--manifest-map", required=True, type=Path)
    parser.add_argument("--wav", required=True, type=Path)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--frontend-fixture", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = run(
            args.runtime_dir, args.weights, args.manifest_map, args.wav,
            args.fixture, args.frontend_fixture, args.tokenizer,
        )
    except Exception as error:
        report = {
            "schema": "cke.cohere_asr_v2.generated_waveform_e2e.v1",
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
