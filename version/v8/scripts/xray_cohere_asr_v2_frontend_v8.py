#!/usr/bin/env python3
"""Compare CKE Cohere ASR v2 frontend stages with a pinned PyTorch fixture."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np


F32P = ctypes.POINTER(ctypes.c_float)


def ptr(value: np.ndarray) -> F32P:
    return value.ctypes.data_as(F32P)


def f32(value: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(value, dtype=np.float32)


def identity(path: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def loaded_library_path(symbol) -> Path:
    class DlInfo(ctypes.Structure):
        _fields_ = [
            ("dli_fname", ctypes.c_char_p),
            ("dli_fbase", ctypes.c_void_p),
            ("dli_sname", ctypes.c_char_p),
            ("dli_saddr", ctypes.c_void_p),
        ]

    libdl = ctypes.CDLL(None)
    libdl.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    libdl.dladdr.restype = ctypes.c_int
    info = DlInfo()
    address = ctypes.cast(symbol, ctypes.c_void_p)
    if libdl.dladdr(address, ctypes.byref(info)) == 0 or not info.dli_fname:
        raise RuntimeError("dladdr could not resolve the loaded audio runtime")
    return Path(info.dli_fname.decode()).resolve()


def comparison(actual: np.ndarray, reference: np.ndarray) -> dict[str, object]:
    actual = f32(actual)
    reference = f32(reference)
    if actual.shape != reference.shape:
        return {
            "shape_match": False,
            "actual_shape": list(actual.shape),
            "reference_shape": list(reference.shape),
        }
    actual_bits = actual.view(np.uint32)
    reference_bits = reference.view(np.uint32)
    mismatch = actual_bits != reference_bits
    difference = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    row: dict[str, object] = {
        "shape_match": True,
        "finite": bool(np.isfinite(actual).all()),
        "bit_exact": bool(not mismatch.any()),
        "mismatch_elements": int(mismatch.sum()),
        "elements": int(actual.size),
        "max_abs": float(difference.max(initial=0.0)),
        "mean_abs": float(difference.mean()) if difference.size else 0.0,
    }
    if mismatch.any():
        index = tuple(int(value) for value in np.argwhere(mismatch)[0])
        row["first_mismatch"] = {
            "index": list(index),
            "cke_value": float(actual[index]),
            "reference_value": float(reference[index]),
            "cke_bits": int(actual_bits[index]),
            "reference_bits": int(reference_bits[index]),
        }
    return row


def bind(audio: ctypes.CDLL) -> None:
    audio.audio_torch_cpu_randn_f32.argtypes = [F32P, ctypes.c_int, ctypes.c_uint64]
    audio.audio_torch_cpu_randn_f32.restype = ctypes.c_int
    audio.audio_dither_pytorch_f32.argtypes = [
        F32P, F32P, F32P, ctypes.c_int, ctypes.c_float
    ]
    audio.audio_dither_pytorch_f32.restype = ctypes.c_int
    audio.audio_hann_window_f32.argtypes = [F32P, ctypes.c_int, ctypes.c_int]
    audio.audio_hann_window_f32.restype = ctypes.c_int
    audio.audio_preemphasis_f32.argtypes = [F32P, F32P, ctypes.c_int, ctypes.c_float]
    audio.audio_preemphasis_f32.restype = ctypes.c_int
    if hasattr(audio, "audio_preemphasis_pytorch_f32"):
        audio.audio_preemphasis_pytorch_f32.argtypes = [
            F32P, F32P, ctypes.c_int, ctypes.c_float
        ]
        audio.audio_preemphasis_pytorch_f32.restype = ctypes.c_int
    audio.audio_stft_precompute_tables_fp64_phase_f32.argtypes = [
        ctypes.c_int, F32P, F32P, F32P
    ]
    audio.audio_stft_precompute_tables_fp64_phase_f32.restype = ctypes.c_int
    audio.audio_stft_power_centered_window_f32.argtypes = [
        F32P, ctypes.c_int, F32P, ctypes.c_int, F32P, F32P,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, F32P, ctypes.c_int,
    ]
    audio.audio_stft_power_centered_window_f32.restype = ctypes.c_int
    audio.audio_log_mel_time_major_f32.argtypes = [
        F32P, F32P, F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float
    ]
    audio.audio_log_mel_time_major_f32.restype = ctypes.c_int
    audio.audio_feature_normalize_per_feature_f32.argtypes = [
        F32P, F32P, ctypes.c_int, ctypes.c_int, ctypes.c_float
    ]
    audio.audio_feature_normalize_per_feature_f32.restype = ctypes.c_int


def checked(status: int, stage: str) -> None:
    if status != 0:
        raise RuntimeError(f"{stage} rejected the reference geometry with status {status}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--audio-lib", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    audio = ctypes.CDLL(str(args.audio_lib.resolve()))
    bind(audio)
    loaded = loaded_library_path(audio.audio_torch_cpu_randn_f32)
    if loaded != args.audio_lib.resolve():
        raise RuntimeError(f"requested {args.audio_lib.resolve()} but loaded {loaded}")
    reference_report = json.loads(args.reference_report.read_text(encoding="utf-8"))
    if reference_report.get("status") != "pass":
        raise ValueError("reference report is not passing")
    if identity(args.reference)["sha256"] != reference_report["tensor_artifact"]["sha256"]:
        raise ValueError("reference tensor hash differs from its report")

    with np.load(args.reference, allow_pickle=False) as source:
        tensors = {name: source[name] for name in source.files}
    waveform = f32(tensors["waveform"].reshape(-1))
    dithered = f32(tensors["dithered"].reshape(-1))
    preemphasized_reference = f32(tensors["preemphasized"].reshape(-1))
    window_reference = f32(tensors["window"].reshape(-1))
    frames = int(tensors["log_mel"].shape[1])
    valid_frames = int(np.asarray(tensors["attention_mask"]).sum())
    n_fft, hop, bins, channels = 512, 160, 257, 128

    stages: dict[str, dict[str, object]] = {}
    dither_noise = np.empty_like(waveform)
    checked(
        audio.audio_torch_cpu_randn_f32(
            ptr(dither_noise), dither_noise.size, ctypes.c_uint64(waveform.size)
        ),
        "dither_noise",
    )
    stages["dither_noise"] = comparison(
        dither_noise, f32(tensors["dither_noise"].reshape(-1))
    )

    native_dithered = np.empty_like(waveform)
    checked(
        audio.audio_dither_pytorch_f32(
            ptr(waveform), ptr(dither_noise), ptr(native_dithered), waveform.size,
            ctypes.c_float(1.0e-5),
        ),
        "dither",
    )
    stages["dither"] = comparison(native_dithered, dithered)

    window = np.empty(400, dtype=np.float32)
    checked(audio.audio_hann_window_f32(ptr(window), 400, 0), "hann")
    stages["hann_window"] = comparison(window, window_reference)

    preemphasized = np.empty_like(native_dithered)
    preemphasis = getattr(
        audio, "audio_preemphasis_pytorch_f32", audio.audio_preemphasis_f32
    )
    checked(
        preemphasis(
            ptr(native_dithered), ptr(preemphasized), native_dithered.size,
            ctypes.c_float(0.97)
        ),
        "preemphasis",
    )
    stages["preemphasis_isolated"] = comparison(
        preemphasized, preemphasized_reference
    )

    table_window = np.empty(n_fft, dtype=np.float32)
    cosine = np.empty((bins, n_fft), dtype=np.float32)
    sine = np.empty_like(cosine)
    checked(
        audio.audio_stft_precompute_tables_fp64_phase_f32(
            n_fft, ptr(table_window), ptr(cosine), ptr(sine)
        ),
        "stft_tables",
    )
    power_time_major = np.empty((frames, bins), dtype=np.float32)
    checked(
        audio.audio_stft_power_centered_window_f32(
            ptr(preemphasized_reference),
            preemphasized_reference.size,
            ptr(window_reference),
            window_reference.size,
            ptr(cosine),
            ptr(sine),
            n_fft,
            hop,
            0,
            ptr(power_time_major),
            frames,
        ),
        "stft_power",
    )
    power_reference = f32(tensors["power"][0].T)
    stages["stft_power_isolated"] = comparison(power_time_major, power_reference)

    mel_filters = f32(tensors["mel_filters"])
    log_mel = np.empty((frames, channels), dtype=np.float32)
    checked(
        audio.audio_log_mel_time_major_f32(
            ptr(power_reference), ptr(mel_filters), ptr(log_mel),
            frames, bins, channels, ctypes.c_float(2.0**-24),
        ),
        "log_mel",
    )
    log_mel_reference = f32(tensors["log_mel"][0])
    stages["log_mel_isolated"] = comparison(log_mel, log_mel_reference)

    normalized = np.zeros((frames, channels), dtype=np.float32)
    checked(
        audio.audio_feature_normalize_per_feature_f32(
            ptr(log_mel_reference), ptr(normalized), channels, valid_frames,
            ctypes.c_float(1.0e-5),
        ),
        "feature_normalize",
    )
    normalized_reference = f32(tensors["input_features"][0])
    stages["feature_normalize_isolated"] = comparison(
        normalized, normalized_reference
    )

    compared = [row for row in stages.values() if "bit_exact" in row]
    all_finite = all(bool(row.get("finite")) for row in compared)
    bit_exact_stages = [name for name, row in stages.items() if row.get("bit_exact")]
    mismatched_stages = [
        name for name, row in stages.items()
        if "bit_exact" in row and not row.get("bit_exact")
    ]
    report = {
        "schema": "cke.cohere_asr_v2.frontend_xray.v1",
        "status": "pass" if all_finite and not mismatched_stages and not any(
            row.get("status") == "unsupported" for row in stages.values()
        ) else "numerical_mismatch",
        "scope": "Stage-isolated CKE frontend providers against pinned PyTorch CPU tensors.",
        "runtime": identity(loaded),
        "reference_report": identity(args.reference_report),
        "reference_tensors": identity(args.reference),
        "geometry": {
            "samples": int(waveform.size),
            "frames": frames,
            "valid_frames": valid_frames,
            "bins": bins,
            "channels": channels,
        },
        "stages": stages,
        "summary": {
            "all_compared_outputs_finite": all_finite,
            "bit_exact_stages": bit_exact_stages,
            "mismatched_stages": mismatched_stages,
            "unsupported_stages": [
                name for name, row in stages.items()
                if row.get("status") == "unsupported"
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.output.parent,
        prefix=args.output.name + ".", suffix=".tmp", delete=False,
    ) as temporary:
        temporary.write(encoded)
        temporary_path = Path(temporary.name)
    temporary_path.replace(args.output)
    print(encoded, end="")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
