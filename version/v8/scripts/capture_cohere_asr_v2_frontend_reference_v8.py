#!/usr/bin/env python3
"""Capture every arithmetic boundary in the pinned Cohere ASR v2 frontend."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
import wave
from pathlib import Path

import numpy as np


TRANSFORMERS_REVISION = "77033c98d2634dbf7dc48e982c780e12e42f8fd7"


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


def load_pcm16_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("fixture must be mono PCM16 WAV")
        if source.getframerate() != 16000:
            raise ValueError("fixture must be 16 kHz; resampling is a separate contract")
        payload = source.readframes(source.getnframes())
    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / np.float32(32768.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--tensors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoProcessor

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    feature_extractor = processor.feature_extractor
    waveform_np = load_pcm16_mono(args.audio)
    waveform = torch.from_numpy(waveform_np.copy()).unsqueeze(0)
    valid_samples = waveform.shape[1]

    generator = torch.Generator(device="cpu")
    generator.manual_seed(valid_samples)
    dither_noise = torch.randn(
        valid_samples, dtype=waveform.dtype, device=waveform.device, generator=generator
    ).unsqueeze(0)
    dithered = waveform + float(feature_extractor.dither) * dither_noise
    preemphasized = torch.cat(
        [
            dithered[:, :1],
            dithered[:, 1:] - float(feature_extractor.preemphasis) * dithered[:, :-1],
        ],
        dim=1,
    )
    window = torch.hann_window(feature_extractor.win_length, periodic=False)
    stft = torch.stft(
        preemphasized,
        feature_extractor.n_fft,
        hop_length=feature_extractor.hop_length,
        win_length=feature_extractor.win_length,
        window=window,
        return_complex=True,
        pad_mode="constant",
    )
    stft_parts = torch.view_as_real(stft)
    magnitude = torch.sqrt(stft_parts.pow(2).sum(-1))
    power = magnitude.pow(2)
    mel_filters = feature_extractor.mel_filters.to(dtype=torch.float32)
    mel = mel_filters @ power
    log_mel_channel_major = torch.log(mel + 2**-24)
    log_mel = log_mel_channel_major.permute(0, 2, 1)

    feature_lengths = torch.floor_divide(
        torch.tensor([valid_samples])
        + feature_extractor.n_fft // 2 * 2
        - feature_extractor.n_fft,
        feature_extractor.hop_length,
    )
    attention_mask = (
        torch.arange(log_mel.shape[1])[None, :] < feature_lengths[:, None]
    )
    mask = attention_mask.unsqueeze(-1)
    masked = log_mel * mask
    mean = masked.sum(dim=1) / feature_lengths.unsqueeze(-1)
    variance = (
        ((masked - mean.unsqueeze(1)) ** 2 * mask).sum(dim=1)
        / (feature_lengths - 1).unsqueeze(-1)
    )
    std = torch.sqrt(variance)
    normalized = (log_mel - mean.unsqueeze(1)) / (std.unsqueeze(1) + 1.0e-5)
    normalized *= mask

    official = feature_extractor(
        waveform_np,
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True,
    )
    official_features = official["input_features"]
    official_mask = official["attention_mask"]
    exact_reconstruction = bool(
        torch.equal(normalized, official_features)
        and torch.equal(attention_mask, official_mask)
    )
    if not exact_reconstruction:
        raise RuntimeError("manual pinned frontend reconstruction differs from processor output")

    def array(value: torch.Tensor) -> np.ndarray:
        return value.detach().cpu().contiguous().numpy()

    tensors = {
        "waveform": array(waveform),
        "dither_noise": array(dither_noise),
        "dithered": array(dithered),
        "preemphasized": array(preemphasized),
        "window": array(window),
        "stft_real": array(stft_parts[..., 0]),
        "stft_imag": array(stft_parts[..., 1]),
        "magnitude": array(magnitude),
        "power": array(power),
        "mel_filters": array(mel_filters),
        "mel": array(mel),
        "log_mel": array(log_mel),
        "feature_mean": array(mean),
        "feature_variance": array(variance),
        "feature_std": array(std),
        "attention_mask": array(attention_mask),
        "input_features": array(normalized),
    }
    args.tensors.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=args.tensors.parent, suffix=".npz", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez(temporary_path, **tensors)
        temporary_path.replace(args.tensors)
    finally:
        temporary_path.unlink(missing_ok=True)

    report = {
        "schema": "cke.cohere_asr_v2.frontend_reference.v1",
        "status": "pass",
        "scope": "Pinned Transformers/PyTorch CPU frontend arithmetic boundaries.",
        "reference": {
            "transformers_revision": TRANSFORMERS_REVISION,
            "transformers_version": transformers.__version__,
            "transformers_source": str(Path(transformers.__file__).resolve()),
            "torch_version": torch.__version__,
            "threads": args.threads,
        },
        "model_processor": identity(args.model / "processor_config.json"),
        "audio": identity(args.audio),
        "contract": {
            "sampling_rate": feature_extractor.sampling_rate,
            "feature_size": feature_extractor.feature_size,
            "n_fft": feature_extractor.n_fft,
            "win_length": feature_extractor.win_length,
            "hop_length": feature_extractor.hop_length,
            "preemphasis": feature_extractor.preemphasis,
            "dither": feature_extractor.dither,
            "dither_seed": valid_samples,
            "dither_generator": "torch_cpu_default_generator_manual_seed_then_randn_f32",
            "center_padding": "constant_zero",
            "window": "hann_periodic_false_f32",
            "mel": "slaney_scale_slaney_norm_f32",
            "log_guard": 2**-24,
            "variance_correction": 1,
            "normalization_epsilon": 1.0e-5,
        },
        "checks": {
            "manual_reconstruction_bit_exact": exact_reconstruction,
            "all_finite": all(
                bool(np.isfinite(value).all())
                for value in tensors.values()
                if value.dtype.kind == "f"
            ),
            "valid_feature_frames": int(feature_lengths.item()),
            "total_feature_frames": int(log_mel.shape[1]),
        },
        "shapes": {name: list(value.shape) for name, value in tensors.items()},
        "tensor_artifact": identity(args.tensors),
        "wall_seconds": time.perf_counter() - started,
    }
    if not report["checks"]["all_finite"]:
        report["status"] = "fail"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    temporary_report = args.output.with_name(args.output.name + ".tmp")
    temporary_report.write_text(encoded, encoding="utf-8")
    temporary_report.replace(args.output)
    print(encoded, end="")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
