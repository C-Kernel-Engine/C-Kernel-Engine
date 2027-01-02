#!/usr/bin/env python3
"""Run Cohere ASR v2 Nano waveform-to-greedy-token native CKE E2E."""

from __future__ import annotations

import argparse
import ctypes
import json
import time
import wave
from pathlib import Path

import numpy as np

from cohere_asr_v2_alignment_v8 import AlignmentTokenizer, align_words
from xray_cohere_asr_v2_decoder_v8 import CachedDecoderSession
from xray_cohere_asr_v2_encoder_v8 import (
    BumpWeights,
    EncoderSession,
    F32P,
    Kernels,
    compare,
    f32p,
    identity,
)


def load_pcm16_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as stream:
        channels = stream.getnchannels()
        sample_width = stream.getsampwidth()
        sample_rate = stream.getframerate()
        frames = stream.getnframes()
        payload = stream.readframes(frames)
    if channels != 1 or sample_width != 2 or sample_rate != 16_000:
        raise ValueError(
            f"{path}: expected mono PCM16 at 16000 Hz, found channels={channels}, "
            f"sample_width={sample_width}, sample_rate={sample_rate}"
        )
    pcm = np.frombuffer(payload, dtype="<i2")
    if pcm.size < 16:
        raise ValueError(f"{path}: at least 16 samples are required")
    return np.ascontiguousarray(pcm.astype(np.float32) / np.float32(32768.0))


def bind_frontend(audio: ctypes.CDLL) -> None:
    audio.audio_mel_filters_slaney_round_triangle_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, F32P
    ]
    audio.audio_mel_filters_slaney_round_triangle_f32.restype = ctypes.c_int
    audio.audio_torch_cpu_randn_f32.argtypes = [F32P, ctypes.c_int, ctypes.c_uint64]
    audio.audio_torch_cpu_randn_f32.restype = ctypes.c_int
    audio.audio_dither_pytorch_f32.argtypes = [
        F32P, F32P, F32P, ctypes.c_int, ctypes.c_float
    ]
    audio.audio_dither_pytorch_f32.restype = ctypes.c_int
    audio.audio_preemphasis_pytorch_f32.argtypes = [
        F32P, F32P, ctypes.c_int, ctypes.c_float
    ]
    audio.audio_preemphasis_pytorch_f32.restype = ctypes.c_int
    audio.audio_hann_window_f32.argtypes = [F32P, ctypes.c_int, ctypes.c_int]
    audio.audio_hann_window_f32.restype = ctypes.c_int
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
        F32P, F32P, F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float,
    ]
    audio.audio_log_mel_time_major_f32.restype = ctypes.c_int
    audio.audio_feature_normalize_per_feature_f32.argtypes = [
        F32P, F32P, ctypes.c_int, ctypes.c_int, ctypes.c_float
    ]
    audio.audio_feature_normalize_per_feature_f32.restype = ctypes.c_int


def checked(status: int, stage: str) -> None:
    if status != 0:
        raise RuntimeError(f"native frontend stage {stage} failed with status {status}")


def decode_token_ids(tokenizer_path: Path, token_ids: list[int]) -> str:
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    model = tokenizer.get("model", {})
    vocab = model.get("vocab")
    if model.get("type") != "BPE" or not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"{tokenizer_path}: expected a nonempty BPE vocabulary")
    by_id = {int(token_id): token for token, token_id in vocab.items()}
    if len(by_id) != len(vocab):
        raise ValueError(f"{tokenizer_path}: duplicate vocabulary IDs")
    special = {
        int(item["id"])
        for item in tokenizer.get("added_tokens", [])
        if item.get("special") is True
    }
    output = bytearray()
    for token_id in token_ids:
        if token_id in special:
            continue
        if token_id not in by_id:
            raise ValueError(f"{tokenizer_path}: token ID {token_id} is absent")
        piece = by_id[token_id].replace("▁", " ")
        if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            try:
                output.append(int(piece[3:5], 16))
            except ValueError as error:
                raise ValueError(f"{tokenizer_path}: malformed byte token {piece!r}") from error
        else:
            output.extend(piece.encode("utf-8"))
    decoded = output.decode("utf-8", errors="replace")
    return decoded[1:] if decoded.startswith(" ") else decoded


def processor_mel_filters(audio: ctypes.CDLL, model_dir: Path) -> np.ndarray:
    """Recreate the processor-owned FP32 Slaney bank from bundled policy."""
    bind_frontend(audio)
    policy = json.loads(
        (model_dir / "processor_config.json").read_text(encoding="utf-8")
    )
    feature = policy.get("feature_extractor", policy)
    sample_rate = int(feature.get("sampling_rate", 0))
    n_fft = int(feature.get("n_fft", 0))
    channels = int(feature.get("feature_size", 0))
    if sample_rate <= 0 or n_fft <= 0 or n_fft % 2 or channels <= 0:
        raise ValueError("processor_config.json has invalid mel-filter dimensions")
    filters = np.empty((channels, n_fft // 2 + 1), dtype=np.float32)
    checked(
        audio.audio_mel_filters_slaney_round_triangle_f32(
            sample_rate, n_fft, channels, f32p(filters)
        ),
        "mel_filters",
    )
    if not np.isfinite(filters).all():
        raise ValueError("generated mel filter bank contains non-finite values")
    return filters


def build_prompt_ids(
    model_dir: Path, language: str | None, transcript_mode: str
) -> np.ndarray:
    processor = json.loads(
        (model_dir / "processor_config.json").read_text(encoding="utf-8")
    )
    tokenizer = json.loads(
        (model_dir / "tokenizer.json").read_text(encoding="utf-8")
    )
    slots = processor.get("prompt_slots", {})
    language_slot = slots.get("language", {})
    mode_slot = slots.get("transcript_mode", {})
    selected_language = language if language is not None else language_slot.get("auto")
    if language is not None and language not in language_slot.get("values", []):
        raise ValueError(f"unsupported Cohere ASR v2 language: {language}")
    if transcript_mode not in mode_slot.get("values", []):
        raise ValueError(f"unsupported Cohere ASR v2 transcript mode: {transcript_mode}")
    substitutions = {
        "language": selected_language,
        "transcript_mode": transcript_mode,
    }
    pieces = [str(piece).format(**substitutions) for piece in processor["prompt_template"]]
    vocab = dict(tokenizer.get("model", {}).get("vocab", {}))
    vocab.update({
        str(item["content"]): int(item["id"])
        for item in tokenizer.get("added_tokens", [])
    })
    missing = [piece for piece in pieces if piece not in vocab]
    if missing:
        raise ValueError(f"prompt tokens absent from tokenizer: {missing}")
    return np.asarray([int(vocab[piece]) for piece in pieces], dtype=np.int64)


def normalize_language_argument(value: str) -> str | None:
    """Map the public CLI spelling to the processor's auto-language slot."""
    return None if value == "auto" else value


def native_frontend(
    audio: ctypes.CDLL, waveform: np.ndarray, mel_filters: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    bind_frontend(audio)
    stage_seconds: dict[str, float] = {}

    def measured(name: str, call) -> None:
        started = time.perf_counter()
        checked(call(), name)
        stage_seconds[name] = time.perf_counter() - started

    samples = int(waveform.size)
    noise = np.empty_like(waveform)
    measured(
        "randn",
        lambda: audio.audio_torch_cpu_randn_f32(
            f32p(noise), samples, ctypes.c_uint64(samples)
        ),
    )
    dithered = np.empty_like(waveform)
    measured(
        "dither",
        lambda: audio.audio_dither_pytorch_f32(
            f32p(waveform), f32p(noise), f32p(dithered), samples,
            ctypes.c_float(1.0e-5),
        ),
    )
    preemphasized = np.empty_like(waveform)
    measured(
        "preemphasis",
        lambda: audio.audio_preemphasis_pytorch_f32(
            f32p(dithered), f32p(preemphasized), samples, ctypes.c_float(0.97)
        ),
    )

    n_fft, win_length, hop, bins, channels = 512, 400, 160, 257, 128
    window = np.empty(win_length, dtype=np.float32)
    measured("hann", lambda: audio.audio_hann_window_f32(f32p(window), win_length, 0))
    table_window = np.empty(n_fft, dtype=np.float32)
    cosine = np.empty((bins, n_fft), dtype=np.float32)
    sine = np.empty_like(cosine)
    measured(
        "stft_tables",
        lambda: audio.audio_stft_precompute_tables_fp64_phase_f32(
            n_fft, f32p(table_window), f32p(cosine), f32p(sine)
        ),
    )
    valid_frames = samples // hop
    frames = valid_frames + 1
    power = np.empty((frames, bins), dtype=np.float32)
    measured(
        "stft_power",
        lambda: audio.audio_stft_power_centered_window_f32(
            f32p(preemphasized), samples, f32p(window), win_length,
            f32p(cosine), f32p(sine), n_fft, hop, 0, f32p(power), frames,
        ),
    )
    filters = np.ascontiguousarray(mel_filters, dtype=np.float32)
    if filters.shape != (channels, bins):
        raise ValueError(f"expected mel filters {(channels, bins)}, found {filters.shape}")
    log_mel = np.empty((frames, channels), dtype=np.float32)
    measured(
        "log_mel",
        lambda: audio.audio_log_mel_time_major_f32(
            f32p(power), f32p(filters), f32p(log_mel), frames, bins, channels,
            ctypes.c_float(2.0**-24),
        ),
    )
    features = np.zeros((frames, channels), dtype=np.float32)
    measured(
        "normalize",
        lambda: audio.audio_feature_normalize_per_feature_f32(
            f32p(log_mel), f32p(features), channels, valid_frames,
            ctypes.c_float(1.0e-5),
        ),
    )
    mask = np.arange(frames, dtype=np.int64) < valid_frames
    return features, mask, stage_seconds


def word_boundary_logits(
    kernels: Kernels,
    weights: BumpWeights,
    encoder_hidden: np.ndarray,
    input_features: np.ndarray,
    attention_mask: np.ndarray,
) -> np.ndarray:
    prefix = "aux_ctc.boundary_head"
    projected_encoder = kernels.gemm_f32(
        encoder_hidden,
        weights.get(prefix + ".enc_proj.weight"),
        weights.get(prefix + ".enc_proj.bias"),
    )
    hidden = kernels.subframe_expand(
        projected_encoder,
        weights.get(prefix + ".sub"),
        input_features.shape[0],
    )
    projected_mel = kernels.conv1d_f32(
        np.ascontiguousarray(input_features.T),
        weights.get(prefix + ".mel_proj.weight"),
        weights.get(prefix + ".mel_proj.bias"),
        padding=2,
    )
    hidden = kernels.residual_f32(hidden, projected_mel)
    for block, dilation in enumerate((1, 2, 4, 8)):
        block_prefix = f"{prefix}.blocks.{block}"
        residual = hidden
        hidden = kernels.masked_group_norm(
            hidden,
            attention_mask,
            weights.get(block_prefix + ".norm.weight"),
            weights.get(block_prefix + ".norm.bias"),
            1.0e-5,
        )
        hidden = kernels.conv1d_f32(
            hidden,
            weights.get(block_prefix + ".conv.weight"),
            weights.get(block_prefix + ".conv.bias"),
            padding=dilation * 2,
            dilation=dilation,
        )
        hidden = kernels.gelu_f32(hidden)
        hidden = kernels.conv1d_f32(
            hidden,
            weights.get(block_prefix + ".pw.weight"),
            weights.get(block_prefix + ".pw.bias"),
            padding=0,
        )
        hidden = kernels.residual_f32(residual, hidden)
    logits = kernels.conv1d_f32(
        hidden,
        weights.get(prefix + ".out.weight"),
        weights.get(prefix + ".out.bias"),
        padding=0,
    )
    return np.ascontiguousarray(
        kernels.apply_frame_mask(logits, attention_mask).T
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--audio-lib", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--frontend-reference", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--language", default="en")
    parser.add_argument("--transcript-mode", default="verbatim")
    args = parser.parse_args()
    language = normalize_language_argument(args.language)

    started = time.perf_counter()
    fixture = np.load(args.reference)
    frontend_fixture = np.load(args.frontend_reference)
    weights = BumpWeights(args.model)
    kernels = Kernels(args.engine, args.audio_lib)
    variant = "2b" if int(weights.config.get("num_layers", 24)) > 24 else "nano"

    frontend_started = time.perf_counter()
    waveform = load_pcm16_mono(args.audio)
    mel_filters = processor_mel_filters(kernels.audio, args.model)
    input_features, attention_mask, frontend_stages = native_frontend(
        kernels.audio, waveform, mel_filters
    )
    frontend_seconds = time.perf_counter() - frontend_started
    feature_comparison = compare(
        input_features, frontend_fixture["input_features"][0]
    )
    mask_exact = bool(
        np.array_equal(attention_mask, frontend_fixture["attention_mask"][0])
    )
    mel_filter_comparison = compare(
        mel_filters, frontend_fixture["mel_filters"]
    )

    encoder_started = time.perf_counter()
    encoder_session = EncoderSession(weights, kernels)
    value = encoder_session.subsampler(
        input_features, attention_mask
    )
    timestamp_hidden = None
    boundary_hidden = None
    timestamp_layer = int(weights.config.get("audio_word_timestamp_layer", 8))
    boundary_layer = int(weights.config.get("audio_word_boundary_layer", 18))
    for layer in range(encoder_session.num_layers):
        value = encoder_session.block(value, layer)
        # Transformers indexes encoder blocks from zero, while hidden_states[0]
        # is the subsampler output. word_timestamp_layer=8 therefore reads
        # hidden_states[9], after encoder block index 8.
        if layer == timestamp_layer:
            timestamp_hidden = value.copy()
        if layer == boundary_layer:
            boundary_hidden = value.copy()
    if timestamp_hidden is None or boundary_hidden is None:
        raise RuntimeError("encoder did not publish both alignment taps")
    value = kernels.rmsnorm(
        value, weights.get("encoder.final_norm.weight"), encoder_session.eps
    )
    bridge = kernels.gemm(
        value, weights.raw_bf16("transf_decoder._decoder.encoder_bridge.weight")
    )
    encoder_seconds = time.perf_counter() - encoder_started

    expected_bridge = fixture["encoder_bridge"][0]
    bridge_comparison = compare(bridge, expected_bridge)
    timestamp_hidden_comparison = compare(
        timestamp_hidden, fixture[f"encoder_hidden_{timestamp_layer + 1:02d}"][0]
    )
    timestamp_weight = weights.get(
        f"aux_ctc.heads.{timestamp_layer}.net.1.weight"
    )
    timestamp_weight = timestamp_weight.reshape(timestamp_weight.shape[0], -1)
    timestamp_logits = kernels.gemm_f32(
        timestamp_hidden,
        timestamp_weight,
        weights.get(f"aux_ctc.heads.{timestamp_layer}.net.1.bias"),
    )
    timestamp_logits_comparison = compare(
        timestamp_logits, fixture["word_timestamp_logits"][0]
    )
    timestamp_logits_isolated = kernels.gemm_f32(
        fixture[f"encoder_hidden_{timestamp_layer + 1:02d}"][0],
        timestamp_weight,
        weights.get(f"aux_ctc.heads.{timestamp_layer}.net.1.bias"),
    )
    timestamp_logits_isolated_comparison = compare(
        timestamp_logits_isolated, fixture["word_timestamp_logits"][0]
    )
    timestamp_top1 = np.argmax(timestamp_logits, axis=-1)
    timestamp_reference_top1 = np.argmax(
        fixture["word_timestamp_logits"][0], axis=-1
    )
    timestamp_top1_matches = timestamp_top1 == timestamp_reference_top1
    boundary_hidden_comparison = compare(
        boundary_hidden, fixture[f"encoder_hidden_{boundary_layer + 1:02d}"][0]
    )
    boundary_logits = word_boundary_logits(
        kernels, weights, boundary_hidden, input_features, attention_mask
    )
    boundary_logits_comparison = compare(
        boundary_logits, fixture["word_boundary_logits"][0]
    )
    boundary_logits_isolated = word_boundary_logits(
        kernels,
        weights,
        fixture[f"encoder_hidden_{boundary_layer + 1:02d}"][0],
        frontend_fixture["input_features"][0],
        frontend_fixture["attention_mask"][0],
    )
    boundary_logits_isolated_comparison = compare(
        boundary_logits_isolated, fixture["word_boundary_logits"][0]
    )
    prompt = build_prompt_ids(args.model, language, args.transcript_mode)
    reference_prompt = np.asarray(fixture["decoder_input_ids"][0], dtype=np.int64)
    if not np.array_equal(prompt, reference_prompt):
        raise ValueError(
            "declarative prompt does not match the pinned reference fixture"
        )
    expected = np.asarray(fixture["generated_sequences"][0], dtype=np.int64)
    tokens = prompt.tolist()
    decoder_session = CachedDecoderSession(weights, kernels, fixture)
    decode_started = time.perf_counter()
    step_seconds = []
    prefill_started = time.perf_counter()
    logits = decoder_session.prefill(prompt, bridge)
    prefill_seconds = time.perf_counter() - prefill_started
    while len(tokens) - len(prompt) < args.max_new_tokens:
        step_started = time.perf_counter()
        next_token = int(np.argmax(logits[-1]))
        step_seconds.append(time.perf_counter() - step_started)
        tokens.append(next_token)
        if next_token == 3:
            break
        step_started = time.perf_counter()
        logits = decoder_session.decode(next_token)[None, :]
        step_seconds[-1] += time.perf_counter() - step_started
    decode_seconds = time.perf_counter() - decode_started
    actual = np.asarray(tokens, dtype=np.int64)
    common = min(actual.size, expected.size)
    divergence = next(
        (index for index in range(common) if actual[index] != expected[index]),
        common if actual.size != expected.size else None,
    )
    reference_report = json.loads(args.reference_report.read_text(encoding="utf-8"))
    exact_tokens = divergence is None
    tokenizer_path = args.model / "tokenizer.json"
    actual_transcript = decode_token_ids(tokenizer_path, tokens[len(prompt) :])
    reference_transcripts = reference_report.get("transcript")
    reference_transcript = (
        reference_transcripts[0]
        if isinstance(reference_transcripts, list) and len(reference_transcripts) == 1
        else reference_transcripts
    )
    transcript_exact = actual_transcript == reference_transcript
    aligned = align_words(
        actual_transcript,
        timestamp_logits,
        boundary_logits,
        int(attention_mask.sum()),
        AlignmentTokenizer(args.model),
        language=language,
    )
    reference_alignment = reference_report.get("word_timestamps")
    if isinstance(reference_alignment, list) and len(reference_alignment) == 1:
        reference_alignment = reference_alignment[0]
    reference_chunks = (
        reference_alignment.get("chunks", [])
        if isinstance(reference_alignment, dict)
        else []
    )
    actual_chunks = aligned["chunks"]
    words_exact = [chunk["text"] for chunk in actual_chunks] == [
        chunk["text"] for chunk in reference_chunks
    ]
    timestamp_errors = [
        abs(float(actual_time) - float(reference_time))
        for actual_chunk, reference_chunk in zip(
            actual_chunks, reference_chunks, strict=False
        )
        for actual_time, reference_time in zip(
            actual_chunk["timestamp"], reference_chunk["timestamp"], strict=True
        )
    ]
    timestamps_exact = bool(
        isinstance(reference_alignment, dict)
        and words_exact
        and len(actual_chunks) == len(reference_chunks)
        and timestamp_errors
        and max(timestamp_errors) == 0.0
        and aligned["alignment_error"] == reference_alignment.get("alignment_error")
    )
    alignment_accepted = bool(
        timestamps_exact
        if isinstance(reference_alignment, dict)
        else aligned["alignment_error"] is None and bool(actual_chunks)
    )
    frontend_within_contract = bool(
        feature_comparison["finite"]
        and feature_comparison["max_abs"] <= 2.0e-4
        and feature_comparison["rmse"] <= 3.0e-6
    )
    report = {
        "schema": "cke.cohere_asr_v2.e2e.v1",
        "status": "pass" if (
            frontend_within_contract and mask_exact and exact_tokens
            and transcript_exact and alignment_accepted
        ) else "fail",
        "scope": f"CKE {variant} native kernels from PCM16 waveform through timestamps and greedy transcript",
        "variant": variant,
        "limitations": [
            "Mel filter coefficients are retained preprocessing assets from the pinned processor",
            "Decoder uses session-owned BF16 self-attention KV caches; cross-attention K/V are prepared once per segment",
        ],
        "audio": identity(args.audio),
        "frontend": {
            "features": feature_comparison,
            "within_declared_tolerance": frontend_within_contract,
            "tolerance": {"max_abs": 2.0e-4, "rmse": 3.0e-6},
            "attention_mask_exact": mask_exact,
            "stage_seconds": frontend_stages,
        },
        "bridge": bridge_comparison,
        "alignment": {
            "word_timestamp_resolution_seconds": 0.08,
            f"encoder_layer_{timestamp_layer}_tap": timestamp_hidden_comparison,
            "word_timestamp_logits": timestamp_logits_comparison,
            "word_timestamp_projection_isolated": (
                timestamp_logits_isolated_comparison
            ),
            "word_timestamp_top1": {
                "exact": bool(timestamp_top1_matches.all()),
                "matching_frames": int(timestamp_top1_matches.sum()),
                "frames": int(timestamp_top1_matches.size),
                "first_divergence": (
                    int(np.flatnonzero(~timestamp_top1_matches)[0])
                    if not timestamp_top1_matches.all()
                    else None
                ),
            },
            "word_boundary_10ms": {
                f"encoder_layer_{boundary_layer}_tap": boundary_hidden_comparison,
                "logits": boundary_logits_comparison,
                "isolated": boundary_logits_isolated_comparison,
            },
            "word_alignment": {
                "status": (
                    "pass" if timestamps_exact else
                    "pass_no_external_timestamp_reference"
                    if alignment_accepted else "fail"
                ),
                "actual": aligned,
                "reference": reference_alignment,
                "words_exact": words_exact,
                "timestamps_exact": timestamps_exact,
                "external_reference_available": isinstance(reference_alignment, dict),
                "max_timestamp_abs_seconds": (
                    max(timestamp_errors) if timestamp_errors else None
                ),
            },
        },
        "tokens": {
            "prompt": prompt.tolist(),
            "actual": actual.tolist(),
            "expected": expected.tolist(),
            "exact": exact_tokens,
            "first_divergence": divergence,
            "eos_reached": bool(actual.size and actual[-1] == 3),
        },
        "transcript": {
            "actual": actual_transcript,
            "reference": reference_transcript,
            "exact": transcript_exact,
            "tokenizer": identity(tokenizer_path),
        },
        "timing": {
            "frontend_seconds": frontend_seconds,
            "encoder_seconds": encoder_seconds,
            "decode_seconds": decode_seconds,
            "decoder_prefill_seconds": prefill_seconds,
            "decode_steps": len(step_seconds),
            "mean_step_seconds": (
                sum(step_seconds) / len(step_seconds) if step_seconds else None
            ),
            "wall_seconds": time.perf_counter() - started,
        },
        "model": {
            "weights": identity(weights.path),
            "manifest": identity(weights.manifest_path),
            "mel_filter_source": "processor_config.json:fp32_slaney",
            "mel_filter_reference_comparison": mel_filter_comparison,
        },
        "runtime": kernels.provenance(),
        "reference": {
            "tensors": identity(args.reference),
            "frontend_tensors": identity(args.frontend_reference),
            "report": identity(args.reference_report),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
