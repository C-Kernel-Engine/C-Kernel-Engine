#!/usr/bin/env python3
"""Run bounded-memory native Cohere ASR v2 Nano transcription over long WAV audio."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np

from cohere_asr_v2_alignment_v8 import AlignmentTokenizer, align_words
from run_cohere_asr_v2_nano_e2e_v8 import (
    decode_token_ids,
    build_prompt_ids,
    identity,
    load_pcm16_mono,
    normalize_language_argument,
    processor_mel_filters,
    native_frontend,
    word_boundary_logits,
)
from xray_cohere_asr_v2_decoder_v8 import CachedDecoderSession
from xray_cohere_asr_v2_encoder_v8 import BumpWeights, EncoderSession, Kernels


def split_audio_energy(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16_000,
    max_seconds: float = 35.0,
    boundary_context_seconds: float = 5.0,
    energy_window_samples: int = 1_600,
) -> list[tuple[int, int]]:
    """Match Cohere's contiguous quiet-boundary chunk policy."""
    chunk_size = max(1, int(round(max_seconds * sample_rate)))
    context = max(1, int(round(boundary_context_seconds * sample_rate)))
    if waveform.size <= chunk_size:
        return [(0, int(waveform.size))]
    chunks: list[tuple[int, int]] = []
    start = 0
    while start < waveform.size:
        if start + chunk_size >= waveform.size:
            chunks.append((start, int(waveform.size)))
            break
        search_start = max(start, start + chunk_size - context)
        search_end = min(start + chunk_size, int(waveform.size))
        segment = waveform[search_start:search_end]
        if segment.size <= energy_window_samples:
            split = (search_start + search_end) // 2
        else:
            best_energy = float("inf")
            split = search_start
            upper = segment.size - energy_window_samples
            for offset in range(0, upper, energy_window_samples):
                window = segment[offset : offset + energy_window_samples]
                # Torch mean/sqrt are only used to rank windows; retain FP32
                # operands and deterministic first-minimum tie handling.
                energy = float(np.sqrt(np.mean(window * window, dtype=np.float32)))
                if energy < best_energy:
                    best_energy = energy
                    split = search_start + offset
        split = max(start + 1, min(split, int(waveform.size)))
        chunks.append((start, split))
        start = split
    return chunks


def transcribe_chunk(
    waveform: np.ndarray,
    weights: BumpWeights,
    kernels: Kernels,
    mel_filters: np.ndarray,
    prompt: np.ndarray,
    tokenizer: AlignmentTokenizer,
    tokenizer_path: Path,
    max_new_tokens: int,
    language: str | None = "en",
    reference_tokens: list[int] | None = None,
    reference_scores: list[dict] | None = None,
) -> dict:
    started = time.perf_counter()
    features, mask, frontend_stages = native_frontend(
        kernels.audio, waveform, mel_filters
    )
    encoder_started = time.perf_counter()
    encoder = EncoderSession(weights, kernels)
    value = encoder.subsampler(features, mask)
    timestamp_hidden = boundary_hidden = None
    timestamp_layer = int(weights.config.get("audio_word_timestamp_layer", 8))
    boundary_layer = int(weights.config.get("audio_word_boundary_layer", 18))
    for layer in range(encoder.num_layers):
        value = encoder.block(value, layer)
        if layer == timestamp_layer:
            timestamp_hidden = value.copy()
        if layer == boundary_layer:
            boundary_hidden = value.copy()
    if timestamp_hidden is None or boundary_hidden is None:
        raise RuntimeError("encoder alignment taps were not produced")
    value = kernels.rmsnorm(
        value, weights.get("encoder.final_norm.weight"), encoder.eps
    )
    bridge = kernels.gemm(
        value,
        weights.raw_bf16("transf_decoder._decoder.encoder_bridge.weight"),
    )
    encoder_seconds = time.perf_counter() - encoder_started

    timestamp_logits = kernels.gemm_f32(
        timestamp_hidden,
        weights.get(f"aux_ctc.heads.{timestamp_layer}.net.1.weight").reshape(
            weights.get(f"aux_ctc.heads.{timestamp_layer}.net.1.weight").shape[0], -1
        ),
        weights.get(f"aux_ctc.heads.{timestamp_layer}.net.1.bias"),
    )
    boundary_logits = word_boundary_logits(
        kernels, weights, boundary_hidden, features, mask
    )

    decoder_started = time.perf_counter()
    decoder = CachedDecoderSession(weights, kernels, fixture={})
    logits = decoder.prefill(prompt, bridge)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        token = int(np.argmax(logits[-1]))
        generated.append(token)
        if token == 3:
            break
        logits = decoder.decode(token)[None, :]
    decoder_seconds = time.perf_counter() - decoder_started
    text = decode_token_ids(tokenizer_path, generated)
    aligned = align_words(
        text, timestamp_logits, boundary_logits, int(mask.sum()), tokenizer,
        language=language,
    )
    forced_reference = None
    if reference_tokens is not None:
        forced = CachedDecoderSession(weights, kernels, fixture={})
        forced_logits = forced.prefill(prompt, bridge)
        rows = []
        candidate_errors = []
        for step, expected_token in enumerate(reference_tokens):
            scores = forced_logits[-1]
            actual_token = int(np.argmax(scores))
            row = {
                "step": step,
                "expected_token": int(expected_token),
                "actual_argmax": actual_token,
                "exact": actual_token == expected_token,
                "expected_logit": float(scores[expected_token]),
                "actual_argmax_logit": float(scores[actual_token]),
                "cke_margin_actual_minus_expected": float(
                    scores[actual_token] - scores[expected_token]
                ),
            }
            if reference_scores is not None and step < len(reference_scores):
                ids = reference_scores[step]["ids"]
                values = reference_scores[step]["values"]
                errors = [abs(float(scores[token]) - float(value)) for token, value in zip(ids, values)]
                row["official_top5_ids"] = ids
                row["official_top5_max_abs"] = max(errors)
                candidate_errors.extend(errors)
            rows.append(row)
            if expected_token == 3:
                break
            forced_logits = forced.decode(expected_token)[None, :]
        mismatches = [row for row in rows if not row["exact"]]
        forced_reference = {
            "status": "pass" if not mismatches else "numerical_mismatch",
            "steps": len(rows),
            "top1_exact": not mismatches,
            "mismatch_count": len(mismatches),
            "first_mismatch": mismatches[0] if mismatches else None,
            "official_top5_max_abs": max(candidate_errors) if candidate_errors else None,
            "rows": rows,
        }
    return {
        "samples": int(waveform.size),
        "seconds": waveform.size / 16_000.0,
        "text": text,
        "tokens": generated,
        "eos_reached": bool(generated and generated[-1] == 3),
        "alignment": aligned,
        "forced_reference": forced_reference,
        "timing": {
            "frontend_stages": frontend_stages,
            "encoder_seconds": encoder_seconds,
            "decoder_seconds": decoder_seconds,
            "wall_seconds": time.perf_counter() - started,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--audio-lib", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument(
        "--frontend-reference", type=Path,
        help=(
            "Deprecated comparison fixture; inference regenerates the FP32 "
            "Slaney bank from the bundled processor policy."
        ),
    )
    parser.add_argument("--prompt-reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--language", default="en")
    parser.add_argument("--transcript-mode", default="verbatim")
    args = parser.parse_args()
    language = normalize_language_argument(args.language)

    started = time.perf_counter()
    waveform = load_pcm16_mono(args.audio)
    spans = split_audio_energy(waveform)
    if args.max_chunks is not None:
        spans = spans[: args.max_chunks]
    prompt = build_prompt_ids(args.model, language, args.transcript_mode)
    if args.prompt_reference is not None:
        prompt_fixture = np.load(args.prompt_reference)
        expected_prompt = np.asarray(
            prompt_fixture["decoder_input_ids"][0], dtype=np.int64
        )
        if not np.array_equal(prompt, expected_prompt):
            raise ValueError(
                "declarative prompt does not match the pinned reference fixture"
            )
    kernels = Kernels(args.engine, args.audio_lib)
    weights = BumpWeights(args.model)
    mel_filters = processor_mel_filters(kernels.audio, args.model)
    alignment_tokenizer = AlignmentTokenizer(args.model)
    tokenizer_path = args.model / "tokenizer.json"
    reference_report = (
        json.loads(args.reference_report.read_text(encoding="utf-8"))
        if args.reference_report is not None else None
    )

    chunks = []
    transcript_parts = []
    all_words = []
    for index, (start, end) in enumerate(spans):
        reference_tokens = reference_scores = None
        if reference_report is not None:
            sequence = reference_report["generated_token_ids"][index]
            reference_tokens = sequence[len(prompt) :]
            if 3 in reference_tokens:
                reference_tokens = reference_tokens[: reference_tokens.index(3) + 1]
            reference_scores = [
                {
                    "ids": row["ids"][index],
                    "values": row["values"][index],
                }
                for row in reference_report.get("generated_score_top5", [])
            ]
        result = transcribe_chunk(
            waveform[start:end], weights, kernels,
            mel_filters, prompt,
            alignment_tokenizer, tokenizer_path, args.max_new_tokens,
            language,
            reference_tokens, reference_scores,
        )
        result["index"] = index
        result["sample_span"] = [start, end]
        result["time_span_seconds"] = [start / 16_000.0, end / 16_000.0]
        offset = start / 16_000.0
        for word in result["alignment"]["chunks"]:
            all_words.append({
                "text": word["text"],
                "timestamp": [
                    round(offset + float(word["timestamp"][0]), 2),
                    round(offset + float(word["timestamp"][1]), 2),
                ],
                "chunk": index,
            })
        if result["text"].strip():
            transcript_parts.append(result["text"].strip())
        chunks.append(result)

    monotonic = all(
        left["timestamp"][1] <= right["timestamp"][0]
        for left, right in zip(all_words, all_words[1:])
    )
    complete_samples = spans[-1][1] if spans else 0
    complete_source_coverage = complete_samples == waveform.size
    wall_seconds = time.perf_counter() - started
    report = {
        "schema": "cke.cohere_asr_v2.long_audio.v1",
        "status": "pass" if (
            bool(chunks)
            and complete_source_coverage
            and all(chunk["eos_reached"] for chunk in chunks)
            and all(chunk["alignment"]["alignment_error"] is None for chunk in chunks)
            and monotonic
        ) else "fail",
        "scope": "Native CKE bounded-memory sequential chunk transcription",
        "audio": identity(args.audio),
        "audio_seconds": waveform.size / 16_000.0,
        "covered_samples": complete_samples,
        "complete_source_coverage": complete_source_coverage,
        "chunk_policy": {
            "max_seconds": 35.0,
            "quiet_search_seconds": 5.0,
            "energy_window_samples": 1600,
            "contiguous_no_overlap": True,
        },
        "request": {
            "language": args.language,
            "resolved_language": language,
            "transcript_mode": args.transcript_mode,
            "prompt_ids": prompt.tolist(),
        },
        "chunks": chunks,
        "reference_parity": (
            {
                "report": identity(args.reference_report),
                "free_running_exact_chunks": sum(
                    chunk["tokens"] == (
                        (lambda sequence: sequence[: sequence.index(3) + 1] if 3 in sequence else sequence)(
                            reference_report["generated_token_ids"][index][len(prompt) :]
                        )
                    )
                    for index, chunk in enumerate(chunks)
                ),
                "chunks": len(chunks),
                "forced_top1_exact_chunks": sum(
                    chunk["forced_reference"]["top1_exact"] for chunk in chunks
                ),
                "forced_mismatches": sum(
                    chunk["forced_reference"]["mismatch_count"] for chunk in chunks
                ),
                "official_top5_max_abs": max(
                    chunk["forced_reference"]["official_top5_max_abs"]
                    for chunk in chunks
                    if chunk["forced_reference"]["official_top5_max_abs"] is not None
                ),
            }
            if reference_report is not None else None
        ),
        "transcript": " ".join(transcript_parts),
        "words": all_words,
        "monotonic_word_timestamps": monotonic,
        "timing": {
            "wall_seconds": wall_seconds,
            "audio_real_time_factor": (
                wall_seconds / (complete_samples / 16_000.0)
                if complete_samples else None
            ),
        },
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "execution_environment": {
            "platform": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "cke_num_threads": os.environ.get("CK_NUM_THREADS"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
        },
        "model": {
            "weights": identity(weights.path),
            "manifest": identity(weights.manifest_path),
            "mel_filter_source": "processor_config.json:fp32_slaney",
        },
        "runtime": kernels.provenance(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
