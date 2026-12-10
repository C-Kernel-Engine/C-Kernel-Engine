#!/usr/bin/env python3
"""Certify two same-process Cohere ASR v2 native sessions in parallel."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path

from cohere_asr_v2_alignment_v8 import AlignmentTokenizer
from run_cohere_asr_v2_long_audio_v8 import transcribe_chunk
from run_cohere_asr_v2_nano_e2e_v8 import (
    build_prompt_ids,
    load_pcm16_mono,
    normalize_language_argument,
    processor_mel_filters,
)
from xray_cohere_asr_v2_encoder_v8 import BumpWeights, Kernels, identity


def digest(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def fingerprint(result: dict) -> dict:
    alignment = result["alignment"]
    return {
        "eos_reached": bool(result["eos_reached"]),
        "alignment_error": alignment.get("alignment_error"),
        "token_count": len(result["tokens"]),
        "token_ids_sha256": digest(result["tokens"]),
        "transcript_sha256": hashlib.sha256(result["text"].encode("utf-8")).hexdigest(),
        "timed_words_sha256": digest(alignment.get("chunks", [])),
        "word_count": len(alignment.get("chunks", [])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--audio-lib", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--transcript-mode", default="verbatim")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    language = normalize_language_argument(args.language)
    waveform = load_pcm16_mono(args.audio)
    weights = BumpWeights(args.model)
    kernels = Kernels(args.engine, args.audio_lib)
    mel_filters = processor_mel_filters(kernels.audio, args.model)
    prompt = build_prompt_ids(args.model, language, args.transcript_mode)
    alignment_tokenizer = AlignmentTokenizer(args.model)
    tokenizer_path = args.model / "tokenizer.json"

    def run_one() -> dict:
        return transcribe_chunk(
            waveform, weights, kernels, mel_filters, prompt,
            alignment_tokenizer, tokenizer_path, args.max_new_tokens,
            language,
        )

    baseline_started = time.perf_counter()
    baseline = run_one()
    baseline_seconds = time.perf_counter() - baseline_started
    concurrent_started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run_one) for _ in range(2)]
        concurrent_results = [future.result() for future in futures]
    concurrent_seconds = time.perf_counter() - concurrent_started
    expected = fingerprint(baseline)
    observed = [fingerprint(result) for result in concurrent_results]
    status = "pass" if (
        expected["eos_reached"]
        and expected["alignment_error"] is None
        and all(item == expected for item in observed)
    ) else "fail"
    report = {
        "schema": "cke.cohere_asr_v2.concurrent_sessions.v1",
        "status": status,
        "scope": "Two same-process Python-hosted native CKE sessions sharing read-only weights and loaded libraries",
        "privacy": "transcript omitted; deterministic hashes retained",
        "request": {
            "language": args.language,
            "resolved_language": language,
            "transcript_mode": args.transcript_mode,
            "max_new_tokens": args.max_new_tokens,
        },
        "baseline": expected,
        "concurrent": observed,
        "timing": {
            "baseline_seconds": baseline_seconds,
            "concurrent_pair_seconds": concurrent_seconds,
        },
        "audio": identity(args.audio),
        "model": {
            "weights": identity(weights.path),
            "manifest": identity(weights.manifest_path),
            "mel_filter_source": "processor_config.json:fp32_slaney",
        },
        "runtime": kernels.provenance(),
        "limitations": [
            "This certifies correctness isolation, not parallel speedup.",
            "The selected oneDNN path may serialize through its process-global mutex.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
