#!/usr/bin/env python3
"""Certify Cohere ASR v2 languages and transcript modes on public fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from cohere_asr_v2_alignment_v8 import AlignmentTokenizer
from run_cohere_asr_v2_long_audio_v8 import transcribe_chunk
from run_cohere_asr_v2_nano_e2e_v8 import (
    build_prompt_ids,
    load_pcm16_mono,
    processor_mel_filters,
)
from xray_cohere_asr_v2_encoder_v8 import BumpWeights, Kernels, identity


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def ids_hash(values: list[int]) -> str:
    payload = json.dumps(values, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def select_language_samples(catalog: dict) -> dict[str, dict]:
    samples = catalog.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("sample catalog must contain a nonempty samples list")
    selected: dict[str, dict] = {}
    sample_ids: set[str] = set()
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"sample catalog row {index} is not an object")
        sample_id = sample.get("sample_id")
        language = sample.get("language")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"sample catalog row {index} has no sample_id")
        if sample_id in sample_ids:
            raise ValueError(f"sample catalog has duplicate sample_id {sample_id!r}")
        sample_ids.add(sample_id)
        if not isinstance(language, str) or not language:
            raise ValueError(f"sample {sample_id!r} has no language")
        outputs = sample.get("outputs")
        if not isinstance(outputs, dict) or any(
            mode not in outputs for mode in ("verbatim", "clean")
        ):
            raise ValueError(f"sample {sample_id!r} lacks verbatim/clean outputs")
        selected.setdefault(language, sample)
    if not selected:
        raise ValueError("sample catalog selected no languages")
    return selected


def validate_reference_cases(
    reference: dict, selected: dict[str, dict],
) -> dict[tuple[str, str], dict]:
    rows = reference.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("pinned reference must contain a nonempty cases list")
    samples = {sample["sample_id"]: sample for sample in selected.values()}
    indexed: dict[tuple[str, str], dict] = {}
    for index, case in enumerate(rows):
        if not isinstance(case, dict):
            raise ValueError(f"pinned reference case {index} is not an object")
        key = (case.get("sample_id"), case.get("transcript_mode"))
        if not all(isinstance(item, str) and item for item in key):
            raise ValueError(f"pinned reference case {index} has an invalid identity")
        if key in indexed:
            raise ValueError(f"pinned reference has duplicate case {key!r}")
        prompt = case.get("prompt_ids")
        generated = case.get("generated_token_ids")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"pinned reference case {key!r} has no prompt IDs")
        if not isinstance(generated, list) or len(generated) <= len(prompt):
            raise ValueError(f"pinned reference case {key!r} has no generated trajectory")
        sample = samples.get(key[0])
        if sample is not None:
            digest = sample.get("audio_sha256")
            if not digest or (case.get("audio") or {}).get("sha256") != digest:
                raise ValueError(f"pinned reference case {key!r} audio hash mismatch")
            if case.get("language") != sample["language"]:
                raise ValueError(f"pinned reference case {key!r} language mismatch")
        if generated[:len(prompt)] != prompt:
            raise ValueError(f"pinned reference case {key!r} has a different prompt prefix")
        top5 = case.get("generated_score_top5")
        if not isinstance(top5, list) or not top5:
            raise ValueError(f"pinned reference case {key!r} has no score trajectory")
        if len(top5) != len(generated) - len(prompt):
            raise ValueError(f"pinned reference case {key!r} score trajectory length mismatch")
        for step, row in enumerate(top5):
            ids, values = row.get("ids"), row.get("values")
            if not isinstance(ids, list) or not isinstance(values, list) or len(ids) != len(values):
                raise ValueError(f"pinned reference case {key!r} score step {step} is malformed")
            if not values or not np.isfinite(np.asarray(values, dtype=np.float64)).all():
                raise ValueError(f"pinned reference case {key!r} score step {step} is non-finite")
        indexed[key] = case
    expected = {
        (sample["sample_id"], mode)
        for sample in selected.values()
        for mode in ("verbatim", "clean")
    }
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))
        unexpected = sorted(set(indexed) - expected)
        raise ValueError(
            f"pinned reference coverage mismatch: missing={missing}, "
            f"unexpected={unexpected}"
        )
    return indexed


def compare_word_times(actual_words: list[dict], expected_words: list) -> dict:
    """Only compare boundaries for the same word sequence. Never log word text."""
    same_words = [w["text"] for w in actual_words] == [w[0] for w in expected_words]
    maximum = None
    first = None
    if same_words:
        for index, (word, expected) in enumerate(zip(actual_words, expected_words, strict=True)):
            for edge, actual, reference in zip(
                ("start", "end"), word["timestamp"], expected[1:], strict=True
            ):
                delta = abs(float(actual) - float(reference))
                if not np.isfinite(delta):
                    raise ValueError(f"non-finite timestamp at word {index} {edge}")
                maximum = delta if maximum is None else max(maximum, delta)
                if delta and first is None:
                    first = dict(word_index=index, boundary=edge, actual=actual, reference=reference)
    return dict(
        word_text_exact=same_words,
        timestamps_exact=maximum == 0.0,
        max_timestamp_abs_seconds=maximum,
        first_timestamp_mismatch=first,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--audio-lib", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument(
        "--frontend-reference", type=Path,
        help=(
            "Deprecated comparison fixture; inference regenerates the FP32 "
            "Slaney bank from the bundled processor policy."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    started = time.perf_counter()
    catalog = json.loads(args.samples.read_text(encoding="utf-8"))
    selected = select_language_samples(catalog)
    reference_cases = {}
    if args.reference_report is not None:
        reference = json.loads(args.reference_report.read_text(encoding="utf-8"))
        reference_cases = validate_reference_cases(reference, selected)
    weights = BumpWeights(args.model)
    kernels = Kernels(args.engine, args.audio_lib)
    tokenizer = AlignmentTokenizer(args.model)
    tokenizer_path = args.model / "tokenizer.json"
    mel_filters = processor_mel_filters(kernels.audio, args.model)
    cases = []
    for language, sample in sorted(selected.items()):
        audio_path = args.audio_root / Path(sample["audio"]).name
        waveform = load_pcm16_mono(audio_path)
        if hashlib.sha256(audio_path.read_bytes()).hexdigest() != sample["audio_sha256"]:
            raise ValueError(f"{audio_path}: fixture hash mismatch")
        for mode in ("verbatim", "clean"):
            pinned_reference = reference_cases.get((sample["sample_id"], mode))
            if args.reference_report is not None and pinned_reference is None:
                raise ValueError(
                    f"pinned reference is missing {sample['sample_id']} {mode}"
                )
            expected = sample["outputs"][mode]
            expected_transcript = (
                pinned_reference["transcript"]
                if pinned_reference is not None else expected["transcript"]
            )
            expected_words = (
                [
                    [chunk["text"], *chunk["timestamp"]]
                    for chunk in pinned_reference["alignment"]["chunks"]
                ]
                if pinned_reference is not None else expected["words"]
            )
            prompt = build_prompt_ids(args.model, language, mode)
            # Publisher samples only provide transcript and word alignment.
            prompt_exact = expected_tokens = None
            if pinned_reference is not None:
                prefix = pinned_reference["prompt_ids"]
                prompt_exact = prompt.tolist() == prefix
                expected_tokens = pinned_reference["generated_token_ids"][len(prefix):]
            reference_scores = (
                pinned_reference.get("generated_score_top5")
                if pinned_reference is not None else None
            )
            reference_tokens = expected_tokens
            if reference_tokens is not None and 3 in reference_tokens:
                reference_tokens = reference_tokens[: reference_tokens.index(3) + 1]
            result = transcribe_chunk(
                waveform, weights, kernels, mel_filters, prompt, tokenizer,
                tokenizer_path, args.max_new_tokens, language,
                reference_tokens=reference_tokens,
                reference_scores=reference_scores,
            )
            tokens_exact = None if expected_tokens is None else result["tokens"] == expected_tokens
            first_token_mismatch = None
            if expected_tokens is not None and not tokens_exact:
                limit = min(len(result["tokens"]), len(expected_tokens))
                mismatch_index = next(
                    (
                        index
                        for index in range(limit)
                        if result["tokens"][index] != expected_tokens[index]
                    ),
                    limit,
                )
                first_token_mismatch = {
                    "index": mismatch_index,
                    "actual": (
                        result["tokens"][mismatch_index]
                        if mismatch_index < len(result["tokens"]) else None
                    ),
                    "reference": (
                        expected_tokens[mismatch_index]
                        if mismatch_index < len(expected_tokens) else None
                    ),
                }
            actual_words = result["alignment"]["chunks"]
            boundaries = compare_word_times(actual_words, expected_words)
            transcript_exact = result["text"] == expected_transcript
            cases.append({
                "sample_id": sample["sample_id"],
                "language": language,
                "transcript_mode": mode,
                "audio": identity(audio_path),
                "status": "pass" if (
                    result["eos_reached"]
                    and result["alignment"]["alignment_error"] is None
                    and (pinned_reference is None or (prompt_exact and tokens_exact))
                    and transcript_exact and boundaries["timestamps_exact"]
                ) else "numerical_mismatch",
                "eos_reached": result["eos_reached"],
                "prompt_exact": prompt_exact,
                "tokens_exact": tokens_exact,
                "actual_token_count": len(result["tokens"]),
                "reference_token_count": (
                    len(expected_tokens) if expected_tokens is not None else None
                ),
                "actual_token_ids_sha256": ids_hash(result["tokens"]),
                "reference_token_ids_sha256": (
                    ids_hash(expected_tokens) if expected_tokens is not None else None
                ),
                "first_token_mismatch": first_token_mismatch,
                "forced_reference": result["forced_reference"],
                "transcript_exact": transcript_exact,
                "actual_transcript_sha256": text_hash(result["text"]),
                "reference_transcript_sha256": text_hash(expected_transcript),
                **boundaries,
                "actual_words": len(actual_words),
                "reference_words": len(expected_words),
                "alignment_error": result["alignment"]["alignment_error"],
                "timing": result["timing"],
            })
    passed = sum(case["status"] == "pass" for case in cases)
    report = {
        "schema": "cke.cohere_asr_v2.multilingual.v1",
        "status": "pass" if passed == len(cases) else "numerical_mismatch",
        "scope": "One public FLEURS fixture per declared language in verbatim and clean modes",
        "token_reference_available": args.reference_report is not None,
        "languages": sorted(selected),
        "modes": ["verbatim", "clean"],
        "passed": passed,
        "cases_total": len(cases),
        "cases": cases,
        "privacy": "transcript text omitted; public fixture IDs and hashes retained",
        "model": {
            "weights": identity(weights.path),
            "manifest": identity(weights.manifest_path),
            "mel_filter_source": "processor_config.json:fp32_slaney",
        },
        "runtime": kernels.provenance(),
        "samples": identity(args.samples),
        "reference": (
            identity(args.reference_report)
            if args.reference_report is not None else
            {"kind": "publisher_fp32_samples_json"}
        ),
        "wall_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
