#!/usr/bin/env python3
"""Build a transcript-redacted Cohere ASR v2 performance/comparison report."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path


def identity(path: Path) -> dict:
    payload = path.read_bytes()
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"\w+", normalized, flags=re.UNICODE)


def edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) > len(right):
        left, right = right, left
    previous = list(range(len(left) + 1))
    for row, right_word in enumerate(right, 1):
        current = [row]
        for column, left_word in enumerate(left, 1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (left_word != right_word),
            ))
        previous = current
    return previous[-1]


def agreement(cke: dict, reference: dict) -> dict:
    actual_text = str(cke["transcript"])
    reference_text = str(reference["transcript"])
    actual_words = words(actual_text)
    reference_words = words(reference_text)
    distance = edit_distance(actual_words, reference_words)
    return {
        "kind": "agreement_with_official_output_not_ground_truth_wer",
        "exact_text": actual_text == reference_text,
        "normalized_words_exact": actual_words == reference_words,
        "cke_words": len(actual_words),
        "official_words": len(reference_words),
        "word_edit_distance": distance,
        "word_edit_rate": distance / len(reference_words) if reference_words else None,
        "cke_transcript_sha256": hashlib.sha256(actual_text.encode()).hexdigest(),
        "official_transcript_sha256": hashlib.sha256(reference_text.encode()).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano-5m-cke", type=Path, required=True)
    parser.add_argument("--nano-5m-official", type=Path, required=True)
    parser.add_argument("--nano-42m-cke", type=Path, required=True)
    parser.add_argument("--nano-42m-official", type=Path, required=True)
    parser.add_argument("--two-b-5m-cke", type=Path, required=True)
    parser.add_argument("--two-b-5m-official", type=Path, required=True)
    parser.add_argument("--parakeet-42m", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    loaded = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in (
            ("nano_5m_cke", args.nano_5m_cke),
            ("nano_5m_official", args.nano_5m_official),
            ("nano_42m_cke", args.nano_42m_cke),
            ("nano_42m_official", args.nano_42m_official),
            ("two_b_5m_cke", args.two_b_5m_cke),
            ("two_b_5m_official", args.two_b_5m_official),
            ("parakeet_42m", args.parakeet_42m),
        )
    }
    n5c, n5o = loaded["nano_5m_cke"], loaded["nano_5m_official"]
    n42c, n42o = loaded["nano_42m_cke"], loaded["nano_42m_official"]
    b5c, b5o = loaded["two_b_5m_cke"], loaded["two_b_5m_official"]
    parakeet = loaded["parakeet_42m"]
    n5_cke = float(n5c["timing"]["wall_seconds"])
    n5_official = float(n5o["timing"]["warm_pipeline_seconds"])
    n42_cke = float(n42c["timing"]["wall_seconds"])
    n42_official = float(n42o["timing"]["warm_pipeline_seconds"])
    b5_cke = float(b5c["timing"]["wall_seconds"])
    b5_official = float(b5o["timing"]["warm_pipeline_seconds"])
    parakeet_seconds = float(parakeet["elapsed_seconds"])
    parakeet_audio_seconds = float(parakeet["input_frames"]) / float(parakeet["sample_rate"])
    report = {
        "schema": "cke.cohere_asr_v2.performance_comparison.v1",
        "status": "pass",
        "privacy": "transcripts omitted; only hashes and normalized agreement counts are published",
        "method": {
            "host": "cke-amd-zen5-01",
            "threads": 16,
            "cke_chunk_scheduling": "sequential",
            "official_chunk_scheduling": "processor batch",
            "official_timing": "warm preprocessing plus generate plus alignment wrapper; model load excluded",
            "cke_timing": "waveform load through transcript and word alignment; model mapping included but page-cache warm",
            "warning": "Scheduling differs; ratios characterize current end-to-end implementations, not isolated kernel throughput.",
        },
        "nano_5min": {
            "audio_seconds": n5c["audio_seconds"],
            "cke_seconds": n5_cke,
            "official_seconds": n5_official,
            "cke_over_official": n5_cke / n5_official,
            "cke_rtf": n5_cke / float(n5c["audio_seconds"]),
            "official_rtf": n5_official / float(n5o["audio_seconds"]),
            "agreement": agreement(n5c, n5o),
        },
        "nano_42min": {
            "audio_seconds": n42c["audio_seconds"],
            "cke_seconds": n42_cke,
            "official_seconds": n42_official,
            "cke_over_official": n42_cke / n42_official,
            "cke_rtf": n42_cke / float(n42c["audio_seconds"]),
            "official_rtf": n42_official / float(n42o["audio_seconds"]),
            "agreement": agreement(n42c, n42o),
        },
        "two_b_5min": {
            "audio_seconds": b5c["audio_seconds"],
            "cke_seconds": b5_cke,
            "official_seconds": b5_official,
            "cke_over_official": b5_cke / b5_official,
            "cke_rtf": b5_cke / float(b5c["audio_seconds"]),
            "official_rtf": b5_official / float(b5o["audio_seconds"]),
            "agreement": agreement(b5c, b5o),
        },
        "historical_parakeet_42min": {
            "source_revision": "87b49720d923f56abd6607c0ad834c837a373cac",
            "audio_seconds": parakeet_audio_seconds,
            "seconds": parakeet_seconds,
            "rtf": parakeet_seconds / parakeet_audio_seconds,
            "cohere_nano_speedup": parakeet_seconds / n42_cke,
            "qualification": "same host and audio hash; historical CKE revision and different model/window policy",
        },
        "evidence": {
            name: identity(path)
            for name, path in (
                ("nano_5m_cke", args.nano_5m_cke),
                ("nano_5m_official", args.nano_5m_official),
                ("nano_42m_cke", args.nano_42m_cke),
                ("nano_42m_official", args.nano_42m_official),
                ("two_b_5m_cke", args.two_b_5m_cke),
                ("two_b_5m_official", args.two_b_5m_official),
                ("parakeet_42m", args.parakeet_42m),
            )
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
