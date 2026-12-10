#!/usr/bin/env python3
"""Create a public aggregate from a potentially private Cohere audio report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    chunks = source.get("chunks", [])
    words = source.get("words", [])
    report = {
        "schema": "cke.cohere_asr_v2.long_audio_public_aggregate.v1",
        "status": source.get("status"),
        "privacy": {
            "raw_audio_retained_locally": True,
            "transcript_retained_locally": True,
            "public_text_redacted": True,
            "source_report_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        },
        "audio": source.get("audio"),
        "audio_seconds": source.get("audio_seconds"),
        "covered_samples": source.get("covered_samples"),
        "complete_source_coverage": source.get("complete_source_coverage"),
        "chunk_policy": source.get("chunk_policy"),
        "chunk_count": len(chunks),
        "chunks": [
            {
                "index": chunk.get("index"),
                "sample_span": chunk.get("sample_span"),
                "time_span_seconds": chunk.get("time_span_seconds"),
                "samples": chunk.get("samples"),
                "seconds": chunk.get("seconds"),
                "eos_reached": chunk.get("eos_reached"),
                "alignment_status": (
                    "pass"
                    if chunk.get("alignment", {}).get("alignment_error") is None
                    else "fail"
                ),
                "word_count": len(chunk.get("alignment", {}).get("chunks", [])),
                "timing": chunk.get("timing"),
            }
            for chunk in chunks
        ],
        "word_count": len(words),
        "monotonic_word_timestamps": source.get("monotonic_word_timestamps"),
        "transcript_sha256": digest_text(str(source.get("transcript", ""))),
        "timed_words_sha256": digest_text(
            json.dumps(words, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        ),
        "reference_parity": source.get("reference_parity"),
        "timing": source.get("timing"),
        "peak_rss_kib": source.get("peak_rss_kib"),
        "model": source.get("model"),
        "runtime": source.get("runtime"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
