#!/usr/bin/env python3
"""Compare ASR/TTS-transcription reports against one retained text reference."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


WORD = re.compile(r"[\w']+", re.UNICODE)


def words(value: str) -> list[str]:
    return WORD.findall(value.casefold())


def word_error_rate(reference: str, candidate: str) -> dict[str, Any]:
    expected, actual = words(reference), words(candidate)
    previous = list(range(len(actual) + 1))
    for expected_word in expected:
        current = [previous[0] + 1]
        for index, actual_word in enumerate(actual, start=1):
            current.append(min(
                current[-1] + 1,
                previous[index] + 1,
                previous[index - 1] + (expected_word != actual_word),
            ))
        previous = current
    errors = previous[-1]
    return {
        "word_error_rate": errors / max(1, len(expected)),
        "word_errors": errors,
        "reference_words": len(expected),
        "candidate_words": len(actual),
    }


def _nested(document: dict[str, Any], path: str) -> Any:
    value: Any = document
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def transcript(document: dict[str, Any]) -> str:
    for path in ("transcript", "transcript.actual", "result.transcript",
                 "decoder.transcript_text", "text"):
        value = _nested(document, path)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError("candidate report has no supported nonempty transcript field")


def candidate_row(name: str, path: Path, reference: str) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path}: candidate report must be an object")
    status = str(document.get("status", "")).lower()
    if (document.get("schema") == "cke.whisper_e2e" and status == "ok"
            and _nested(document, "decoder.stop") == "segment_complete"):
        status = "pass"
    if status not in {"pass", "passed"}:
        raise ValueError(f"{path}: candidate report is not passing")
    text = transcript(document)
    audio_sha256 = (_nested(document, "audio.sha256") or
                    _nested(document, "input.sha256") or document.get("wav_sha256"))
    audio_seconds = _nested(document, "timing.audio_seconds")
    if audio_seconds is None:
        audio_seconds = document.get("audio_seconds", _nested(document, "input.source_seconds"))
    if audio_seconds is None and document.get("schema") == "cke.whisper_e2e":
        segments = document.get("segments") or []
        if segments:
            audio_seconds = segments[-1].get("end_seconds")
    wall_seconds = _nested(document, "timing.wall_seconds")
    if wall_seconds is None:
        wall_seconds = document.get("total_elapsed_seconds")
    if wall_seconds is None:
        wall_seconds = _nested(document, "timing.parent_wall_seconds")
    if wall_seconds is None:
        wall_seconds = _nested(document, "timing.warm_pipeline_seconds")
    real_time_factor = document.get("real_time_factor")
    if real_time_factor is None:
        real_time_factor = _nested(document, "timing.warm_audio_real_time_factor")
    if real_time_factor is None and isinstance(audio_seconds, (int, float)) and isinstance(
        wall_seconds, (int, float)
    ) and audio_seconds > 0:
        real_time_factor = wall_seconds / audio_seconds
    return {
        "name": name,
        "report": str(path.resolve()),
        "source_schema": document.get("schema"),
        "audio_sha256": audio_sha256,
        "transcript": text,
        "quality": word_error_rate(reference, text),
        "performance": {
            "audio_seconds": audio_seconds,
            "wall_seconds": wall_seconds,
            "real_time_factor": real_time_factor,
        },
    }


def compare(
    reference_path: Path, candidates: list[str], *, audio_sha256: str | None = None,
) -> dict[str, Any]:
    reference = reference_path.read_text(encoding="utf-8").strip()
    if not reference:
        raise ValueError("reference transcript is empty")
    rows = []
    names: set[str] = set()
    for specification in candidates:
        name, separator, raw_path = specification.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError("candidate must use NAME=REPORT.json")
        if name in names:
            raise ValueError(f"duplicate candidate name: {name}")
        names.add(name)
        row = candidate_row(name, Path(raw_path), reference)
        if audio_sha256 is not None and row["audio_sha256"] != audio_sha256:
            raise ValueError(f"{name}: missing or mismatched audio SHA-256")
        rows.append(row)
    if not rows:
        raise ValueError("at least one candidate is required")
    return {
        "schema": "cke.audio_transcription_quality_comparison.v1",
        "status": "pass",
        "reference": {
            "path": str(reference_path.resolve()),
            "words": len(words(reference)),
            "audio_sha256": audio_sha256,
        },
        "candidates": rows,
        "policy": {
            "quality_gate": "not_applied",
            "purpose": "side_by_side_evidence_for_separate_quality_review",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", action="append", default=[])
    parser.add_argument("--audio-sha256", help="Require this WAV SHA-256 on every candidate")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(args.reference, args.candidate, audio_sha256=args.audio_sha256)
    except Exception as error:
        report = {
            "schema": "cke.audio_transcription_quality_comparison.v1",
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
