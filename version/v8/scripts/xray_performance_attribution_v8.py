#!/usr/bin/env python3
"""Aggregate CK X-ray timings and account for a CK-versus-llama wall-time gap.

CK_PROFILE provides exact generated-runtime layer/op timings. llama.cpp's
ordinary CLI exposes an end-to-end prompt time, but not compatible per-node
timings, so the report labels that external remainder explicitly instead of
inventing a cross-runtime layer mapping.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _rows(path: Path, mode: str) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("entries")
    if not isinstance(rows, list):
        raise ValueError(f"{path} does not contain an entries list")
    if data.get("dropped_entries", 0) != 0 or data.get("total_entries", len(rows)) != len(rows):
        raise ValueError("incomplete CK_PROFILE capture")
    return [row for row in rows if str(row.get("mode", "")) == mode]


def _group(
    rows: Iterable[dict[str, Any]], fields: tuple[str, ...]
) -> list[dict[str, Any]]:
    totals: dict[tuple[Any, ...], float] = defaultdict(float)
    calls: dict[tuple[Any, ...], int] = defaultdict(int)
    for row in rows:
        key = tuple(row.get(field) for field in fields)
        totals[key] += float(row.get("time_us", 0.0) or 0.0)
        calls[key] += 1
    result = []
    for key, time_us in sorted(totals.items(), key=lambda item: -item[1]):
        item = {field: value for field, value in zip(fields, key)}
        item.update(time_ms=time_us / 1000.0, calls=calls[key])
        result.append(item)
    return result


def build_report(
    rows: list[dict[str, Any]],
    *,
    mode: str,
    ck_wall_ms: float | None,
    llama_wall_ms: float | None,
) -> dict[str, Any]:
    if not rows:
        raise ValueError(f"no profile entries for {mode}")
    for row in rows:
        elapsed = row.get("time_us")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid CK_PROFILE duration")
        if not row.get("op") or not row.get("kernel") or row.get("mode", mode) != mode:
            raise ValueError("invalid CK_PROFILE identity")
    if any(t is not None and (not math.isfinite(t) or t <= 0) for t in (ck_wall_ms, llama_wall_ms)):
        raise ValueError("invalid wall time")
    profiled_ms = sum(row["time_us"] for row in rows) / 1000.0
    report: dict[str, Any] = {
        "mode": mode,
        "profiled_ck_ms": profiled_ms,
        "ck_wall_ms": ck_wall_ms,
        "llama_wall_ms": llama_wall_ms,
        "ck_unprofiled_ms": (
            max(0.0, ck_wall_ms - profiled_ms) if ck_wall_ms is not None else None
        ),
        "ck_vs_llama_speed_ratio": (
            ck_wall_ms / llama_wall_ms
            if ck_wall_ms is not None and llama_wall_ms not in (None, 0.0)
            else None
        ),
        "external_gap_ms": (
            ck_wall_ms - llama_wall_ms
            if ck_wall_ms is not None and llama_wall_ms is not None
            else None
        ),
        "by_section": _group(rows, ("section",)),
        "by_call": _group(rows, ("section", "call_idx", "layer", "op", "kernel")),
        "by_layer": _group(rows, ("layer",)),
        "by_op": _group(rows, ("op",)),
        "by_kernel_op": _group(rows, ("kernel", "op")),
        "by_layer_op": _group(rows, ("layer", "op")),
        "attribution_contract": {
            "ck": "generated CK_PROFILE layer/op timers",
            "llama": "end-to-end wall time; per-layer attribution unavailable",
            "rule": "Do not present CK layer timers as llama.cpp layer timers.",
        },
    }
    return report


def check_call_coverage(rows, call_ir, mode):
    """Strict coverage for one unfused replay. Never infer sections from names."""
    if call_ir.get("mode") != mode or not call_ir.get("operations"):
        raise ValueError("missing or wrong-mode call IR")
    expected = {}
    for call in call_ir["operations"]:
        index = call.get("idx")
        if type(index) is not int or index < 0 or index in expected or not call.get("section"):
            raise ValueError(f"invalid or duplicate call index {index}")
        expected[index] = call
    for row in rows:
        index = row.get("call_idx")
        call = expected.pop(index, None) if type(index) is int else None
        if not call or any(row.get(key) != call.get(key) for key in ("op", "layer", "section")):
            raise ValueError(f"unmatched or repeated profile call {index}")
    if expected:
        raise ValueError(f"missing profile calls {list(expected)}")


def failing_call_time(report, numerical):
    call = numerical.get("first_failing_call")
    if not call:
        return None
    if call.get("phase") != report["mode"] or call.get("call_idx") is None:
        raise ValueError("first failing call lacks matching phase or call index")
    matches = [row for row in report["by_call"]
               if row["call_idx"] == call["call_idx"] and row["op"] == call.get("call_op")
               and row["layer"] == call.get("layer") and row["section"] == call.get("call_section")]
    if len(matches) != 1 or (call.get("function") and matches[0]["kernel"] != call["function"]):
        raise ValueError("ambiguous or missing first failing call in profile")
    return matches[0]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CK per-layer/op performance X-ray with llama wall-time accounting"
    )
    parser.add_argument("--ck-profile", type=Path, required=True)
    parser.add_argument("--mode", choices=("prefill", "decode"), default="prefill")
    parser.add_argument("--ck-wall-ms", type=float)
    parser.add_argument("--llama-wall-ms", type=float)
    parser.add_argument("--call-ir", type=Path, help="Require one matching timer for each declared call")
    parser.add_argument("--numerical-report", type=Path, help="Locate the first failing checkpoint in this capture")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    rows = _rows(args.ck_profile, args.mode)
    if args.call_ir:
        check_call_coverage(rows, json.loads(args.call_ir.read_text()), args.mode)
    report = build_report(
        rows,
        mode=args.mode,
        ck_wall_ms=args.ck_wall_ms,
        llama_wall_ms=args.llama_wall_ms,
    )
    if args.numerical_report:
        report["first_failing_call_time"] = failing_call_time(report, json.loads(args.numerical_report.read_text()))
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"CK profiled={report['profiled_ck_ms']:.3f} ms"
        + (
            f", wall={report['ck_wall_ms']:.3f} ms"
            if report["ck_wall_ms"] is not None
            else ""
        )
        + (
            f", llama wall={report['llama_wall_ms']:.3f} ms"
            if report["llama_wall_ms"] is not None
            else ""
        )
    )
    print("rank  time_ms  calls  layer  op")
    for rank, row in enumerate(report["by_layer_op"][: args.top], 1):
        print(
            f"{rank:4d}  {row['time_ms']:7.3f}  {row['calls']:5d}  "
            f"{str(row['layer']):>5}  {row['op']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
