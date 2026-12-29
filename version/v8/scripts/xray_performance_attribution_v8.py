#!/usr/bin/env python3
"""Aggregate CK X-ray timings and account for a CK-versus-llama wall-time gap.

CK_PROFILE provides exact generated-runtime layer/op timings. llama.cpp's
ordinary CLI exposes an end-to-end prompt time, but not compatible per-node
timings, so the report labels that external remainder explicitly instead of
inventing a cross-runtime layer mapping.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def prefill_path(stderr: str, context_tokens: int, *, require_batched: bool = False) -> dict[str, int]:
    """Count executed chunks, rejecting gaps, duplicated spans and stale generated C."""
    spans = re.findall(
        r"\[CK_TRACE_POS\] chunk_(prefill|decode) token=-1 count=(\d+) before_pos=(\d+) after_pos=(\d+)",
        stderr,
    )
    totals = {"prefill": 0, "decode": 0}
    cursor = 0
    for kind, count, start, end in spans:
        if int(count) <= 0 or int(start) != cursor or int(end) != cursor + int(count):
            raise ValueError(f"invalid {kind} chunk at position {cursor}: {start}..{end}, count={count}")
        if require_batched and kind == "decode" and not (
            int(count) == 1 and cursor > 0 and int(end) == context_tokens
        ):
            raise ValueError(f"unexpected decode fallback at position {cursor}: "
                             f"{count} prompt tokens despite batched continuation support")
        totals[kind] += int(count)
        cursor = int(end)
    if cursor != context_tokens:
        raise ValueError(f"traced {cursor}/{context_tokens} prompt tokens, rebuild the generated runtime")
    return totals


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
    if [row.get("call_idx") for row in rows] != list(expected):
        raise ValueError("missing, repeated or reordered profile calls")
    for row in rows:
        index = row.get("call_idx")
        call = expected.pop(index, None) if type(index) is int else None
        if row.get("mode") != mode or not call or any(row.get(key) != call.get(key) for key in ("op", "layer", "section")):
            raise ValueError(f"unmatched or repeated profile call {index}")
        expected_function = call.get("function")
        config = call_ir.get("config") or {}
        abi = call.get("call_abi") or {}
        # Last-only logits lower to the map's row provider unless the ABI
        # explicitly preserves the GEMM. Require exactly the emitted symbol.
        if (mode == "prefill" and call.get("op") == "logits"
                and str(config.get("logits_layout", "")).lower() == "last"
                and int(config.get("embed_dim", 0)) > 0
                and abi.get("owner") == "kernel_map"
                and abi.get("last_token_dispatch") != "preserve_provider"):
            if __package__:
                from .codegen_capabilities_v8 import resolved_quantized_linear_emission
            else:
                from codegen_capabilities_v8 import resolved_quantized_linear_emission
            linear = resolved_quantized_linear_emission(call)
            if linear and linear.get("row_quantized_function"):
                expected_function = linear["row_quantized_function"]
        if expected_function and expected_function != row.get("kernel"):
            raise ValueError(f"wrong physical kernel at profile call {index}")


def failing_call_time(report, numerical, call_ir=None):
    call = numerical.get("first_failing_call")
    if not call:
        return None
    if call.get("phase") != report["mode"] or type(call.get("call_idx")) is not int or call["call_idx"] < 0:
        raise ValueError("first failing call lacks matching phase or call index")
    matches = [row for row in report["by_call"]
               if row["call_idx"] == call["call_idx"] and row["op"] == call.get("call_op")
               and row["layer"] == call.get("layer") and row["section"] == call.get("call_section")]
    if len(matches) != 1 or matches[0]["calls"] != 1 or matches[0]["kernel"] != call.get("function"):
        raise ValueError("ambiguous or missing first failing call in profile")
    if call_ir is not None:
        failure = numerical.get("first_divergence") or {}
        if failure.get("resolved_execution") != call:
            raise ValueError("first divergence and measured call disagree")
        _check_edge(call_ir, failure)
    return matches[0]


def _check_edge(ir, comparison):
    call = comparison.get("resolved_execution") or {}
    checkpoints = [(op, edge) for op in ir["operations"]
                   for edge in op.get("semantic_checkpoints", [])
                   if edge.get("id") == comparison.get("checkpoint_id")]
    if len(checkpoints) != 1:
        raise ValueError("missing or ambiguous checkpoint in call IR")
    op, edge = checkpoints[0]
    coordinates = {"idx": "call_idx", "op": "call_op", "section": "call_section",
                   "function": "function", "layer": "layer"}
    keys = ("kernel_id", "resolved_contract_id", "storage_dtype", "function", "producer")
    if (call.get("phase") != ir["mode"] or type(call.get("call_idx")) is not int
            or any(op.get(key) != call.get(value) for key, value in coordinates.items())
            or any(not call.get(key) or edge.get(key) != call[key] for key in keys)):
        raise ValueError("checkpoint provider, dtype or numerical contract changed")


def require_verdict(numerical, ir):
    # The tool also runs from a source checkout without an installed v8 package.
    script = Path(__file__).with_name("xray_numerical_parity_v8.py")
    spec = importlib.util.spec_from_file_location("xray_numerical_parity_v8", script)
    parity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parity)
    rows = numerical.get("comparisons")
    if numerical.get("schema") != "cke.xray_numerical_report" or not isinstance(rows, list) or not rows:
        raise ValueError("missing X-Ray comparison evidence")
    if (numerical.get("status") != "pass" or numerical.get("first_divergence")
            or numerical.get("first_failing_call") or numerical.get("ranking_divergence")
            or numerical.get("unresolved_contract_checkpoints")):
        return False
    expected = [edge["id"] for op in ir["operations"] for edge in op.get("semantic_checkpoints", [])]
    if [row.get("checkpoint_id") for row in rows] != expected:
        raise ValueError("incomplete or reordered checkpoint replay")
    for row in rows:
        _check_edge(ir, row)
        metrics = row.get("metrics") or {}
        limits = row.get("threshold") or {}
        if (row.get("status") != "pass" or row.get("failed_metrics")
                or metrics.get("finite") is not True or not limits
                or metrics.get("total_elements", 0) <= 0
                or any(type(v) in (float, int) and not math.isfinite(v)
                       for obj in (metrics, limits) for v in obj.values())
                or parity._metric_status(metrics, limits)[0] != "pass"):
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CK per-layer/op performance X-ray with llama wall-time accounting"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ck-profile", type=Path)
    source.add_argument("--position-trace", type=Path, help="CK_TRACE_POS stderr for one prompt")
    parser.add_argument("--prompt-tokens", type=int, help="Expected positions for --position-trace")
    parser.add_argument("--mode", choices=("prefill", "decode"), default="prefill")
    parser.add_argument("--ck-wall-ms", type=float)
    parser.add_argument("--plan-speedup", type=float, help="Rank individual provider gains on one serial trace")
    parser.add_argument("--llama-wall-ms", type=float)
    parser.add_argument("--ck-workers", type=int, help="Report process CPU occupancy over covered plan intervals")
    parser.add_argument("--call-ir", type=Path, help="Require one matching timer for each declared call")
    parser.add_argument("--numerical-report", type=Path, help="Locate the first failing checkpoint in this capture")
    parser.add_argument("--require-parity", action="store_true", help="Fail on missing or failing numerical evidence")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    if args.ck_workers is not None and (args.ck_workers < 1 or args.plan_speedup is None):
        parser.error("--ck-workers needs a positive count and --plan-speedup")
    if args.require_parity and not (args.numerical_report and args.call_ir):
        parser.error("--require-parity needs --numerical-report and --call-ir")
    if args.plan_speedup is not None and (not args.ck_profile or not args.call_ir or args.ck_wall_ms is None):
        parser.error("--plan-speedup requires --ck-profile, --call-ir and --ck-wall-ms")
    if args.position_trace:
        if (not args.call_ir or args.mode != "prefill" or not args.prompt_tokens
                or args.prompt_tokens < 1 or args.require_parity or args.numerical_report
                or args.ck_wall_ms is not None or args.llama_wall_ms is not None):
            parser.error("--position-trace requires prefill --call-ir and --prompt-tokens only")
        if __package__:
            from .codegen_capabilities_v8 import prefill_history_blockers
        else:
            from codegen_capabilities_v8 import prefill_history_blockers
        ir = json.loads(args.call_ir.read_text())
        if ir.get("mode") != "prefill" or not ir.get("operations"):
            parser.error("expected the prefill call IR")
        blockers = prefill_history_blockers(ir["operations"])
        stderr = args.position_trace.read_text()
        report = {"prefill_history_blockers": blockers, "status": "PASS"}
        try:
            report["prompt_path"] = prefill_path(stderr, args.prompt_tokens)
            if not blockers:
                prefill_path(stderr, args.prompt_tokens, require_batched=True)
        except ValueError as exc:
            report.update(status="FAIL", error=str(exc))
        payload = json.dumps(report, indent=2)
        if args.json_out:
            args.json_out.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return int(report["status"] == "FAIL")
    if args.prompt_tokens is not None:
        parser.error("--prompt-tokens requires --position-trace")
    rows = _rows(args.ck_profile, args.mode)
    ir = None
    if args.call_ir:
        call_bytes = args.call_ir.read_bytes()
        ir = json.loads(call_bytes)
        check_call_coverage(rows, ir, args.mode)
    report = build_report(
        rows,
        mode=args.mode,
        ck_wall_ms=args.ck_wall_ms,
        llama_wall_ms=args.llama_wall_ms,
    )
    if args.plan_speedup is not None:
        if __package__:
            from .performance_planner_v8 import rank_providers
        else:
            from performance_planner_v8 import rank_providers
        report["call_ir_sha256"] = hashlib.sha256(call_bytes).hexdigest()
        report["performance_plan"] = rank_providers(
            ir["operations"], rows, args.ck_wall_ms, args.plan_speedup, target_ms=args.llama_wall_ms,
            workers=args.ck_workers)
    if args.numerical_report:
        numerical = json.loads(args.numerical_report.read_text())
        report["first_failing_call_time"] = failing_call_time(report, numerical, ir)
        report["numerical_status"] = numerical.get("status")
        if args.require_parity:
            report["parity_passed"] = require_verdict(numerical, ir)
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
    return int(args.require_parity and not report["parity_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
