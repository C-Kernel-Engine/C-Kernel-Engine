"""Run short checked text captures or audit them against an independent logit export."""

import argparse
from contextlib import closing
import json
import os
import platform
import statistics
from pathlib import Path

import numpy as np

from version.v8.scripts import bringup_checklist_v8 as checklist
from version.v8.scripts.xray_numerical_parity_v8 import _load_tensor, sha256_file


def capture(root, name, bundle, weights, prompt):
    from server.checked_chat import Worker

    with closing(Worker(bundle)) as worker:
        ids = worker.encode(prompt)
        if not ids or len(ids) > worker.capacity:
            raise ValueError("empty or oversized prefix")
    root.mkdir(parents=True, exist_ok=False)
    plan = dict(runtime=str(bundle.resolve()), checkpoint=str(weights.resolve()), tokens=ids)
    (root / "capture.json").write_text(json.dumps(plan))
    return checklist.capture_checked_prefixes(root, name, range(1, len(ids) + 1))


def compare(root, name, path):
    """Recheck archived manifests without running inference or overwriting the capture."""
    plan = checklist.load(root / "capture.json")
    tokens = plan["tokens"]
    seq = checklist.checked_decoder(name, 1)
    if not tokens or any(type(t) is not int or not 0 <= t < seq.d["vocab"] for t in tokens):
        raise ValueError("invalid capture tokens")
    with np.load(path, allow_pickle=False) as data:
        source, model = data["source"].item(), data["model"].item()
        ids, logits = data["tokens"], data["logits"]
    if not isinstance(source, str) or not source.strip() or model != name:
        raise ValueError("missing upstream source or wrong model")
    if ids.dtype.kind not in "iu" or ids.tolist() != tokens:
        raise ValueError("upstream token mismatch")
    if (logits.dtype != np.float32 or logits.shape != (len(tokens), seq.d["vocab"])
            or not np.isfinite(logits).all()):
        raise ValueError("invalid upstream logits")

    rows = []
    build = None
    for n, scores in enumerate(logits, 1):
        folder = root / "pytorch" / str(n)
        result = checklist.xray(root, name, "pytorch", n)
        if (result["status"] != "pass" or result.get("unresolved") or not result.get("bit_exact")
                or result.get("ranking") is not True or not result.get("build_identity_sha256")):
            raise ValueError(f"ordered comparison incomplete or divergent at prefix {n}")
        build = build or result["build_identity_sha256"]
        if build != result["build_identity_sha256"]:
            raise ValueError("mixed build identities")
        if checklist.load(folder / "tokens.json")["subject"] != tokens[:n]:
            raise ValueError(f"capture token mismatch at prefix {n}")
        items = checklist.load(folder / "subject.json")["checkpoints"]
        item, = [entry for entry in items if entry["checkpoint_id"] == seq.values["predictions"]]
        if sha256_file(Path(item["tensor_path"])) != item["sha256"]:
            raise ValueError("logit checksum mismatch")
        native = _load_tensor(item)
        if native.shape != scores.shape or not np.isfinite(native).all():
            raise ValueError("invalid native logits")
        top, expected = int(native.argmax()), int(scores.argmax())
        saved = checklist.load(folder / "ranking.json")
        if top != saved["subject"] or top != saved["oracle"]:
            raise ValueError("inconsistent saved ranking")
        delta = native.astype(np.float64) - scores
        rows.append(dict(position=n, native=top, upstream=expected, match=top == expected,
                         max_abs=float(np.max(abs(delta))), rmse=float(np.sqrt(np.mean(delta**2))),
                         native_sha256=item["sha256"], checkpoints=result.get("checkpoints"),
                         native_margin=float(native[top]) - float(np.partition(native, -2)[-2]),
                         native_ties=int(np.count_nonzero(native == native[top])),
                         upstream_ties=int(np.count_nonzero(scores == scores[expected])),
                         native_gap=float(native[top]) - float(native[expected]),
                         upstream_gap=float(scores[expected]) - float(scores[top]),
                         upstream_margin=float(scores[expected]) - float(np.partition(scores, -2)[-2])))
    first = next((row["position"] for row in rows if not row["match"]), None)
    return dict(model=name, source=source, build_identity_sha256=build, ordered_bit_exact=True,
                export_sha256=sha256_file(path), first_rank_difference=first, positions=rows)


def profile(root, name, path, rounds):
    """Time verified generated steps only. Upstream disagreement stays a failure."""
    from tests.wide_decoder_reference import time_checked_sequence
    from version.v8.scripts.xray_checked_sequence_v8 import inspect_sequence, verify_weights

    if not 1 <= rounds <= 100:
        raise ValueError("rounds must be between 1 and 100")
    report = compare(root, name, path)
    plan = checklist.load(root / "capture.json")
    runtime = Path(plan["runtime"]).resolve()
    if (runtime / "base").is_dir():
        runtime /= "base"
    seq, ir, build = inspect_sequence(runtime, lambda context: checklist.checked_decoder(name, context))
    if build != report["build_identity_sha256"]:
        raise ValueError("profile build differs from archived build")
    verify_weights(runtime, seq, ir["memory"], Path(plan["checkpoint"]).resolve())
    expected = [r["native_sha256"] for r in report["positions"]]
    samples = time_checked_sequence(runtime, seq, ir, plan["tokens"], expected, rounds)
    for row, times in zip(report["positions"], zip(*samples, strict=True), strict=True):
        row["median_entry_us"] = statistics.median(times)
    report["timing"] = dict(scope="generated entry only, teacher forced", warmups=1,
                            samples_us=samples, machine=platform.machine(),
                            affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                            median_sequence_us=statistics.median(map(sum, samples)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(checklist.CHECKED), required=True)
    parser.add_argument("--artifacts", type=Path, required=True, help="trusted per-model capture directory")
    parser.add_argument("--report", type=Path, help="write a new JSON report for compare or profile")
    mode = parser.add_subparsers(dest="action", required=True)
    run = mode.add_parser("capture", help="capture every prefix of a short raw prompt")
    run.add_argument("bundle", type=Path)
    run.add_argument("checkpoint", type=Path)
    run.add_argument("prompt")
    audit = mode.add_parser("compare", help="audit a preexisting capture against an upstream NPZ")
    audit.add_argument("export", type=Path)
    bench = mode.add_parser("profile", help="revalidate and time a trusted generated bundle")
    bench.add_argument("export", type=Path)
    bench.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.action in ("compare", "profile"):
        inputs = args.artifacts, args.model, args.export
        report = profile(*inputs, args.rounds) if args.action == "profile" else compare(*inputs)
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.report:
            with args.report.open("x") as target:
                print(payload, file=target)
        print(payload)
        return int(report["first_rank_difference"] is not None)
    if args.report:
        parser.error("--report requires compare or profile")
    rows = capture(args.artifacts, args.model, args.bundle, args.checkpoint, args.prompt)
    print(json.dumps(rows, indent=2, allow_nan=False))
    return int(not rows or any(r["status"] != "pass" or not r.get("bit_exact") or
                               r.get("ranking") is not True or r.get("unresolved") for r in rows.values()))


if __name__ == "__main__":
    raise SystemExit(main())
