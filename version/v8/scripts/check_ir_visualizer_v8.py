"""Build or verify independent inference and training views of trusted v8 runs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
INFERENCE = {f"{kind}_{phase}{suffix}": f"{kind}_{phase}{suffix}.json"
             for phase in ("prefill", "decode")
             for kind, suffix in (("ir1", ""), ("layout", ""), ("lowered", "_call"))}
TRAINING = {"ir1_train": "ir1_train_forward.json", "ir2_train": "ir2_train_backward.json",
            "layout_train": "layout_train.json", "train_exec_plan": "train_exec_plan.json"}
SOURCES = {"inference": ("model_v8.c",), "training": ("generated_train_runtime_v8.c",
                                                      "generated_train_runtime_v7.c")}


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def record_sources(data, root):
    """Bind non-JSON source inputs without embedding C or the full vocabulary."""
    paths = data["meta"].get("loaded_paths", {})
    recorded = {}
    for mode, names in SOURCES.items():
        key = "layout_train" if mode == "training" else "layout_decode"
        if key not in paths:
            continue
        for name in names:
            path = Path(paths[key]).parent / name
            if path.is_file() and path.resolve().is_relative_to(root):
                recorded[mode] = {"path": str(path.resolve().relative_to(root)), "sha256": digest(path)}
                break
    preview = data["files"].get("tokenizer_preview", {})
    if preview.get("status") == "ok" and preview.get("path"):
        path = Path(preview["path"]).resolve()
        if path.is_file() and path.is_relative_to(root):
            recorded["tokenizer"] = {"path": str(path.relative_to(root)), "sha256": digest(path)}
    data["meta"]["source_files"] = recorded


def verify_report(root, report, mode):
    root = root.resolve()
    html = report.read_text(encoding="utf-8")
    marker = "<script>window.EMBEDDED_IR_DATA = "
    if html.count(marker) != 1:
        raise ValueError("expected exactly one embedded IR payload")
    data = json.JSONDecoder().raw_decode(html.split(marker, 1)[1])[0]
    files, meta = data["files"], data["meta"]
    if meta.get("strict_run_artifacts") is not True:
        raise ValueError("regenerate with --strict-run-artifacts")
    paths, hashes = meta["loaded_paths"], meta["loaded_hashes"]
    checked = {}

    def check(key, names, *, exact=True):
        # Aliases created for shared UI panels do not establish artifact provenance.
        if key not in paths or key not in files:
            raise ValueError(f"missing original {key}")
        path = Path(paths[key]).resolve()
        if not path.is_relative_to(root) or path.name not in names:
            raise ValueError(f"unexpected source for {key}")
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        original = json.loads(raw)
        if key == "training_experiment_manifest":
            if any(files[key].get(k) != value for k, value in original.items()):
                raise ValueError("embedded experiment identity differs from the run")
        if hashes.get(key) != sha or (exact and original != files[key]):
            raise ValueError(f"stale or mismatched {key}")
        checked[key] = sha

    if meta.get("report_mode", mode) != mode:
        raise ValueError("wrong report mode")
    if mode not in SOURCES:
        raise ValueError("unknown visualizer mode")
    for key, name in (TRAINING if mode == "training" else INFERENCE).items():
        check(key, (name,))
    if mode == "training":
        counts = {"forward": len(files["ir1_train"]["ops"]),
                  "backward": len(files["ir2_train"]["backward"]),
                  "scheduled": len(files["train_exec_plan"]["ops"])}
        if not files["layout_train"].get("tensors"):
            raise ValueError("missing training tensor slots")
        for key in ("training_experiment_manifest", "training_pipeline", "training_batch_preview",
                    "tokenizer_roundtrip", "training_loss_curve", "training_step_profile"):
            if key in paths:
                check(key, (key+".json", key+"_latest.json"),
                      exact=key not in ("training_experiment_manifest", "training_pipeline"))
    else:
        counts = {}
        for phase in ("prefill", "decode"):
            calls = files[f"lowered_{phase}_call"]
            if calls.get("mode") != phase or calls.get("errors") or not files[f"layout_{phase}"].get("memory"):
                raise ValueError(f"invalid {phase} call plan or layout")
            counts[phase] = len(calls["operations"])
    if not all(counts.values()):
        raise ValueError("empty graph")
    sources = meta.get("source_files", {})
    for name in (mode, "tokenizer"):
        if name == "tokenizer" and files.get("tokenizer_preview", {}).get("status") != "ok":
            continue
        entry = sources.get(name, {})
        path = (root / entry.get("path", "")).resolve()
        if (not path.is_relative_to(root) or not path.is_file() or not path.stat().st_size
                or (name == mode and path.name not in SOURCES[mode]) or digest(path) != entry.get("sha256")):
            raise ValueError(f"missing or stale {name} source")
        checked[name] = entry["sha256"]
    profile = files.get("profile_summary") or {}
    if "profile_summary" in paths:
        check("profile_summary", ("profile_summary.json",))
    return {"mode": mode, "operations": counts, "artifact_sha256": checked,
            "report_sha256": digest(report), "tokenizer": "tokenizer" in checked,
            "kernel_profile": any(profile.get(k) for k in ("entries", "by_op", "by_mode")),
            "step_timings": bool(files.get("training_step_profile", {}).get("timings"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Open MODE/ir_report.html offline. Inspect Kernel Flow, Memory Layout, Backward IR, "
        "Data & Tokenizer, X-Ray and Profile. Roofline points are estimates. "
        "Keep measured profiles and hardware counters with the original run."))
    parser.add_argument("--inference", type=Path, metavar="BUILD")
    parser.add_argument("--training", type=Path, metavar="RUN")
    parser.add_argument("--output", type=Path, help="new directory for separate standalone reports")
    parser.add_argument("--verify-only", action="store_true", help="recheck reports in an existing output directory")
    args = parser.parse_args()
    if not args.inference and not args.training and not args.output and not args.verify_only:
        parser.print_help()
        return
    if not args.output or not (args.inference or args.training):
        parser.error("supply --output and at least one run")
    sys.path.insert(0, str(ROOT))
    receipt = args.output / "ir-evidence.json"
    if not args.verify_only and receipt.exists():
        parser.error("existing evidence, use --verify-only or a new output directory")
    results = {}
    for mode, run in (("inference", args.inference), ("training", args.training)):
        if not run:
            continue
        root = run.resolve(strict=True)
        report = args.output / mode / "ir_report.html"
        if not args.verify_only:
            from version.v8.tools.open_ir_visualizer_v8 import generate_html_report
            report.parent.mkdir(parents=True, exist_ok=False)
            generate_html_report(root, report, run_dir=root, strict_run_artifacts=True, report_mode=mode)
        results[mode] = verify_report(root, report, mode)
        print(f"{mode} verified {report} {results[mode]['operations']}")
    if args.verify_only:
        previous = json.loads(receipt.read_text())
        if any(previous.get(mode) != row for mode, row in results.items()):
            raise ValueError("reports differ from the saved evidence")
    else:
        with receipt.open("x") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise SystemExit(f"IR verification failed: {exc}") from exc
