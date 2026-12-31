"""Offline circuit inventory and pinned publisher configs. Never certify inference here."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from version.v8.scripts import bringup_checklist_v8 as gates
from version.v8.scripts.build_serving_coverage_inventory_v8 import inventory
from version.v8.scripts.multimodal_contract_v8 import declarations, text_config

TARGETS = gates.V8 / "regression/family_targets.json"


def config_facts(raw):
    doc = json.loads(raw)
    text = text_config(doc)
    signals = declarations(doc)
    moe = text.get("moe", text)
    quant = doc.get("quantization_config", {})

    def dimension(*keys):
        return next((text[key] for key in keys if key in text), None)

    return {key: value for key, value in {
        "model_type": doc.get("model_type"),
        "layers": dimension("num_hidden_layers", "n_layers", "n_layer", "num_layers"),
        "width": dimension("hidden_size", "dim", "n_embd", "n_embed", "d_model"),
        "experts": moe.get("n_routed_experts", moe.get("num_local_experts", moe.get("num_experts"))),
        "top_k": moe.get("num_experts_per_tok"),
        "nextn_layers": text.get("num_nextn_predict_layers"),
        "mtp_layers": signals["steps"] if "mtp" in doc else None,
        "mtp_section": "mtp" in doc,
        "vision_section": signals["vision"],
        "quant_method": quant.get("quant_method"),
        "expert_dtype": quant.get("expert_dtype", moe.get("experts_fake_quant")),
        "compression_ratios": sorted(set(text.get("compress_ratios", []))) or None,
        "engram_layers": text.get("engram_layer_ids"),
    }.items() if value is not None}


def read_targets(circuits, path=TARGETS):
    rows = {}
    for row in json.loads(path.read_bytes()):
        repo = row["repo"]
        if (not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo) or repo.lower() in rows
                or not re.fullmatch("[0-9a-f]{40}", row["revision"])
                or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
                or row["file"] not in {"params.json", "config.json"}
                or row.get("circuit") is not None and row["circuit"] not in circuits):
            raise ValueError(f"invalid or duplicate target {repo}")
        rows[repo.lower()] = row
    if not rows:
        raise ValueError("empty target inventory")
    return list(rows.values())


def verify_config(row, root):
    path = root / row["repo"] / row["file"]
    if not path.is_file():
        return "missing"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        return "digest_mismatch"
    return "match" if config_facts(data) == row["facts"] else "facts_mismatch"


def status(checks, gate):
    if "status" in checks:
        return "error"
    values = {part[gate]["status"] for part in checks.values()}
    if values == {"pass"}:
        return "pass"
    return "fail" if "fail" in values else "blocked"


def report(model="all", config_root=None):
    declarations = {Path(row["circuit_path"]).stem: row for row in inventory()["rows"]}
    declarations[gates.NANO] = {"serving_declaration": "not_assessed"}
    targets = read_targets(declarations)
    if model != "all":
        targets = [r for r in targets if model in (r["repo"], r["repo"].split("/")[-1], r.get("circuit"))]
        names = {model} | {r.get("circuit") for r in targets}
        declarations = {k: v for k, v in declarations.items() if k in names}
        if not declarations and not targets:
            raise ValueError(f"unknown circuit or target {model}")
    for row in targets:
        row["config"] = verify_config(row, config_root) if config_root else "not_checked"
    if config_root and not targets:
        raise ValueError("no pinned config for this selection")
    providers = gates.load(gates.V8 / "kernel_maps/KERNEL_REGISTRY.json")["kernels"]
    circuits = {}
    with tempfile.TemporaryDirectory() as empty:
        for name, declaration in declarations.items():
            checks = gates.attempt(gates.check, name, providers, Path(empty))
            circuits[name] = dict(circuit=status(checks, "circuit"), arithmetic=status(checks, "arithmetic"),
                                  serving=declaration["serving_declaration"], checks=checks)
    return dict(schema="cke.family_inventory.v1", inference="not_assessed", circuits=circuits, targets=targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="all")
    parser.add_argument("--config-root", type=Path, help="local ROOT/owner/repo/{config,params}.json")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--strict", action="store_true", help="require mapped targets and passing circuit and arithmetic checks")
    args = parser.parse_args()
    try:
        data = report(args.model, args.config_root)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print("Declaration checks only. Inference is unassessed.")
        print(f"{'Circuit':48} {'Edges+reductions':18} {'Arithmetic':12} Serving declaration")
        for name, r in data["circuits"].items():
            print(f"{name:48} {r['circuit']:18} {r['arithmetic']:12} {r['serving']}")
        print(f"{'Publisher target':48} {'Config':18} {'Checklist circuit':22} Next verification")
        for r in data["targets"]:
            print(f"{r['repo']:48} {r['config']:18} {r.get('circuit', '-') :22} {r['next']}")
    return int((args.strict and any("circuit" not in r for r in data["targets"]))
               or any(r["config"] not in ("match", "not_checked") for r in data["targets"])
               or any("error" in (r["circuit"], r["arithmetic"])
                      or args.strict and (r["circuit"], r["arithmetic"]) != ("pass", "pass")
                      for r in data["circuits"].values()))


if __name__ == "__main__":
    sys.exit(main())
