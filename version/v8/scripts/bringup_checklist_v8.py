"""Run the v8 bring-up gates. Only pass trusted local build artifacts."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from functools import lru_cache

V8 = Path(__file__).resolve().parents[1]
ROOT = V8.parents[1]
sys.path[:0] = [str(ROOT), str(V8), str(V8 / "scripts")]
from dsl_compiler.configuration import _load_builtin_template_doc, _expand_numerical_operations
from dsl_compiler.reduction_preflight import missing_reductions, check_circuit_reductions
from version.v8.scripts import resolve_attention_contracts_v8 as attention
from version.v8.scripts import resolve_numerical_execution_contracts_v8 as numerical
from version.v8.scripts.audit_template_circuit_v8 import audit_template_explicit_edges
from version.v8.scripts.validate_generated_entry_v8 import load, validate_entry, memory_html
from version.v8.scripts.xray_numerical_parity_v8 import compare_manifests

CONTEXTS = (1024, 2048, 4096, 8192, 10240, 32768, 65536)
ORACLES = ("llama.cpp", "pytorch", "vllm", "sglang")
NANO = "nemochonk_nano"


@lru_cache(None)
def catalog(module):
    return module.load_json(module.DEFAULT_CONTRACTS), module.load_kernel_capabilities()


def declaration(doc, providers, path):
    check_circuit_reductions(doc, providers)
    edges = audit_template_explicit_edges(doc)
    gaps = missing_reductions(doc, providers)
    plans = []
    faults = []
    for key, module in [("required_contracts", attention), ("required_numerical_contracts", numerical)]:
        for op, rule in doc.get(key, {}).items():
            for phase in rule["phases"]:
                try:
                    p = module.resolve_contract(
                        doc,
                        *catalog(module),
                        mode="production",
                        operation=op,
                        phase=phase,
                        source_circuit_path=path,
                    )
                    plans.append([op, phase, p["kernel"]["id"], (p.get("contract") or p["reduction"])["id"]])
                except module.ContractError as exc:
                    faults.append(str(exc))
    return dict(
        circuit=dict(
            status="fail" if gaps or edges["missing"] else "pass",
            missing_reductions=gaps,
            missing_edges=edges["missing"],
        ),
        arithmetic=dict(
            status="fail" if faults else "pass" if plans else "blocked", resolved=plans, faults=faults
        ),
    )


def trace(doc, bundle):
    if not (bundle / "generated.c").is_file() or not (bundle / "layout.json").is_file():
        return dict(structure="blocked", memory="blocked", reason="generated.c and layout.json required")
    if not doc.get("checked_native_entry"):
        return dict(structure="blocked", memory="blocked", reason="entry format unsupported")
    try:
        report = validate_entry(doc, bundle)
    except ValueError as exc:
        return dict(
            structure="pass" if str(exc).startswith(("memory:", "state:", "argument:")) else "fail",
            memory="fail" if str(exc).startswith(("memory:", "state:", "argument:")) else "blocked",
            reason=str(exc),
        )
    (bundle / "verification.html").write_text(memory_html(report))
    return dict(
        structure="pass",
        memory="pass",
        calls=len(report["calls"]),
        regions=len(report["regions"]),
        sha256=report["source_sha256"],
    )


def xray(folder, name, backend, length):
    directory = folder / backend / str(length)
    files = [directory / (k + ".json") for k in ("subject", "oracle", "profile", "tokens")]
    if not all(f.is_file() for f in files):
        return dict(status="blocked", reason="capture missing")
    subject, oracle, profile, tokens = map(load, files)
    if (
        subject["run"]["model"] != name
        or oracle["run"]["model"] != name
        or subject["run"]["phase"] != oracle["run"]["phase"]
        or subject["backend"].lower() not in ("ck", "cke", "ckernel")
        or oracle["backend"].lower() != backend
        or len(tokens["subject"]) != length
        or tokens["subject"] != tokens["oracle"]
        or any(type(t) != int or t < 0 for t in tokens["subject"])
    ):
        raise ValueError("model, phase, backend or input token mismatch")
    result = compare_manifests(subject, oracle, profile)
    if not result["comparisons"]:
        raise ValueError("no comparable checkpoints")
    return dict(
        status=result["status"],
        checkpoints=len(result["comparisons"]),
        first_non_exact=result["first_non_exact_checkpoint"],
        first_divergence=result["first_divergence"],
        unresolved=result["unresolved_contract_checkpoints"],
    )


def attempt(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        return dict(status="fail", reason=f"{type(e).__name__} {e}")


def check(name, providers, root, generate=False):
    base = root / name
    entries = {}
    if name == NANO:
        from version.v8.scripts.nemochonk_nano_v8 import decoder
        from version.v8.scripts.checked_sequence_v8 import compile_sequence

        for variant in ("base", "draft"):
            seq = decoder(draft=variant == "draft")
            doc, _ = seq.finish()
            folder = base / variant
            if generate:
                compile_sequence(folder, seq)
            entries[variant] = dict(
                **declaration(doc, providers, V8 / "circuits/components/nemochonk_nano.json"),
                generated=trace(doc, folder),
            )
    else:
        path = V8 / "circuits" / (name + ".json")
        doc = _expand_numerical_operations(_load_builtin_template_doc(name))
        entries["builtin"] = dict(**declaration(doc, providers, path), generated=trace(doc, base))
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["verify", "inventory"])
    p.add_argument("--model", required=True)
    p.add_argument("--artifacts", type=Path, default=ROOT / "build/bringup")
    p.add_argument("--generate", action="store_true", help="build supported checked entries")
    p.add_argument("--output", type=Path, default=ROOT / "build/bringup-report.json")
    args = p.parse_args()
    names = sorted([x.stem for x in (V8 / "circuits").glob("*.json")] + [NANO])
    requested = [
        n
        for n in names
        if args.model == "all" or n == args.model or (args.model == "gemma" and n.startswith("gemma"))
    ]
    if not requested:
        p.error("unknown model. Choose all, gemma or " + ", ".join(names))
    providers = load(V8 / "kernel_maps/KERNEL_REGISTRY.json")["kernels"]
    report = {"models": {}}
    if args.action == "verify":
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/test_v8_translation_validation.py",
                "tests/test_v8_wide_decoder.py",
                "tests/test_v8_kernel_call_abi.py",
            ],
            cwd=ROOT,
        )
        report["shared_regression"] = "pass" if not result.returncode else "fail"
    for name in requested:
        checks = attempt(check, name, providers, args.artifacts, args.generate)
        row = {"checks": checks}
        if args.action == "verify":
            row["xray"] = {
                b: {str(n): attempt(xray, args.artifacts / name, name, b, n) for n in CONTEXTS}
                for b in ORACLES
            }
        report["models"][name] = row
        print(
            name,
            checks.get("reason")
            or ", ".join(
                f"{k} circuit={v['circuit']['status']} arithmetic={v['arithmetic']['status']} C={v['generated']['structure']} memory={v['generated']['memory']}"
                for k, v in checks.items()
            ),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)
    if args.action == "inventory":
        return 0
    for row in report["models"].values():
        if "status" in row["checks"]:
            return 1
        for entry in row["checks"].values():
            if any(
                v != "pass"
                for v in [
                    entry["circuit"]["status"],
                    entry["arithmetic"]["status"],
                    entry["generated"]["structure"],
                    entry["generated"]["memory"],
                ]
            ):
                return 1
        for length in CONTEXTS:
            results = [b[str(length)] for b in row["xray"].values()]
            if not any(x["status"] == "pass" for x in results) or any(
                x["status"] == "fail" or x.get("unresolved") for x in results
            ):
                return 1
    return int(report["shared_regression"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
