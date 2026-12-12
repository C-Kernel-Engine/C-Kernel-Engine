"""Inventory v8 circuit references, resolved call IR, and runtime harness imports."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "version/v8"
BACKEND = re.compile(r"onednn|dnnl|mkl|sleef|blas|[ds]gemm", re.I)
PACKAGES = {"torch", "numpy", "tokenizers", "safetensors", "scipy", "onnxruntime", "tensorflow", "jax"}


def strings(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)
    elif isinstance(value, str):
        yield value


def elf_dependencies(path):
    """Inspect the artifact without loading it or executing its interpreter."""
    with path.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            return {"error": "not an ELF artifact"}
        stream.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    try:
        metadata = subprocess.run(["readelf", "-W", "-d", str(path)], text=True,
                                  capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"sha256": digest.hexdigest(), "error": str(exc)}
    needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", metadata.stdout)
    return {"sha256": digest.hexdigest(), "dt_needed": sorted(set(needed))}


def inventory(roots, artifacts=()):
    maps = {}
    for path in sorted((V8 / "kernel_maps").glob("*.json")):
        doc = json.loads(path.read_bytes())
        if not isinstance(doc, dict) or "impl" not in doc or not doc.get("id"):
            continue
        deps = list(doc.get("runtime_dependencies", []))
        ext = doc.get("constraints", {}).get("external_runtime")
        if ext:
            deps.extend([ext] if isinstance(ext, str) else ext)
        hints = sorted({m.lower() for m in BACKEND.findall(doc["id"] + " " + doc["impl"].get("function", ""))})
        interface = doc.get("operation_interface", "")
        maps[doc["id"]] = {"declared": sorted(set(deps)), "name_signals": hints,
                           "external_interface": interface if re.search(r"(?:^|\.)external(?:_|\.|$)", interface) else None}
    flagged = {k for k, v in maps.items() if any(v.values())}
    circuits = {}
    for path in sorted((V8 / "circuits").glob("*.json")):
        refs = set(strings(json.loads(path.read_bytes())))
        circuits[path.stem] = sorted(refs & flagged)
    harnesses = {}
    for path in sorted(V8.rglob("run_*.py")):
        imported = set()
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(n.name.split(".")[0] for n in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        packages = sorted(imported & PACKAGES)
        if packages:
            harnesses[str(path.relative_to(ROOT))] = packages
    sys.path.insert(0, str(ROOT))
    from version.v8.scripts.resolve_serving_bundle_v8 import resolve_runtime_dependencies
    verified = {}
    libraries = {str(path): elf_dependencies(path) for path in artifacts}
    bundles = []
    for root in roots:
        for path in sorted(root.rglob("lowered_*_call.json")):
            label = root.resolve() if sum(r.name == root.name for r in roots) > 1 else Path(root.name)
            directory = str(label / path.parent.relative_to(root))
            if directory not in verified:
                for library in sorted(path.parent.glob("*.so*")):
                    if library.is_file():
                        libraries[str(Path(directory) / library.name)] = elf_dependencies(library)
                try:
                    verified[directory] = {"declared": resolve_runtime_dependencies(path.parent, V8)}
                except (OSError, ValueError) as exc:
                    verified[directory] = {"unverified": str(exc).replace(str(root), root.name)}
                metadata_path = path.parent / "weights_manifest.json"
                if metadata_path.is_file():
                    raw = metadata_path.read_bytes()
                    manifest = json.loads(raw)
                    verified[directory]["weights_manifest_sha256"] = hashlib.sha256(raw).hexdigest()
                    verified[directory]["weight_quantization"] = manifest.get("quant_summary")
            body = path.read_bytes()
            plan = json.loads(body)
            ops = plan["operations"]
            ids = {v for op in ops if (v := (op.get("call_abi") or {}).get("kernel_id"))}
            bundles.append(dict(path=str(label / path.relative_to(root)), phase=plan.get("mode"),
                                model=plan.get("config", {}).get("model"), provider_ids=sorted(ids),
                                sha256=hashlib.sha256(body).hexdigest(),
                                selected=sorted(ids & flagged), unknown_maps=sorted(ids - maps.keys()),
                                calls_without_map=sum(not (op.get("call_abi") or {}).get("kernel_id") for op in ops)))
    return {"elf_artifacts": libraries, "provider_count": len(maps), "flagged_providers": {k: maps[k] for k in sorted(flagged)},
            "circuit_references": circuits, "direct_harness_imports": harnesses, "lowered_plans": bundles, "bundle_registry_verification": verified}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, action="append", default=[],
                        help="also scan generated plans under this model/cache directory")
    parser.add_argument("--elf", type=Path, action="append", default=[],
                        help="also inspect an explicitly named ELF executable or library")
    args = parser.parse_args()
    for path in args.elf:
        if not path.is_file():
            parser.error(f"ELF artifact does not exist: {path}")
    for root in args.bundles:
        if not root.is_dir():
            parser.error(f"bundle directory does not exist: {root}")
    print(json.dumps(inventory(args.bundles, args.elf), indent=2))
