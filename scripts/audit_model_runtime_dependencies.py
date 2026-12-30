"""Inventory v8 circuit references, resolved call IR, and runtime harness imports."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "version/v8"
BACKEND = re.compile(r"onednn|dnnl|mkl|sleef|blas|[ds]gemm", re.I)
PACKAGES = {"transformers", "cupy", "mlx", "jaxlib", "torch", "numpy", "tokenizers", "safetensors", "scipy", "onnxruntime", "tensorflow", "jax"}


def python_dependencies(source):
    """Yield static modules and literal dynamic imports without importing the candidate."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            yield module
            for item in node.names:
                yield module + ("." if node.module else "") + item.name
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in {"import_module", "__import__"} and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    yield arg.value


def candidate_imports(roots, paths, source):
    """Follow repository-local Python imports including package initializers."""
    pending = list(roots)
    seen = set()
    found = {}
    while pending:
        path = pending.pop()
        if path in seen or not path.endswith(".py"):
            continue
        seen.add(path)
        for module in python_dependencies(source(path)):
            tail = module.lstrip(".")
            if not tail:
                continue
            level = len(module) - len(tail)
            parts = tail.split(".")
            if not level and parts[0] in PACKAGES:
                found.setdefault(path, set()).add(parts[0])
            parent = Path(path).parent
            bases = [parent, Path("."), Path("version/v8/scripts")] if not level else [parent.joinpath(*([".."] * (level - 1)))]
            for base in bases:
                for part in parts:
                    base = base / part
                    for candidate in (str(base) + ".py", str(base / "__init__.py")):
                        candidate = os.path.normpath(candidate)
                        if candidate in paths:
                            pending.append(candidate)
    return {key: sorted(value) for key, value in sorted(found.items())}


def provider_dependencies(mapping):
    """Unconditional external requirements. Reduction-specific requirements need call IR."""
    deps = mapping.get("runtime_dependencies", [])
    if not isinstance(deps, list) or not all(isinstance(dep, str) and dep for dep in deps):
        raise ValueError(f"invalid runtime dependencies for {mapping.get('id')}")
    required = set(deps)
    external = mapping.get("constraints", {}).get("external_runtime")
    if external:
        required.update(external if isinstance(external, list) else [external])
    interface = mapping.get("operation_interface") or ""
    if re.search(r"(?:^|\.)external(?:_|\.|$)", interface):
        required.add(interface)
    return required


def local_candidate_imports(root, candidates):
    """Apply the same closure check before the candidate files have been committed."""
    root = root.resolve()
    roots = []
    for candidate in candidates:
        path = candidate.resolve(strict=True)
        if path.suffix != ".py" or not path.is_file():
            raise ValueError(f"expected a Python candidate harness: {path}")
        roots.append(str(path.relative_to(root)))

    class LocalFiles:
        def __contains__(self, name):
            path = (root / name).resolve()
            return path.is_relative_to(root) and path.is_file()

    sys.path.insert(0, str(ROOT))
    from version.v8.scripts.audit_dsl_policy_v8 import execution_findings, offline_reference

    def checked_source(path):
        source=(root/path).read_text()
        if offline_reference(path):
            raise ValueError(f"oracle cannot be a candidate: {path}")
        findings=execution_findings(source,path=path)
        if findings:
            raise ValueError(f"candidate ownership violations: {findings}")
        return source

    return candidate_imports(roots, LocalFiles(), checked_source)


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
    candidates = set(V8.rglob("run_*.py")) | set((ROOT / "benchmarks").rglob("*.py"))
    for path in sorted(candidates):
        imported = {name.split(".")[0] for name in python_dependencies(path.read_text())}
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
    parser.add_argument("--candidate", type=Path, action="append",
                        help="check a local Python candidate harness, including untracked helpers")
    args = parser.parse_args()
    if args.candidate:
        if args.bundles or args.elf:
            parser.error("use --candidate separately from artifact inventory")
        try:
            imports = local_candidate_imports(Path.cwd(), args.candidate)
        except (ValueError, SyntaxError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps({"external_candidate_imports": imports}, indent=2))
        sys.exit(int(bool(imports)))
    for path in args.elf:
        if not path.is_file():
            parser.error(f"ELF artifact does not exist: {path}")
    for root in args.bundles:
        if not root.is_dir():
            parser.error(f"bundle directory does not exist: {root}")
    print(json.dumps(inventory(args.bundles, args.elf), indent=2))
