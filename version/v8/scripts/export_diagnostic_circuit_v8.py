"""List v8 circuit sources and materialize an authored graph for inspection."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


V8 = Path(__file__).resolve().parents[1]
CIRCUITS = V8 / "circuits"
CATALOG = V8 / "reports/diagnostic_circuit_exports.json"


def catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def verified_bytes(graph, name, expected):
    data = (json.dumps(graph, indent=2) + "\n").encode("utf-8")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{name} differs from its pinned circuit snapshot")
    return data


def verify_snapshot(graph, name):
    verified_bytes(graph, name, catalog()[name]["sha256"])


def emit_diagnostic(build_graph, default_output, snapshot_sha256, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = args.output or default_output
    data = verified_bytes(build_graph(), default_output.name, snapshot_sha256)
    if args.check:
        if (args.output is not None or path.exists()) and path.read_bytes() != data:
            raise SystemExit(f"{path} differs from authoring")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def emit_snapshot(build_graph, default_output, description):
    name = default_output.stem.removesuffix("_generated")
    emit_diagnostic(build_graph, default_output, catalog()[name]["sha256"], description)


def build_graph(builder, kwargs):
    match = re.fullmatch(r"(scripts|decision|tts)\.([A-Za-z_]\w*):([A-Za-z_]\w*)", builder)
    if not match:
        raise ValueError("expected scripts, decision or tts followed by .module:function")
    if not isinstance(kwargs, dict):
        raise ValueError("--kwargs must be a JSON object")
    area, module, function = match.groups()
    original = sys.path[:]
    try:
        sys.path[:0] = [str(V8.parents[1]), str(V8 / area)]
        source = importlib.import_module(f"version.v8.{area}.{module}")
        if Path(source.__file__).resolve() != V8 / area / (module + ".py"):
            raise ValueError("builder loaded from unexpected location")
        result = getattr(source, function)(**kwargs)
        from version.v8.scripts.checked_sequence_v8 import Sequence
        from version.v8.scripts.checked_circuit_authoring_v8 import Graph
    finally:
        sys.path[:] = original
    if isinstance(result, Sequence):
        result = result.finish()
    graph = result[0] if isinstance(result, tuple) else result
    if isinstance(graph, Graph):
        graph = graph.circuit
    if not isinstance(graph, dict) or "block_types" not in graph or "sequence" not in graph:
        raise ValueError("builder did not return a circuit or a tuple starting with a circuit")
    return graph


def mapped_stage(request, stage, capacity, packed=None, mixed=False):
    """Export one checked stage using the production mapped request lowering."""
    from version.v8.scripts.mapped_graph_v8 import stages
    from version.v8.scripts.strict_json_v8 import load_unique_json

    if not re.fullmatch(r"[A-Za-z0-9_-]+", request):
        raise ValueError("invalid mapped request name")
    spec = load_unique_json(CIRCUITS / "requests" / (request + ".json"))
    for item in stages(spec, capacity, packed, mixed):
        if item.name == stage:
            return item.g
    raise ValueError(f"unknown mapped stage {stage!r}")


def build_named_graph(recipe):
    module = Path(recipe["builder"]).with_suffix("").as_posix().replace("/", ".")
    return build_graph(module + ":" + recipe["entry"], recipe["kwargs"])


def export_recipe(name, recipe, candidate):
    if "entry" in recipe:
        graph = build_named_graph(recipe)
        if graph.get("name") != name:
            raise ValueError("generated circuit identity differs from catalog")
        candidate.write_bytes(verified_bytes(graph, name, recipe["sha256"]))
    else:
        subprocess.run([sys.executable, str(V8 / recipe["builder"]), "--output", str(candidate)], check=True)
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != recipe["sha256"]:
        raise ValueError(f"{name}: export differs from its pinned circuit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--list", action="store_true", help="show canonical files and pinned builder exports")
    choice.add_argument("--list-builders", action="store_true", help="show discoverable build_circuit entry points")
    choice.add_argument("--name", help="inspect a named declaration or pinned diagnostic export")
    choice.add_argument("--builder", metavar="MODULE:FUNCTION", help="call a local v8 builder, e.g. scripts.unlimited_ocr_clip_v8:unlimited_ocr_clip_circuit")
    parser.add_argument("--kwargs", help="JSON object of keyword arguments for --builder")
    args = parser.parse_args()
    if args.kwargs is not None and not args.builder:
        parser.error("--kwargs requires --builder")
    if args.list_builders:
        if __package__:
            from .report_model_host_ownership_v8 import circuit_builders
        else:
            from report_model_host_ownership_v8 import circuit_builders
        for path in circuit_builders():
            module = ".".join(path.relative_to(V8).with_suffix("").parts)
            print(f"{module}:build_circuit")
        return
    sources = {path.stem: path for path in CIRCUITS.glob("*.json")}
    sources.update({f"vision/{path.stem}": path for path in (CIRCUITS / "vision").glob("*.json")})
    recipes = catalog()
    overlap = sorted(sources.keys() & recipes.keys())
    if overlap:
        parser.error(f"circuit exists as both canonical source and generated export: {overlap}")
    if args.list:
        for name, path in sorted(sources.items()):
            print(f"{name}\tdeclaration\t{path.relative_to(V8)}")
        for name, record in sorted(recipes.items()):
            print(f"{name}\tbuilder\t{record['builder']}")
        return
    if args.name:
        if args.name in sources:
            print(sources[args.name])
            return
        if args.name not in recipes:
            parser.error(f"unknown circuit {args.name!r}, see --list")
        path = CIRCUITS / "generated" / (args.name + "_generated.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            candidate = Path(tmp) / path.name
            export_recipe(args.name, recipes[args.name], candidate)
            candidate.replace(path)
    else:
        # Only import a repository authoring module explicitly selected by the caller.
        graph = build_graph(args.builder, json.loads(args.kwargs or "{}"))
        name = graph.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+", name):
            parser.error("builder returned an invalid circuit name")
        path = CIRCUITS / "generated" / "previews" / (name + "_generated.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            candidate = Path(tmp) / path.name
            candidate.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
            candidate.replace(path)
    print(path)


if __name__ == "__main__":
    main()
