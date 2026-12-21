"""List X-Ray interfaces from this checkout without importing or executing providers."""

import argparse
import ast
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path("version/v8/scripts")

REDUCTION_POLICY = (
    "Preserve every numerically valid reduction as a named kernel-map variant. "
    "Never replace or delete one solely to match a particular oracle build or CPU.",
    "Replay identical inputs at the first divergent operation. Record dtype, accumulation order, "
    "shape, layout, threads, affinity, CPU/ISA, cache topology, backend version and actual dispatch.",
    "Different geometry can change tiling or reduction order. A cross-host mismatch alone proves "
    "neither the cause nor which result is more accurate. Check an ordered replay and an "
    "independent higher-precision reference. Keep existing tolerances and report failed gates.",
    "Filter providers by circuit arithmetic first. Benchmark compatible variants on each target "
    "before selecting for performance.",
)

# Stable identifiers and search terms. Read descriptions and arguments from source.
TOPICS = {
    "decoder_pytorch": "pytorch transformers generic decoder text activations first divergence",
    "numerical_parity": "compare manifest first divergence tolerances",
    "performance_attribution": "performance timing profile llama.cpp call coverage",
    "checked_sequence": "pytorch ordered teacher forced text replay",
    "operation_bundle": "operands replay",
    "train_activations": "training gradients backward",
    "execution_state": "policy cache attention",
    "attention_sensitivity": "pytorch sdpa qkv",
    "text_recurrent": "gguf llama.cpp recurrent",
    "conv_operands": "ggml convolution",
    "onnx_qdq": "onnx quantization",
    "vision_parity": "vision pytorch llama.cpp",
    "layer_output_sweep": "layers drift",
    "ck_persistent_replay": "decode cache",
}
EXAMPLES = {
    "decoder_pytorch": "--checkpoint CHECKPOINT --runtime RUNTIME --call-ir CALL.json "
                       "--token-ids TOKENS.json --output-dir OUT",
    "numerical_parity": "--subject-manifest SUBJECT.json --oracle-manifest ORACLE.json "
                        "--profile PROFILE.json --output REPORT.json",
    "performance_attribution": "--ck-profile PROFILE --call-ir CALL.json "
                               "--numerical-report PARITY.json --require-parity --json-out OUT.json",
}


def describe(root, path):
    tree = ast.parse((root / path).read_text(encoding="utf-8"))
    doc = ast.get_docstring(tree) or ""
    name = path.stem.removesuffix("_v8").replace("xray_", "")
    cli = any(isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
              and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__"
              and any(isinstance(c, ast.Constant) and c.value == "__main__"
                      for c in n.test.comparators) for n in tree.body)
    flags = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            flags.update(arg.value for arg in node.args if isinstance(arg, ast.Constant)
                         and isinstance(arg.value, str) and arg.value.startswith("--"))
    tags = TOPICS.get(name, "")
    if name.startswith(("cohere_", "qwen3vl_bf16")):
        tags += " pytorch"
    if "llamacpp" in name:
        tags += " llama.cpp gguf"
    cmd = f"python {path}"
    entry = dict(id=name, kind="cli" if cli else "library", path=str(path),
                 summary=doc.splitlines()[0] if doc else name, tags=tags.split(),
                 declared_flags=sorted(flags))
    if cli:
        entry["command"] = cmd + " --help"
        if name in EXAMPLES:
            entry["example"] = cmd + " " + EXAMPLES[name]
    else:
        entry["symbols"] = [n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                            and not n.name.startswith("_")]
    return entry


def inventory(root=ROOT):
    entries = [describe(root, path.relative_to(root))
               for path in sorted((root / SCRIPTS).glob("*xray*_v8.py"))
               if path.name != Path(__file__).name]
    entries.extend(describe(root, path.relative_to(root))
                   for path in sorted((root / "tests").glob("xray_*_v8.py")))
    for path in ("benchmarks/xray_kv_decode.py", "scripts/test_llamacpp_xray_callback_v8.py"):
        if (root / path).is_file():
            entries.append(describe(root, Path(path)))
    makefile = (root / "Makefile").read_text()
    for name, summary in [
        ("test-bf16-xray", "Run the numerical X-Ray contract suite."),
        ("test-xray-validator-selftest", "Inject faults to check divergence detection."),
        ("test-llamacpp-xray-callback", "Test llama.cpp callback capture against a local build."),
        ("xray-vision-parity", "Run the vision parity adapter."),
        ("bringup-checklist", "Discover model families and checked entries before choosing an oracle."),
        ("xray-prefix", "Check archived upstream rankings, then time verified generated steps with ROUNDS."),
    ]:
        if not any(line.startswith(name + ":") for line in makefile.splitlines()):
            continue
        command = "make " + name
        if name == "xray-vision-parity":
            command += " BACKEND=llamacpp GGUF=PROJECTOR.gguf"
        if name == "bringup-checklist":
            command += " ACTION=inventory MODEL=all"
        if name == "xray-prefix":
            command += " MODEL=MODEL_ID ARTIFACTS=CAPTURE_DIR UPSTREAM=SCORES.npz"
        entries.append(dict(id=name, kind="make", path="Makefile", summary=summary, command=command))
    for path, name, summary, command in [
        ("tests/replay_checked_prefixes.py", "checked-prefixes", "Capture native tokens and compare PyTorch scores.",
         "python -m tests.replay_checked_prefixes --help"),
        ("scripts/benchmark_checked_projection.py", "aot-projection",
         "Benchmark a checked Kokoro projection with optional PyTorch eager, compile and AOTInductor.",
         "python scripts/benchmark_checked_projection.py --torch --out REPORT.json"),
    ]:
        if (root / path).is_file():
            entries.append(dict(id=name, kind="cli", path=path, summary=summary, command=command))
    for path, anchor, name, summary in [
        ("docs/site/codegen.html", "inspect-cpu-code", "aot-inspection",
         "Read PyTorch AOTInductor wrapper and kernel C++ alongside CKE and optimized ONNX graphs."),
        ("docs/site/v8-runbook.html", "oracle-replay", "oracle-replay",
         "Replay first divergence, inspect PyTorch export and AOT, and isolate collective reductions."),
    ]:
        if (root / path).is_file() and f'id="{anchor}"' in (root / path).read_text():
            entries.append(dict(id=name, kind="guide", path=path + "#" + anchor, summary=summary))
    entries.append(dict(id="reduction-policy", kind="guidance", path="docs/site/xray.html#reduction-policy",
                        summary=" ".join(REDUCTION_POLICY), tags=["geometry", "pytorch", "parity"]))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=os.environ.get("XRAY_QUERY", ""))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    words = args.query.casefold().split()
    items = [e for e in inventory() if all(word in json.dumps(e).casefold() for word in words)]
    scope = "Source inventory only. Check dependencies, model support and trusted artifacts before execution."
    if args.json or os.environ.get("XRAY_FORMAT") == "json":
        print(json.dumps(dict(schema="cke.xray.discovery.v1", scope=scope, reduction_policy=REDUCTION_POLICY, entries=items), indent=2))
    else:
        print(scope)
        for entry in items:
            print(f"\n{entry['id']} [{entry['kind']}]  {entry['summary']}")
            print("  " + entry.get("command", entry["path"]))
            if "example" in entry:
                print("  " + entry["example"])
        if not items:
            print("No matching X-Ray interfaces. Run make xray-discover for the full inventory.")
    return 0 if items else 1


if __name__ == "__main__":
    raise SystemExit(main())
