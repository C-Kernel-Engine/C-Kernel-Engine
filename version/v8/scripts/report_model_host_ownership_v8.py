#!/usr/bin/env python3
"""Report source-reviewed request boundaries and the v8 circuits awaiting review."""
import argparse
import ast
from collections import defaultdict
import hashlib
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAGE = ROOT / "docs/site/_pages/v8-model-execution-ownership.html"
SOURCE = "https://github.com/C-Kernel-Engine/C-Kernel-Engine/blob/main/"
# Group component circuits for presentation; never infer execution from a family label.
GROUPS = {
    "microduck": "Microduck",
    "smolvla": "SmolVLA",
    "reki": "Kyutai REKI",
    "sigma": "Nemotron Sigma",
    "drama3": "Drama 3",
    "bison": "Bison",
    "flux": "FLUX 3 Action",
    "cosmos": "Cosmos 3 Edge",
    "flow_unipc": "Flow UniPC",
    "wan_video": "Wan video",
    "audio_transformer": "Shared audio transformer", "whisper_audio": "Whisper",
    "clef_flash": "Clef", "cohere_transcribe": "Cohere Transcribe",
    "cohere_compass": "Cohere Compass", "gemma4": "Gemma 4",
    "kokoro": "Kokoro", "ming3": "Ming3-TTS", "parakeet": "Parakeet",
    "qwen3_tts": "Qwen3-TTS", "qwen3_vl": "Qwen3-VL", "qwen3vl": "Qwen3-VL",
    "gemma3": "Gemma 3", "qwen36vl": "Qwen3.6-VL", "qwen4_exp": "Qwen3.8 Flash Next",
}


def circuit_group(stem):
    return next((name for prefix, name in GROUPS.items()
                 if stem == prefix or stem.startswith(prefix + "_")), stem)


def evidence(source, symbol):
    node = ast.parse(source)
    for name in symbol.split("."):
        matches = [n for n in node.body if getattr(n, "name", None) == name]
        if len(matches) != 1:
            return None
        node = matches[0]
    lines = source.splitlines(keepends=True)
    start = min([node.lineno] + [n.lineno for n in node.decorator_list])
    return hashlib.sha256("".join(lines[start-1:node.end_lineno]).encode()).hexdigest()



def explicit_kernels(node):
    if isinstance(node, dict):
        if isinstance(node.get("op"), str) and isinstance(node.get("kernel"), str):
            yield node["kernel"]
        # Tensor instructions encode [slot, provider, shape, sources, attributes].
        # Block invocations are objects and do not name providers.
        for inst in node.get("instructions", []):
            if isinstance(inst, list) and len(inst) == 5 and isinstance(inst[1], str):
                yield inst[1]
        for value in node.values():
            yield from explicit_kernels(value)
    elif isinstance(node, list):
        for item in node:
            yield from explicit_kernels(item)


def circuit_builders(root=ROOT):
    """Find modules declaring a top-level build_circuit in the v8 authoring areas."""
    for area in ("scripts", "tts", "decision"):
        for path in sorted((root / "version/v8" / area).glob("build_*.py")):
            if any(isinstance(n, ast.FunctionDef) and n.name == "build_circuit"
                   for n in ast.parse(path.read_bytes()).body):
                yield path


def inventory(root=ROOT):
    reviews = json.loads((root / "version/v8/reports/model_host_reviews.json").read_text())
    families = defaultdict(lambda: {"circuits": [], "regressions": [], "builders": [], "reviews": [], "unresolved_kernel_ids": {}})
    circuits = sorted((root / "version/v8/circuits").glob("*.json"))
    if not circuits:
        raise ValueError("missing v8 circuit inventory")
    registry = json.loads((root / "version/v8/kernel_maps/KERNEL_REGISTRY.json").read_bytes())
    mapped = {k["id"] for k in registry["kernels"]}
    explicit = set()
    for path in circuits:
        group = families[circuit_group(path.stem)]
        group["circuits"].append(path.stem)
        document = json.loads(path.read_bytes())
        kernels = set(explicit_kernels(document.get("block_types", {})))
        if document.get("tensor_blocks_version"):
            for variant in document.get("variants", {}).values():
                kernels.update(explicit_kernels(variant.get("block_types", {})))
                kernels.update(variant.get("providers", {}).values())
                if "pcm_kernel" in variant.get("stream", {}):
                    kernels.add(variant["stream"]["pcm_kernel"])
            if "audio_kernel" in document.get("frontend", {}):
                kernels.add(document["frontend"]["audio_kernel"])
        explicit.update(kernels)
        if kernels - mapped:
            group["unresolved_kernel_ids"][path.stem] = sorted(kernels - mapped)
    # A number of families instantiate circuits in Python without a JSON template.
    # Unknown authors using this convention get a visible pending row.
    for path in circuit_builders(root):
        group = circuit_group(path.stem.removeprefix("build_"))
        families[group]["builders"].append(str(path.relative_to(root)))
    regression = root / "version/v8/regression"
    for path in sorted(regression.glob("families*.json")):
        for row in json.loads(path.read_bytes())["families"]:
            group = "Gemma 3" if row["id"] == "gemma" else circuit_group(row["id"])
            if row["id"] not in families[group]["regressions"]:
                families[group]["regressions"].append(row["id"])
    for model in json.loads((regression / "long_context_models.json").read_bytes())["models"]:
        families[circuit_group(model["id"])]["regressions"].append(model["id"])
    for family, rows in reviews.items():
        for row in rows:
            path = root / row["path"]
            current = evidence(path.read_text(), row["symbol"]) if path.is_file() else None
            families[family]["reviews"].append(dict(row, current=current == row["source_sha256"]))
    snapshots = root / "version/v8/reports/ir_visualizer_examples.json"
    examples = json.loads(snapshots.read_text()) if snapshots.exists() else {}
    for family, group in families.items():
        group["ir_visualizer"] = {mode: examples.get(family, {}).get(mode)
                                  for mode in ("inference", "training")}
    return dict(schema="cke.model_host_ownership.v1", circuit_count=len(circuits),
                explicit_kernel_count=len(explicit), families=dict(sorted(families.items())))


def page(report):
    text = ['<!-- TITLE: Model execution ownership -->', '<!-- NAV: contributing -->',
            '<div class="container"><h1>Model execution ownership</h1>',
            '<p>Review the highest-priority open stages first. Each finding identifies the request or diagnostic path inspected.</p>',
            '<p>Coverage includes every checked-in v8 circuit, the regression manifest, and explicitly reviewed '
            'Python-authored families. Builders under scripts, tts and decision exposing build_circuit are discovered automatically. Unreviewed paths need inspection. A Python loop alone establishes neither '
            'a missing arithmetic kernel nor a measured performance penalty. Native delegation describes a call site; '
            'full-request certification requires separate artifact-backed execution.</p>',
            '<h2>Reviewed stages</h2><table><thead><tr><th>Family and boundary</th><th>Source finding</th>'
            '<th>Next verification</th></tr></thead><tbody>']
    stages = [(name, r) for name, g in report["families"].items() for r in g["reviews"]]
    for name, r in sorted(stages, key=lambda pair: not pair[1].get("priority")):
        status = escape(r["kind"]) if r["current"] else "Review stale"
        link = SOURCE + r["path"]
        if r.get('priority'):
            status = 'High priority · ' + status
        text.append(f'<tr><td>{escape(name)}<br>{status}</td><td>{escape(r["stage"])} '
                    f'<a href="{escape(link)}"><code>{escape(r["symbol"])}</code></a></td>'
                    f'<td>{escape(r["next"])}</td></tr>')
    text += ['</tbody></table><h2>Coverage by family or component</h2>',
             '<p>Run <code>version/v8/scripts/cks-v8-run discover ir --help</code> to inspect generated artifacts offline. '
             'These are archived examples for individual builds. A dash means no report recorded here. '
             'The counts describe calls or graph operations. They do not establish numerical parity or CPU portability. '
             f'<a href="{SOURCE}version/v8/reports/ir_visualizer_examples.json">Example hashes</a></p>',
             '<table><thead><tr><th>Family</th><th>IR visualizer</th><th>Current stage reviews</th><th>Circuit builders</th><th>Circuit or regression IDs</th></tr></thead><tbody>']
    for name, group in report["families"].items():
        count = sum(r["current"] for r in group["reviews"])
        ids = sorted(set(group["circuits"] + group["regressions"]))
        views = []
        for mode, example in group["ir_visualizer"].items():
            summary = "—"
            if example:
                counts = ", ".join(f"{int(n)} {escape(k)}" for k, n in example["operations"].items())
                summary = f'{escape(example["scope"])} ({counts})'
            views.append(f"{mode.title()} {summary}")
        text.append(f'<tr><td>{escape(name)}</td><td>{"<br>".join(views)}</td><td>{count or "Needs review"}</td>'
                    f'<td>{len(group["builders"])}</td><td>{escape(", ".join(ids)) or "No manifest ID"}</td></tr>')
    text += ['</tbody></table><h2>Explicit kernel references</h2>',
             f'<p>{report["explicit_kernel_count"]} distinct kernel IDs appear on operation nodes in the JSON circuit blocks. '
             'This checks registry membership. Implicit selections, Python math and ABI suitability need separate checks.</p>']
    missing = [(c, ids) for group in report["families"].values() for c, ids in group["unresolved_kernel_ids"].items()]
    for circuit, ids in missing:
        text.append(f'<p>{escape(circuit)}: unresolved in the registry: {escape(", ".join(ids))}</p>')
    if not missing:
        text.append('<p>All explicit IDs in this inventory resolve in the registry.</p>')
    text += ['<p>When a tracked function changes, inspect its current callers and update the finding in '
             '<code>version/v8/reports/model_host_reviews.json</code>. Recompute its source digest with the '
             'report module’s <code>evidence(source, symbol)</code>, then regenerate this page with '
             '<code>python3 version/v8/scripts/report_model_host_ownership_v8.py</code>.</p>']
    return "\n".join(text + ['</div>', ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="require the committed HTML to be current")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    report = inventory()
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    stale = []
    for name, group in report["families"].items():
        stale.extend(f'{name}: {r["symbol"]}' for r in group["reviews"] if not r["current"])
    if args.summary:
        with args.summary.open("a") as out:
            print("### Model execution ownership\n", file=out)
            print(f'{report["circuit_count"]} v8 circuit files inventoried. See the JSON artifact for all rows.\n', file=out)
            for name, group in report["families"].items():
                for r in group["reviews"]:
                    if r["current"] and r["kind"] in ("Python scheduling", "Python arithmetic", "Python state updates"):
                        print(f'- **{name}** — {r["stage"]} ({r["symbol"]})', file=out)
    rendered = page(report)
    if stale and not args.check:
        raise SystemExit(f"Reinspect changed or missing symbols before updating their source hashes: {stale}")
    if args.check:
        failures = [f"{name}: unresolved explicit kernel {kernel} in {circuit}"
                    for name, group in report["families"].items()
                    for circuit, ids in group["unresolved_kernel_ids"].items()
                    for kernel in ids]
        failures.extend(f"{name}: changed or missing reviewed symbol" for name in stale)
        if failures:
            raise SystemExit("\n".join(f"ERROR: {message}" for message in failures))
        built = PAGE.parent.parent / PAGE.name
        content = rendered[rendered.index('<div class="container">'):].strip()
        if (not PAGE.is_file() or PAGE.read_text() != rendered
                or not built.is_file() or content not in built.read_text()):
            raise SystemExit("ERROR: regenerate the model execution ownership page and rebuild the site")
    else:
        PAGE.write_text(rendered)


if __name__ == "__main__":
    main()
