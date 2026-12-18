"""Compile a bounded token-input decision package for the native host."""
import argparse
import json
from pathlib import Path

from tests.replay_nemotron_decision import HASHES, load_readout, prepare, yarn
from version.v8.decision.nemotron_decision import build
from version.v8.decision.run_bison_backbone import Checkpoint, execute_graph, file_sha256


def inputs(packed):
    start = 0
    reads = []
    for _, last, _ in packed.answers:
        reads.append(packed.token_ids[start:last+1])
        start = last+1
    return {"reads": reads}


def package(root, request, output, readout=None, *, tree64=True, static=False):
    if static and not isinstance(request.get("state"), str):
        raise ValueError("static scoring requires a string state")
    packed = prepare(root, request)
    config = json.loads((root / "config.json").read_text())
    labels = sorted({token for _, _, opts in packed.answers for _, token in opts})
    vocab = config["vocab_size"]
    graph = build(config, packed, vocab, len(labels), tree64=tree64)
    dim = config["head_dim"]
    offsets, library, size = execute_graph(
        graph, Checkpoint(root, HASHES), output, {f"rope.full.{dim}": yarn(dim, config["rope_parameters"])},
        packed, None, None, labels, {"full"}, vocab, "model.embed_tokens.weight", 1., "scores",
        keep_arena=True, package=True, emit_object=static, readout=load_readout(readout, labels, graph.width))
    write_manifest(output, packed, labels, vocab, offsets, library, size)
    if isinstance(request.get("state"), str):
        compile_state_input(root, output, packed, static=static)


def compile_state_input(root, output, packed, *, static=False):
    """Freeze question suffixes, leaving the UTF-8 state as a runtime input."""
    from jinja2.sandbox import SandboxedEnvironment
    from version.v8.scripts.compile_native_bpe_v8 import compile_text

    template = SandboxedEnvironment().from_string((root / "decision_template.jinja").read_text())
    prefix = template.render(decision_part="state", decision_content='{"state": "')
    suffixes = []
    for row in inputs(packed)["reads"]:
        split = row.index(101)
        suffixes.append(row[split:])
    path = output / "decision.json"
    manifest = json.loads(path.read_text())
    compile_text(root / "tokenizer.json", output, plan=(prefix, suffixes, manifest), static=static)
    path.write_text(json.dumps(manifest, indent=2))


def write_manifest(output, packed, labels, vocab, offsets, library, size):
    identity = json.loads((output / "build-identity.json").read_text())["build_identity_sha256"]
    keys = ("token_rows", "positions", "full_ranges", "answer_rows", "scores")
    manifest = dict(identity=identity, arena_bytes=size, rows=len(packed.token_ids),
                    questions=len(packed.answers), vocab=vocab, labels=labels,
                    offsets={key: offsets[key] for key in keys},
                    library_sha256=file_sha256(library), arena_sha256=file_sha256(output/"arena.bin"))
    (output / "decision.json").write_text(json.dumps(manifest, indent=2))
    (output / "reads.json").write_text(json.dumps(inputs(packed)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "request", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--readout", type=Path)
    parser.add_argument("--fp64", action="store_true", help="package ordered FP64 projection and attention kernels")
    parser.add_argument("--static", action="store_true", help="also link ck-text-static for independent Linux deployment")
    args = parser.parse_args()
    package(args.checkpoint, json.loads(args.request.read_text()), args.output, args.readout,
            tree64=not args.fp64, static=args.static)
