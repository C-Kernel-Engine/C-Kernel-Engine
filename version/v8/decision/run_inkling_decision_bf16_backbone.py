"""Run the standalone Inkling BF16 text backbone through one generated entry."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from version.v8.decision.build_inkling_decision_bf16_backbone import build_circuit
from version.v8.decision.inkling_decision_checkpoint import checkpoint_arrays, scratchpad_arrays
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def load_model_config(root):
    config_path = root / "config.json"
    identities = {
        "config.json": "3b186c6e3a0e0eb22b9610f0d05555518fb2d7053056caa909bd65cc25ee37f7",
        "model.safetensors.index.json": "7966187b543fb1dfa25652be7388b21b5dcaf2474305dd633b94acc814210ac7",
    }
    for name, expected in identities.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unsupported checkpoint identity for {name}")
    return json.loads(config_path.read_text())


def run(root, tokens, folder, *, passes, scratchpad=False):
    model = load_model_config(root)
    if not isinstance(tokens, list) or not 1 <= len(tokens) <= 128 or any(
            type(token) is not int or not 0 <= token < model["vocab_size"] for token in tokens):
        raise ValueError("expected 1 to 128 valid integer token IDs")
    graph, config, schema = build_circuit(
        len(tokens), model, passes=passes, scratchpad_inner=2048 if scratchpad else None,
    )
    extra = scratchpad_arrays(root, schema) if scratchpad else None
    arrays = checkpoint_arrays(root, schema, model, extra_arrays=extra)
    started = time.monotonic()
    print(json.dumps({"status": "BUILD", "passes": passes, "tokens": len(tokens),
                      "layer_occurrences": len(graph["contract"]["runtime_invariants"]["layer_schedule"])}), flush=True)
    execute, arena, view, _ = compile_checked_weight_graph(folder, graph, arrays, schema, source_config=config)
    ready = time.monotonic()
    print(json.dumps({"status": "RUN", "build_and_load_seconds": ready - started, "arena_bytes": len(arena)}), flush=True)
    view("ids", np.int32)[:] = tokens
    status = execute(arena, len(arena))
    if status:
        raise RuntimeError(f"generated backbone failure {status}")
    output = view(graph["contract"]["runtime_invariants"]["hidden_output"]).copy()
    if not np.isfinite(output).all():
        raise RuntimeError("generated backbone output is nonfinite")
    np.save(folder / "hidden.npy", output)
    print(json.dumps({"status": "COMPLETE", "seconds": time.monotonic() - ready,
                      "shape": list(output.shape), "raw_hidden_sha256": hashlib.sha256(output).hexdigest()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokens_json", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--passes", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--scratchpad", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    run(args.checkpoint, json.loads(args.tokens_json.read_text()), args.output, passes=args.passes, scratchpad=args.scratchpad)


if __name__ == "__main__":
    main()
