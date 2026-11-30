"""Score one fresh text request with the fixed-pass native Inkling decision circuit."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from version.v8.decision.build_inkling_decision_bf16_request import build_circuit
from version.v8.decision.build_inkling_decision_joint_head import split_attention_weights
from version.v8.decision.inkling_decision_checkpoint import checkpoint_arrays, scratchpad_arrays
from version.v8.decision.run_inkling_decision_bf16_backbone import load_model_config
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


_MARKERS = ("<|content_xml|>", "<|content_invoke_tool_text|>", "<|content_invoke_tool_json|>",
            "<|content_tool_error|>", "<|content_thinking|>")
_SPECIAL = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


def render(value, indent=0):
    prefix = "  " * indent
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(f"{prefix}- {render(item, indent + 1).lstrip()}" for item in value)
    if isinstance(value, dict):
        return "\n".join(
            f"{prefix}{key}:\n{render(item, indent + 1)}" if isinstance(item, (dict, list))
            else f"{prefix}{key}: {render(item)}" for key, item in value.items()
        )
    raise ValueError("unsupported state or question value")


def encode(tokenizer, state, question):
    markers = [tokenizer.token_to_id(marker) for marker in _MARKERS]
    if any(marker is None for marker in markers):
        raise ValueError("missing decision tokenizer marker")
    content, query, option, close, decide = markers
    qt = question["type"]
    criteria = question.get("criteria")

    def described(name, description):
        return name if description is None or description == "" else f"{name}: {render(description)}"

    if qt == "noul":
        if criteria is not None and not isinstance(criteria, dict):
            raise ValueError("noul criteria must be an object")
        criteria = criteria or {}
        keys = ["false", "true"]
        choices = [described("no", criteria.get("false")), described("yes", criteria.get("true"))]
    elif qt == "choice" and isinstance(criteria, dict):
        keys = list(criteria)
        choices = [described(key, criteria[key]) for key in keys]
    elif qt == "score" and isinstance(criteria, list):
        keys = [str(i) for i in range(len(criteria))]
        choices = [render(item) for item in criteria]
    else:
        raise ValueError("unsupported question type or criteria")
    if not 1 <= len(keys) <= 128:
        raise ValueError("expected 1 to 128 options")

    def ids(text):
        return tokenizer.encode(_SPECIAL.sub(r"<¦\1¦>", text), add_special_tokens=False).ids

    tokens = [content, *ids(render(state)), query, *ids(render(question.get("instructions")))]
    positions = []
    for choice in choices:
        tokens.extend((option, *ids(choice), close))
        positions.append(len(tokens) - 1)
    decision = len(tokens)
    tokens.append(decide)
    if len(tokens) > 128:
        raise ValueError("encoded decision exceeds the 128-token fresh-prefill bound")
    length = max(1, positions[0])
    chunks = min(length, 64)
    boundaries = [(i * length + chunks - 1) // chunks for i in range(chunks + 1)]
    spans = list(zip(boundaries, boundaries[1:]))
    return tokens, [decision, *positions], spans, keys


def bind_request(view, tokens, decision_positions, evidence_spans):
    options = len(decision_positions) - 1
    view("ids", np.int32)[:] = tokens
    view("decision_spans", np.int32)[:] = [(i, i + 1) for i in decision_positions]
    view("evidence_spans", np.int32)[:] = evidence_spans
    view("joint.type_ids", np.int32)[:] = [0] + [1] * options
    view("joint.query_span", np.int32)[:] = [[0, 1]]
    view("joint.option_spans", np.int32)[:] = [(i, i + 1) for i in range(1, options + 1)]
    view("joint.owner", np.int32).fill(0)


def run(root, state, question, folder, *, passes, trace=False):
    import torch
    from tokenizers import Tokenizer

    model = load_model_config(root)
    assets = {
        "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
        "heads.pt": "0e00c0a0a7d187b31a799ad006429997200fa77153f9f2ed9414b6589a15f86b",
    }
    for filename, digest in assets.items():
        with (root / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"unsupported decision asset identity for {filename}")
    tokens, selected, evidence, keys = encode(Tokenizer.from_file(str(root / "tokenizer.json")), state, question)
    if any(token >= model["vocab_size"] for token in tokens):
        raise ValueError("request token falls outside the pinned vocabulary")
    graph, config, schema = build_circuit(len(tokens), len(keys), len(evidence), model, passes=passes)
    started = time.monotonic()
    print(json.dumps({"status": "BUILD", "tokens": len(tokens), "passes": passes, "option_keys": keys}), flush=True)
    archive = torch.load(root / "heads.pt", weights_only=True, map_location="cpu")
    extras = scratchpad_arrays(root, schema)
    for prefix, tensors in (("joint.", split_attention_weights(archive["joint_head"])),
                            ("evidence.", archive["evidence_pooler"])):
        extras.update({prefix + name: tensor.float().contiguous().numpy() for name, tensor in tensors.items()})
    weights = checkpoint_arrays(root, schema, model, extra_arrays=extras)
    execute, arena, view, _ = compile_checked_weight_graph(folder, graph, weights, schema, source_config=config)
    ready = time.monotonic()
    print(json.dumps({"status": "RUN", "build_and_load_seconds": ready - started, "arena_bytes": len(arena)}), flush=True)
    bind_request(view, tokens, selected, evidence)
    status = execute(arena, len(arena))
    if status:
        raise RuntimeError(f"generated decision failure {status}")
    if trace:
        names = [
            "embedded", "normalized", "q", "q_clip", "k_ready", "v_ready", "attention_output", "attention_conv",
            "expert_input", "expert_mixture", "mlp_conv", "final_norm_wide",
            "decision_features", "evidence_pool", "evidence_features",
        ]
        for name in graph["activation_buffers"]:
            if name.endswith(("first_layer_output", "expert_ids", "route_weights", "router_logits")):
                names.append(name)
        dtypes = {"bf16": np.uint16, "i32": np.int32, "fp32": np.float32}
        np.savez(folder / "trace.npz", **{
            name: view(name, dtypes[config["activation_buffer_dtypes"][name]]) for name in names
        })
    scores = view("joint.scores").ravel().copy()
    if not np.isfinite(scores).all():
        raise RuntimeError("generated option scores are nonfinite")
    return {
        "status": "COMPLETE", "tokens": tokens, "passes": passes, "option_keys": keys,
        "seconds": time.monotonic() - ready, "raw_scores": scores.tolist(), "selected": keys[int(scores.argmax())],
    }


def compare_scores(scores, expected):
    scores = np.asarray(scores, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    if (scores.ndim != 1 or not scores.size or scores.shape != expected.shape
            or not np.isfinite(scores).all() or not np.isfinite(expected).all()):
        raise ValueError("oracle scores must be finite and match the option count")
    error = float(np.abs(scores - expected).max())
    winner_matches = bool(scores.argmax() == expected.argmax())
    return {"status": "PASS" if error <= 0.02 and winner_matches else "FAIL",
            "max_abs": error, "atol": 0.02, "expected": expected.tolist(), "winner_matches": winner_matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("request_json", type=Path)
    parser.add_argument("question_id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--passes", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--expected", type=Path, help="NPY vector of independently captured scores")
    parser.add_argument("--trace", action="store_true", help="retain native layer, routing and head-input tensors")
    args = parser.parse_args()
    request = json.loads(args.request_json.read_text())
    args.output.mkdir()
    result = run(args.checkpoint, request["state"], request["questions"][args.question_id], args.output,
                 passes=args.passes, trace=args.trace)
    if args.expected:
        result["comparison"] = compare_scores(result["raw_scores"], np.load(args.expected, allow_pickle=False))
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if args.expected and result["comparison"]["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
