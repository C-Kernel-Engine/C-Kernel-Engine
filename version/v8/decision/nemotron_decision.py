"""Pinned NVIDIA Nemotron 3.5 Decision, independent bidirectional reads in one graph."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from jinja2.sandbox import SandboxedEnvironment

from version.v8.decision import nemotron_mixed_weights as mixed
from version.v8.decision.build_bison_backbone import Backbone
from version.v8.decision.packed_question_layout import PackedQuestionLayout
from version.v8.decision.run_bison_backbone import Checkpoint, execute_graph, file_sha256

REVISION = "23d5cfcfa6df559b92b1d4be81c7d980055f829e"
HASHES = {
    "config.json": "5a1132b6eaa1476b613a368d2a5e2f90c0026c287b5234d119434ecc36c8404c",
    "decision.json": "8d28caeb579e0f123a3ee482ed15ef0988d78de777a3c285e4cbdaf5166c7f2b",
    "decision_template.jinja": "46c2631b0e2ea5b3e96263222099f018c63c66c44acae75c646b3c3adc415bf8",
    "model-00001-of-00004.safetensors": "ac1ec6b8189f867d27614747c03dbcc537b47fe6b0c0d7377e0e37b0e96d1cb7",
    "model-00002-of-00004.safetensors": "165a2e1be3da6ce8e32feb0e30506bbb605f59eabb3d003e1910d5d94ac9137b",
    "model-00003-of-00004.safetensors": "d79962cd5fb59efe2e18ff2b024877c270950877785af9edf55463a6506b9248",
    "model-00004-of-00004.safetensors": "48624310c2c413eff054fda2bd1cdb0dc27ce65b820d31c1c554879332499c55",
    "model.safetensors.index.json": "e56b1de8393a8e0da1109c92730d58c25642ec54350dd1af124a8fd24e987d21",
    "tokenizer.json": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
}


class MinistralDecision(Backbone):
    norm_provider = "rmsnorm_rows_bf16_checked"

    def block(self, index, source, dim, kv):
        prefix = f"layer{index}_"
        base = f"model.layers.{index}."
        width, inner, rows = self.width, self.inner, self.rows
        heads = self.heads
        if heads * dim != width or heads % kv:
            raise ValueError("incompatible GQA geometry")

        def projection(name, x, weight, k, n):
            return self.project(prefix + name, x, base + weight + ".weight", k, n)

        x = self.norm(prefix + "norm", source, base + "input_layernorm.weight", rows, width, [rows, width])
        q = projection("q", x, "self_attn.q_proj", width, width)
        k = projection("k", x, "self_attn.k_proj", width, kv * dim)
        v = projection("v", x, "self_attn.v_proj", width, kv * dim)
        q = self.rotate(prefix + "qr", q, heads, dim, "full")
        k = self.rotate(prefix + "kr", k, kv, dim, "full")
        ctx = self.attend(prefix, q, k, v, dim, kv, "full", dim ** -0.5)
        attn = projection("o", ctx, "self_attn.o_proj", width, width)
        residual = self.pointwise(prefix + "residual", "add_bf16_checked", {"left": source, "right": attn}, width)
        x = self.norm(prefix + "post", residual, base + "post_attention_layernorm.weight",
                      rows, width, [rows, width])
        gate = projection("gate", x, "mlp.gate_proj", width, inner)
        up = projection("up", x, "mlp.up_proj", width, inner)
        act = self.pointwise(prefix + "act", "swiglu_bf16_checked", {"gate": gate, "up": up}, inner)
        down = projection("down", act, "mlp.down_proj", inner, width)
        return self.pointwise(prefix + "out", "add_bf16_checked", {"left": residual, "right": down}, width)


def yarn(dim, settings):
    theta = settings["rope_theta"]
    def boundary(beta):
        turns = settings["original_max_position_embeddings"] / (math.tau * beta)
        return dim * math.log(turns) / (2 * math.log(theta))

    start = math.floor(boundary(settings["beta_fast"]))
    stop = math.ceil(boundary(settings["beta_slow"]))
    pairs = np.arange(dim // 2, dtype=np.float32)
    blend = np.clip((pairs - start) / (stop - start), 0, 1)
    period = np.power(np.float32(theta), pairs * (2 / dim))
    return (1 - blend) / period + blend / (settings["factor"] * period)


def build(config, packed, table_size, labels, *, tree64=False, blas=True):
    rows = len(packed.token_ids)
    dim = config["head_dim"]
    graph = MinistralDecision(rows, table_size, config["hidden_size"], config["num_attention_heads"],
                              config["intermediate_size"], config["rms_norm_eps"], blas=blas and not tree64,
                              projection="linear_rows_bf16_tree64_checked" if tree64 else None)
    graph.graph["name"] = "ministral_decision"
    hidden = "input"
    for i in range(config["num_hidden_layers"]):
        hidden = graph.block(i, hidden, dim, config["num_key_value_heads"])
    graph.readout(hidden, len(packed.answers), labels, norm_weight="model.norm.weight")
    return graph


def options(question, config):
    kind = question.get("type")
    criteria = question.get("criteria")
    if not isinstance(question.get("instructions"), str) or not question["instructions"].strip():
        raise ValueError("nonempty instructions required")
    if set(question) - {"type", "instructions", "criteria"}:
        raise ValueError("unknown question field")
    if kind == "choice" and isinstance(criteria, dict):
        names, meanings = list(criteria), list(criteria.values())
    elif kind == "score" and isinstance(criteria, list):
        names, meanings = list(map(str, range(len(criteria)))), criteria
    elif kind == "noul" and (criteria is None or isinstance(criteria, dict)):
        criteria = {} if criteria is None else criteria
        if set(criteria) - {"true", "false"}:
            raise ValueError("unknown boolean criterion")
        names = config["noul_options"]
        meanings = [criteria.get("false", "No, the condition does not hold."),
                    criteria.get("true", "Yes, the condition holds.")]
    else:
        raise ValueError("invalid question type or criteria")
    codes = config["labels"][kind][:len(names)]
    if len(codes) != len(names) or len(names) < 2 or not all(isinstance(x, str) and x for x in names + meanings):
        raise ValueError("invalid options")
    return [dict(code=c, label=n, meaning=m) for c, n, m in zip(codes, names, meanings)]


def prepare(root, request, *, mixed_weights=False):
    from tokenizers import Tokenizer

    hashes = HASHES
    if mixed_weights:
        hashes = {**mixed.METADATA, **{n: HASHES[n] for n in ("tokenizer.json", "decision_template.jinja")}}
    for name in hashes:
        if not name.endswith(".safetensors") and file_sha256(root / name) != hashes[name]:
            raise ValueError(f"publisher digest mismatch: {name}")
    config = json.loads((root / "decision.json").read_text())
    template = SandboxedEnvironment().from_string((root / "decision_template.jinja").read_text())
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    if not isinstance(request, dict) or "state" not in request or request.get("assets", {}) != {} or (
            set(request) - {"questions", "state", "assets"}):
        raise ValueError("expected a text-only state and questions")
    questions = request.get("questions")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= config["max_questions"]:
        raise ValueError("expected named questions")
    text = json.dumps(request, allow_nan=False, ensure_ascii=False)
    if any(token.content in text for token in tokenizer.get_added_tokens_decoder().values() if token.special):
        raise ValueError("reserved token in request")
    state = json.dumps({"state": request["state"]}, ensure_ascii=False)[:-1]
    prefix = encode(template.render(decision_content=state, decision_part="state")) + [config["state_end_token_id"]]
    ids, positions, spans, answers = [], [], [], []
    for name, question in questions.items():
        if not name or not isinstance(question, dict):
            raise ValueError("invalid question")
        opts = options(question, config)
        fields = dict(question=question["instructions"], options=opts)
        suffix = ", " + json.dumps(fields, ensure_ascii=False)[1:]
        read = prefix + encode(template.render(decision_content=suffix, decision_part="question"))
        if read[-1] != 100 or read.count(100) != 1 or read.count(101) != 1:
            raise ValueError("unexpected decision control tokens")
        # Within this bound Ministral's position-dependent query multiplier is exactly one.
        lo, hi = len(ids), len(ids) + len(read)
        if hi > 512:
            raise ValueError("combined independent reads exceed 512 tokens")
        ids.extend(read)
        positions.extend(range(len(read)))
        spans.extend([(lo, hi, hi, hi)] * len(read))
        codes = [encode(opt["code"]) for opt in opts]
        if any(len(c) != 1 or c[0] == 0 for c in codes) or len(set(c[0] for c in codes)) != len(opts):
            raise ValueError("invalid candidate token")
        answers.append((name, hi - 1, tuple((opt["label"], c[0]) for opt, c in zip(opts, codes))))
    return PackedQuestionLayout(tuple(ids), tuple(positions), tuple(spans), (), tuple(answers))


def decode(question, names, logits):
    if not np.isfinite(logits).all():
        raise ValueError("non-finite decision logits")
    weights = np.exp(logits.astype(np.float64) - logits.max())
    probabilities = weights / weights.sum()
    kind = question["type"]
    if kind == "noul":
        return {"type": kind, "noul": float(probabilities[1])}
    best = int(probabilities.argmax())
    count = len(names)
    result = {"type": kind, "probabilities": dict(zip(names, probabilities.tolist()))}
    if kind == "choice":
        result.update(choice=names[best], confidence=max(0., float((probabilities[best]*count-1)/(count-1))))
    else:
        levels = np.arange(count)
        spread = np.abs(levels - levels.mean()).mean()
        distance = probabilities @ np.abs(levels - best)
        result.update(score=float(probabilities @ levels), legend=dict(zip(names, question["criteria"])),
                      confidence=max(0., float(1-distance/spread)))
    return result


def load_readout(path, labels, width):
    if path is None:
        return None
    from version.v8.decision.run_bison_backbone import bf16_bits, widen

    with np.load(path, allow_pickle=False) as bundle:
        w = bundle["weight"]
        tokens = bundle["tokens"]
        if (w.shape != (len(labels), width) or w.dtype != np.float32 or
                not np.array_equal(tokens, labels) or not np.isfinite(w).all()):
            raise ValueError("readout shape, label order or values do not match")
        bits = bf16_bits(w)
        if not np.isfinite(widen(bits)).all():
            raise ValueError("readout overflows BF16")
        return bits


def run(root, request, output, *, mixed_weights=False, capture=None, tree64=False, readout=None):
    packed = prepare(root, request, mixed_weights=mixed_weights)
    config = json.loads((root / "config.json").read_text())
    tokens, inverse = np.unique(packed.token_ids, return_inverse=True)
    labels = sorted({token for _, _, opts in packed.answers for _, token in opts})
    graph = build(config, packed, len(tokens), len(labels), tree64=tree64)
    dim = config["head_dim"]
    frequencies = {f"rope.full.{dim}": yarn(dim, config["rope_parameters"])}
    weights = mixed.MixedWeights(root) if mixed_weights else Checkpoint(root, HASHES)
    adapted = load_readout(readout, labels, graph.width)
    observed, library, seconds = execute_graph(
        graph, weights, output, frequencies, packed, tokens, inverse, labels,
        {"full"}, config["vocab_size"], "model.embed_tokens.weight", 1., "scores", capture=capture, readout=adapted)
    if capture is not None:
        capture["weight"] = adapted if adapted is not None else weights.tensor("lm_head.weight", [config["vocab_size"], graph.width])[labels].copy()
        capture["tokens"] = labels
        capture["answers"] = packed.answers
    scores, answers = {}, {}
    for row, (name, _, opts) in enumerate(packed.answers):
        logits = observed[row, [labels.index(token) for _, token in opts]]
        scores[name] = logits.tolist()
        answers[name] = decode(request["questions"][name], [o[0] for o in opts], logits)
    report = dict(adapted=adapted is not None, revision=mixed.REVISION if mixed_weights else REVISION,
                  storage="modelopt_expanded_bf16" if mixed_weights else "bf16",
                  reduction="tree64" if tree64 else "fp64", verified_weights=weights.verified, native_seconds=seconds,
                  library_sha256=file_sha256(library), raw_scores=scores, answers=answers,
                  usage=dict(input_tokens=len(inverse), output_tokens=0))
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expand-modelopt", action="store_true", help="expand FP8 and FP4 weights, retain BF16 activations")
    parser.add_argument("--tree64", action="store_true", help="experimental FP32 reduction")
    parser.add_argument("--readout", type=Path, help="use trained option rows, rounded to BF16")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, json.loads(args.request.read_text()), args.output,
                         mixed_weights=args.expand_modelopt, tree64=args.tree64, readout=args.readout), indent=2))
