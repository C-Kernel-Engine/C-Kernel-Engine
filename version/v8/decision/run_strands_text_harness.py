"""Run fresh Strands text decisions with the pinned publisher's text protocol."""

import argparse
import json
from pathlib import Path

import numpy as np

from version.v8.decision.prepare_strands_bf16_backbone import digest
from version.v8.decision.run_strands_adapted_replay import Session


TOKENIZER_SHA256 = "a2cdd2e108566b09079afa8d266e9e65e7c280f27b771218237a06de5ba9cd86"
CONFIG_SHA256 = "1d9625055e88c254d50089116992d08b0567286c9d6fcefb3c025922058ee65a"


def prepare(request, tokenizer, context):
    from strands_decider.prompting import fit_window, option_token_index, render_question, render_state
    from strands_decider.schema import SystemOneRequest

    request = SystemOneRequest.model_validate(request)
    if request.images:
        raise ValueError("Strands text harness accepts text requests only")
    if len(request.questions) > 24:
        raise ValueError("Strands text harness accepts at most 24 questions")
    rendered = [render_question(question) for question in request.questions.values()]
    counts = [question.n_slots for question in rendered]
    if max(counts) > 24:
        raise ValueError("Strands text harness accepts at most 24 options per question")
    state, questions, offsets = fit_window(
        tokenizer, render_state(request.state), [item.text for item in rendered], context,
    )
    width = len(state) + max(map(len, questions))
    tokens = np.zeros((len(counts), width), np.int32)
    mask = np.zeros_like(tokens)
    indices = np.full((len(counts), max(counts)), -1, np.int32)
    for row, (ids, spans, item) in enumerate(zip(questions, offsets, rendered, strict=True)):
        sequence = state + ids
        tokens[row, :len(sequence)] = sequence
        mask[row, :len(sequence)] = 1
        indices[row, :item.n_slots] = [len(state) + index for index in option_token_index(spans, item.option_spans, 0)]
    return request, rendered, {"input_ids": tokens, "attention_mask": mask, "opt_idx": indices,
                               "n_slots": np.asarray(counts, dtype=np.int32)}


def decide(session, request, tokenizer, config):
    from strands_decider.prompting import to_answer

    request, rendered, packet = prepare(request, tokenizer, min(session.context, config["max_length"]))
    result = session.replay(packet)
    answers, trace = {}, {}
    start = 0
    for name, item, count in zip(request.questions, rendered, result["counts"], strict=True):
        scores = result["scores"][start:start + count]
        temperature = config["temperature_by_kind"].get(item.kind, config["temperature"])
        calibrated = scores / np.float32(temperature)
        probabilities = np.exp(calibrated - calibrated.max())
        probabilities /= probabilities.sum()
        answers[name] = to_answer(item, probabilities.tolist(),
                                  ordinal_smoothing=config["ordinal_smoothing"]).model_dump()
        trace[name] = {"options": [{"id": label, "score": float(score), "probability": float(probability)}
                                  for label, score, probability in zip(item.slot_labels, scores, probabilities,
                                                                       strict=True)],
                       "selected": item.slot_labels[int(probabilities.argmax())]}
        start += count
    return {"model": "strands-decider-0.4.0-cke", "answers": answers, "trace": trace,
            "usage": {"input_tokens": int(packet["attention_mask"].sum()), "output_tokens": len(answers)}}


def load_protocol(checkpoint):
    from importlib.metadata import version
    from tokenizers import Tokenizer

    if version("strands-decider") != "0.4.0":
        raise ValueError("expected publisher text protocol strands-decider 0.4.0")
    tokenizer, config = checkpoint / "tokenizer.json", checkpoint / "strands_decider_config.json"
    if digest(tokenizer) != TOKENIZER_SHA256 or digest(config) != CONFIG_SHA256:
        raise ValueError("unexpected pinned Strands tokenizer or decision configuration")
    return Tokenizer.from_file(str(tokenizer)), json.loads(config.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "weights", "bundle", "build-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--request", required=True, action="append", type=Path)
    args = parser.parse_args()
    tokenizer, config = load_protocol(args.checkpoint)
    with Session(args.bundle, args.weights, args.checkpoint / "head.safetensors", args.build_dir) as session:
        for filename in args.request:
            print(json.dumps(decide(session, json.loads(filename.read_text()), tokenizer, config)), flush=True)


if __name__ == "__main__":
    main()
