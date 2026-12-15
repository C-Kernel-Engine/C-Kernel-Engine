"""Render plain-text choice questions for the pinned Bison packed backbone."""
import argparse
import json
import sys
from pathlib import Path
from string import ascii_uppercase

from version.v8.decision.capture_bison_block_oracle import REVISION
from version.v8.decision.packed_question_layout import Question, pack_questions

TOKENIZER = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
SYSTEM = ("Apply the question to the state. Choose exactly one of the listed options. "
          "Respond with only its uppercase letter, with no explanation or reasoning.")


def text(value):
    if not isinstance(value, str) or not value.strip() or any(
        tag in value for tag in ("<|", "|>", "<bos>", "<eos>", "<state>", "</state>")
    ):
        raise ValueError("expected nonempty plain text without control markers")
    return value


def render(checkpoint, request):
    from scripts.ck_chat import load_hf_tokenizer

    tokenizer = load_hf_tokenizer(checkpoint / "tokenizer.json", expected_sha256=TOKENIZER)

    def encode(value):
        return tokenizer.encode(value, add_special_tokens=False).ids

    if not isinstance(request, dict) or set(request) != {"state", "questions"}:
        raise ValueError("provide state and questions")
    state = text(request["state"])
    items = request["questions"]
    if not isinstance(items, dict) or not items:
        raise ValueError("provide named choice questions")
    prefix = encode(f"<bos><|turn>system\n{SYSTEM}<turn|>\n<|turn>user\n<state>\n{state}\n</state>\n\n")
    branches = []
    for name, spec in items.items():
        if (not isinstance(spec, dict) or set(spec) != {"type", "instructions", "criteria"}
                or spec["type"] != "choice"):
            raise ValueError("expected choice with instructions and criteria")
        options = spec["criteria"]
        if not isinstance(options, dict) or not 2 <= len(options) <= 26:
            raise ValueError("expected 2 to 26 labeled options")
        lines, labels = [], []
        letters = ascii_uppercase[:len(options)]
        for letter, (label, description) in zip(letters, options.items(), strict=True):
            token, = encode(letter)
            lines.append(f"{letter}. {text(label)}: {text(description)}")
            labels.append([label, token])
        body = (f"Question: {text(spec['instructions'])}\n\nOptions:\n" + "\n".join(lines)
                + f"\n\nAnswer with one letter: {', '.join(letters)}.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
        branches.append(dict(name=text(name), tokens=encode(body), options=labels))
    config = json.loads((checkpoint / "config.json").read_text())["text_config"]
    pack_questions(tuple(prefix), tuple(Question(q["name"], tuple(q["tokens"]), tuple(map(tuple, q["options"])))
                                         for q in branches), vocab_size=config["vocab_size"],
                   sliding_window=config["sliding_window"], capacity=512)
    return dict(checkpoint=REVISION, renderer_revision="cke-bison-choice-v1", request=request,
                prefix=prefix, questions=branches)


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key in decision request")
    return dict(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="compile and score, retaining artifacts in OUTPUT")
    mode.add_argument("--repl", action="store_true", help="replace state per line and compile each request")
    mode.add_argument("--serve", type=int, metavar="PORT", help="loopback state scoring with fixed questions")
    args = parser.parse_args()
    request = json.loads(args.input.read_text(), object_pairs_hook=unique)
    if args.serve is not None:
        from tempfile import TemporaryDirectory
        import uvicorn
        from fastapi import HTTPException
        from server.decision.choices import create_app

        if not 1 <= args.serve <= 65535:
            parser.error("port must be in 1..65535")
        render(args.checkpoint, request)
        args.output.mkdir(parents=True)

        def score(state):
            try:
                result = render(args.checkpoint, dict(request, state=state))
            except ValueError as error:
                raise HTTPException(400, "Invalid state or packed capacity exceeded") from error
            with TemporaryDirectory(dir=args.output) as work:
                report = evaluate(args.checkpoint, Path(work) / "run", result)
                return {"checkpoint": report["checkpoint"], "questions": report["questions"]}

        uvicorn.run(create_app(score), host="127.0.0.1", port=args.serve)
    elif args.repl or args.run:
        args.output.mkdir(parents=True)
        if args.repl:
            print("One state per line. Each request rebuilds the graph. :quit to exit.", file=sys.stderr)
        states = sys.stdin if args.repl else [request["state"]]
        for index, state in enumerate(states, 1):
            if args.repl and state.strip() == ":quit":
                return
            try:
                result = render(args.checkpoint, dict(request, state=state.rstrip("\n") if args.repl else state))
            except ValueError as exc:
                if not args.repl:
                    raise
                print(exc, file=sys.stderr)
                continue
            report = evaluate(args.checkpoint, args.output / str(index), result)
            print(json.dumps(report["questions"]), flush=True)
    else:
        result = render(args.checkpoint, request)
        with args.output.open("x") as dest:
            json.dump(result, dest, indent=2)


def evaluate(checkpoint, directory, result):
    from version.v8.decision.run_bison_backbone import run

    directory.mkdir()
    packed = directory / "packed.json"
    packed.write_text(json.dumps(result, indent=2))
    return run(checkpoint, packed, directory / "generated")


if __name__ == "__main__":
    main()
