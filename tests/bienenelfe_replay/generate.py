"""Greedy decoding with the released tokenizer, optional model chat formatting."""

import argparse
import json
import time
from pathlib import Path
from tokenizers import Tokenizer
from .runtime import Checkpoint, Decoder


def prompt_text(root, prompt):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    cfg = json.loads((root / "tokenizer_config.json").read_text())
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return env.from_string(
        cfg.get("chat_template") or (root / "chat_template.jinja").read_text()
    ).render(
        messages=[dict(role="user", content=prompt)],
        add_generation_prompt=True,
        enable_thinking=False,
        reasoning_effort="none",
        bos_token=cfg.get("bos_token") or "",
        eos_token=cfg["eos_token"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--chat", action="store_true")
    p.add_argument(
        "--svg",
        action="store_true",
        help="Stop at the first complete SVG and check the static document",
    )
    p.add_argument("--tokens", type=int, default=16)
    args = p.parse_args()
    if args.tokens <= 0:
        p.error("positive token count required")
    root = args.checkpoint
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    text = prompt_text(root, args.prompt) if args.chat else args.prompt
    ids = tok.encode(text, add_special_tokens=not args.chat).ids
    if not ids:
        p.error("empty prompt")
    stop = json.loads((root / "generation_config.json").read_text())["eos_token_id"]
    stop = stop if isinstance(stop, list) else [stop]
    decoder = Decoder(Checkpoint(root), args.output, len(ids) + args.tokens)
    print("prompt tokens", len(ids), flush=True)
    start = time.monotonic()
    for i, token in enumerate(ids[:-1]):
        decoder.step(token, False)
        if i % 50 == 0:
            print(i + 1, time.monotonic() - start, flush=True)
    generated = []
    token = ids[-1]
    for i in range(args.tokens):
        token = int(decoder.step(token).argmax())
        if token in stop:
            break
        generated.append(token)
        text = tok.decode(generated)
        (args.output / "response.txt").write_text(text)
        if args.svg and "</svg>" in text:
            break
        if i % 50 == 0:
            print(i + 1, time.monotonic() - start, repr(text[-50:]), flush=True)
    (args.output / "tokens.json").write_text(
        json.dumps(dict(prompt=ids, generated=generated, eos=token in stop))
    )
    if args.svg:
        from .svg import validate_svg

        svg, end, _ = tok.decode(generated).partition("</svg>")
        checked = validate_svg(svg + end)
        (args.output / "infographic.svg").write_text(svg + end)
        (args.output / "svg-report.json").write_text(json.dumps(checked, indent=2))
    print("output tokens", len(generated), "seconds", time.monotonic() - start)


if __name__ == "__main__":
    main()
