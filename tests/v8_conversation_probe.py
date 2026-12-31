"""Capture unedited streamed chat replies from one generated model per process."""
import argparse
import hashlib
import json
from pathlib import Path

PROMPTS = (
    "Our team shares a spreadsheet. Two people edited separate copies offline and now both have changes. Explain in three short sentences how to combine their work without losing edits. Use plain English.",
    "They both changed the same price to different amounts. We cannot reach either person today. What should we do with that price for now, and why? Answer in two short sentences.",
)


def collect(lines):
    parts = []
    finishes = []
    for line in lines:
        if not line.startswith("data:"):
            continue
        row = json.loads(line[5:].strip())
        if finishes:
            raise ValueError("data after stream end")
        if row["type"] == "response.output_text.delta":
            parts.append(row["delta"])
        elif row["type"] in {"response.completed", "response.incomplete", "response.failed"}:
            result = row["response"]
            if result.get("error") or result.get("output_text", "".join(parts)) != "".join(parts):
                raise ValueError("invalid streamed response")
            finishes.append(result["status"])
    if len(finishes) != 1:
        raise ValueError("incomplete chat stream")
    return dict(text="".join(parts), chunks=len(parts), finish=finishes[0], usage=result.get("usage"))


def main():
    from tests.v8_native_release_probe import native_worker, responses

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--prompt", action="append", help="One user message per turn")
    args = parser.parse_args()
    capacity = json.loads((args.bundle / "layout_decode.json").read_bytes())["config"]["context_length"]
    template = (args.bundle / "chat_template.jinja").read_bytes()
    history = []
    report = dict(capacity=capacity, limit=args.limit, template_sha256=hashlib.sha256(template).hexdigest(),
                  turns=[])
    with native_worker(args.bundle) as endpoint:
        for prompt in args.prompt or PROMPTS:
            history.append(dict(role="user", content=prompt))
            with responses(endpoint, model="local", input=history, temperature=0,
                           max_output_tokens=args.limit, stream=True) as response:
                turn = collect(line.decode("utf-8") for line in response)
            report["turns"].append(dict(prompt=prompt, **turn))
            args.output.write_text(json.dumps(report, indent=2))
            history.append(dict(role="assistant", content=turn["text"]))


if __name__ == "__main__":
    main()
