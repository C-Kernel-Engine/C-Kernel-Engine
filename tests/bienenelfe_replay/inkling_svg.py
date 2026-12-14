"""Check the final text channel of the generated Inkling 2 Mini replay."""

import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer
from .svg import extract_svg, validate_svg


def final_svg(tokenizer, ids):
    stop = tokenizer.token_to_id("<|content_model_end_sampling|>")
    text = tokenizer.token_to_id("<|content_text|>")
    end = tokenizer.token_to_id("<|end_message|>")
    if not ids or ids[-1] != stop or stop in ids[:-1] or ids.count(text) != 1:
        raise ValueError("incomplete or ambiguous generation")
    content = ids[ids.index(text) + 1 : -1]
    if not content or content[-1] != end or end in content[:-1]:
        raise ValueError("missing final text boundary")
    svg = extract_svg(tokenizer.decode(content[:-1], skip_special_tokens=False))
    validate_svg(svg)
    return svg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if report.get("execution_status") != "PASS":
        raise ValueError("unverified native execution")
    args.output.write_text(
        final_svg(Tokenizer.from_file(str(args.tokenizer)), report["generated_ids"])
    )
