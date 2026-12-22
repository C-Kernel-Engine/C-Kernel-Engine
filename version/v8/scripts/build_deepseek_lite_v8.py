"""Build a checked DeepSeek-V2-Lite-Chat session from a pinned local release."""

import argparse
import json
from pathlib import Path

from version.v8.scripts.build_checked_text_v8 import build_entry, read
from version.v8.scripts.build_lfm2_v8 import SOURCES, write_tokens
from version.v8.scripts.deepseek_lite_v8 import decoder


def views(seq, tensors):
    names = set()
    for key, pattern in seq.names.items():
        shape, _ = seq.graph.weights[key]
        if "*" in pattern:
            names.update(pattern.replace("*", str(i)) for i in range(shape[0]))
        else:
            names.add(key)
            if key.endswith("norm.weight"):
                path, start, size, physical, dtype = tensors[key]
                if physical != shape[1:]:
                    raise ValueError(f"invalid norm axes {key}")
                tensors[key] = path, start, size, shape, dtype
    if tensors.keys() != names:
        raise ValueError("checkpoint keys disagree with circuit")
    return tensors


def intervals(pattern):
    """Convert positive scalar classes into sorted, merged intervals for CKE."""
    if pattern.startswith(r"\s?"):
        pattern = pattern[3:]
    if not pattern.startswith("[") or not pattern.endswith("]+"):
        raise ValueError("unsupported split expression")
    text = pattern[1:-2]
    ranges = []
    i = 0
    while i < len(text):
        a = b = ord(text[i])
        i += 1
        if i + 1 < len(text) and text[i] == "-":
            b = ord(text[i + 1])
            i += 2
        if a > b:
            raise ValueError("reversed tokenizer range")
        ranges.append((a, b))
    result = []
    for a, b in sorted(ranges):
        if result and a <= result[-1][1] + 1:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def tokenizer(weights, dest):
    steps = read(weights / "tokenizer.json")["pre_tokenizer"]["pretokenizers"]
    with (dest / "session_ranges.h").open("w") as f:
        for name, index in (("letters", 1), ("symbols", 2), ("scripts", 4)):
            ranges = intervals(steps[index]["pattern"]["Regex"])
            pairs = ",".join("{%d,%d}" % (a, b) for a, b in ranges)
            f.write(f"static const uint32_t {name}[][2]={{{pairs}}};\n")
    write_tokens(weights, dest)


def build(weights, dest, context):
    seq = decoder(context)
    controls = (
        "#define CHAT_BOS 100000\n#define CHAT_END 100001\n#define CHAT_EOS 100001\n"
        '#define CHAT_USER_PREFIX "User: "\n#define CHAT_ASSISTANT_SUFFIX "\\n\\nAssistant:"\n'
    )
    build_entry(
        weights,
        dest,
        seq,
        views,
        tokenizer,
        "model.embed_tokens.weight",
        "CK_ISOLATED_BPE",
        SOURCES,
        controls,
    )
    (dest / "chatml.json").write_text(
        json.dumps(dict(revision=seq.template["revision"], profile="deepseek_v2_lite_chat"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--context", type=int, default=256)
    build(**vars(parser.parse_args()))
