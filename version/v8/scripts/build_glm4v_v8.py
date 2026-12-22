"""Compile the pinned GLM-4.6V-Flash language branch with text-only positions."""

import argparse
import json
from pathlib import Path

from version.v8.scripts.build_checked_text_v8 import build_entry
from version.v8.scripts.build_lfm2_v8 import SOURCES, write_tokens
from version.v8.scripts.glm4v_v8 import decoder


def views(seq, tensors):
    result = {}
    if {key for key in tensors if not key.startswith("model.visual.")} != seq.graph.weights.keys():
        raise ValueError("language checkpoint keys disagree with circuit")
    for key, (shape, dtype) in seq.graph.weights.items():
        path, start, size, physical, storage = tensors[key]
        expected = shape[1:] if key.endswith(("norm.weight", ".bias")) else shape
        if physical != expected or storage != dtype:
            raise ValueError(f"invalid language tensor {key} {physical} {storage}")
        result[key] = path, start, size, shape, storage
    return result


def controls(profile):
    def ids(name):
        return ",".join(str(int(n)) for n in profile[name])

    end, eos, observation = profile["stop"]
    return (
        f"#define CHAT_END {end}\n#define CHAT_EOS {eos}\n#define CHAT_OBSERVATION {observation}\n"
        f"#define CHAT_PREFIX_IDS {ids('prefix')}\n#define CHAT_SUFFIX_IDS {ids('suffix')}\n"
    )


def build(weights, dest, context):
    seq = decoder(context)
    build_entry(weights, dest, seq, views, write_tokens, "model.language_model.embed_tokens.weight",
                "CK_CHATML", SOURCES, controls(seq.template["chat"]))
    (dest / "chatml.json").write_text(
        json.dumps(dict(revision=seq.template["revision"], profile=seq.template["name"]))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--context", type=int, default=256)
    build(**vars(parser.parse_args()))
