"""Materialize a checked LFM2 family text session from a local pinned checkpoint."""

import argparse
import json
import struct
from pathlib import Path
from version.v8.scripts.build_checked_text_v8 import build_entry, byte_alphabet, read
from version.v8.scripts.lfm2_v8 import decoder


def views(seq, tensors):
    if tensors.keys() != seq.graph.weights.keys():
        raise ValueError("checkpoint keys disagree with circuit")
    result = {}
    for key, (shape, dtype) in seq.graph.weights.items():
        path, start, size, physical, storage = tensors[key]
        if key.endswith(".conv.conv.weight"):
            expected = [seq.d["width"], 1, seq.d["taps"]]
        elif shape[0] == 1 and key.endswith("norm.weight"):
            expected = shape[1:]
        else:
            expected = shape
        if physical != expected or storage != dtype:
            raise ValueError(f"invalid physical axes or storage on {key}")
        result[key] = path, start, size, shape, storage
    return result


def write_tokens(weights, dest):
    data = read(weights / "tokenizer.json")
    vocab = data["model"]["vocab"]
    names = {i: s for s, i in vocab.items()}
    added = {t["id"]: t for t in data["added_tokens"]}
    names.update({i: t["content"] for i, t in added.items()})
    inverse = byte_alphabet()
    with (dest / "tokens.bin").open("wb") as f:

        def word(v):
            f.write(struct.pack("<I", v))

        word(len(names))
        for i in range(len(names)):
            name = names[i]
            raw = name.encode() if i in added else bytes(inverse[c] for c in name)
            for value in (name.encode(), raw):
                word(len(value))
                f.write(value)
            # Control IDs are inserted by the chat formatter only.
            word(0 if i not in added else 2 if added[i]["special"] or i >= len(vocab) else 1)
        merges = data["model"]["merges"]
        word(len(merges))
        for pair in merges:
            a,b = pair.split(" ") if isinstance(pair,str) else pair
            for key in (a, b, a + b):
                word(vocab[key])


SOURCES = ["session_bpe.c", "true_bpe.c", "hash_table.c", "murmurhash3.c", "memory_pool.c", "utf8.c"]


def build(weights, dest, context, model=None):
    seq = decoder(context, model=model)
    build_entry(
        weights,
        dest,
        seq,
        views,
        write_tokens,
        "model.embed_tokens.weight",
        "CK_CHATML",
        SOURCES,
        "#define CHAT_BOS 1\n#define CHAT_EOS 2\n#define CHAT_START 6\n#define CHAT_END 7\n",
    )
    profile = dict(revision=seq.template["revision"])
    if model == "lfm2_350m":
        profile["profile"] = model
    (dest / "chatml.json").write_text(json.dumps(profile))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--model", default="lfm2_5_1_2b")
    build(**vars(parser.parse_args()))
