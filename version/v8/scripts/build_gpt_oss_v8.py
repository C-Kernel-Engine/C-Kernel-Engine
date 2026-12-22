"""Build a CPU session from pinned original GPT-OSS shards and tokenizer.json."""

import argparse
import json
import struct
from pathlib import Path
from version.v8.scripts.build_checked_text_v8 import build_entry, byte_alphabet, read
from version.v8.scripts.gpt_oss_v8 import decoder


def packed_views(seq, tensors):
    """Check physical MXFP4 axes before exposing contiguous expert rows."""
    d = seq.d
    result = {}
    if set(tensors) != set(seq.names.values()):
        raise ValueError("checkpoint keys disagree with circuit")
    for key, (shape, dtype) in seq.graph.weights.items():
        name = seq.names[key]
        path, start, size, physical, storage = tensors[name]
        expected = shape
        if dtype == "I8":
            rows, cols = (
                (d["pair_width"], d["width"]) if ".mlp1_" in name else (d["width"], d["dense_width"])
            )
            expected = [d["experts"], rows, cols // 32]
            if name.endswith(".blocks"):
                expected.append(16)
        elif name.endswith((".bias", ".sinks")):
            expected = shape[1:]
        if expected != physical:
            raise ValueError(f"{name} expected {expected}, got {physical}")
        result[name] = path, start, size, shape, storage
    return result


def write_tokens(weights, dest):
    tokenizer = read(weights / "tokenizer.json")
    inverse = byte_alphabet()
    vocab = {t: bytes(inverse[c] for c in name) for name, t in tokenizer["model"]["vocab"].items()}
    if set(vocab) != set(range(199998)):
        raise ValueError("invalid ordinary token ranks")
    vocab.update({t["id"]: t["content"].encode() for t in tokenizer["added_tokens"]})
    with (dest / "tokens.bin").open("wb") as out:
        for i in range(200019):
            piece = vocab[i]
            out.write(struct.pack("<I", len(piece)) + piece)


def build(weights, dest, variant, context):
    seq = decoder(variant, context)
    spec = seq.template["variants"][variant]
    build_entry(
        weights, dest, seq, packed_views, write_tokens, "embedding.weight", "CK_O200K", ["rank_bpe.c"]
    )
    (dest / "harmony.json").write_text(json.dumps(dict(variant=variant, revision=spec["revision"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--variant", choices=["20b", "120b"], default="20b")
    parser.add_argument("--context", type=int, default=512)
    build(**vars(parser.parse_args()))
