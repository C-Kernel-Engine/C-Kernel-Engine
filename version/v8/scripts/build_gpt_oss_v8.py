"""Build a CPU session from pinned original GPT-OSS shards and tokenizer.json."""

import argparse
import json
import struct
import subprocess
from pathlib import Path

from version.v8.scripts.build_nano_v8 import emit, index, pack
from version.v8.scripts.checked_sequence_v8 import V8, compile_sequence, read
from version.v8.scripts.gpt_oss_v8 import decoder
from version.v8.scripts.validate_generated_entry_v8 import validate_entry, memory_html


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
    visible = [b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174]
    inverse = {chr(b): b for b in visible}
    for i, b in enumerate(b for b in range(256) if b not in visible):
        inverse[chr(256 + i)] = b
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
    folder = dest / "base"
    layout, *_ = compile_sequence(folder, seq)
    report = validate_entry(seq.graph.circuit, folder)
    (folder / "verification.json").write_text(json.dumps(report, indent=2))
    (folder / "verification.html").write_text(memory_html(report))
    spec = seq.template["variants"][variant]
    write_tokens(weights, dest)
    tensors = packed_views(seq, index(weights, spec))
    memory = layout["memory"]
    pack(folder, seq, memory, tensors)
    header = f"#define VOCAB {seq.d['vocab']}\n" + emit(
        folder, seq, memory, embedding_name="embedding.weight"
    )
    (dest / "entries.h").write_text(header)
    link(dest)
    (dest / "harmony.json").write_text(json.dumps(dict(variant=variant, revision=spec["revision"])))


def link(dest):
    root = V8.parents[1]
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wl,--gc-sections",
            "-DCK_O200K",
            "-I",
            dest,
            "-I",
            root / "include",
            root / "src/tokenizer/rank_bpe.c",
            root / "src/runtime/checked_text_session.c",
            root / "src/kernels/topk_kernels.c",
            dest / "base/generated.o",
            "-lm",
            "-o",
            dest / "ck-chat",
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--variant", choices=["20b", "120b"], default="20b")
    parser.add_argument("--context", type=int, default=512)
    build(**vars(parser.parse_args()))
