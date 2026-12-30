"""Bind a checked TZF archive to a declared circuit and launch its generated entry."""

import argparse
import hashlib
from pathlib import Path
import wave

import numpy as np

from version.v8.dsl_compiler.tensor_blocks import expand
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.strict_json_v8 import load_unique_json
from version.v8.scripts.tzf_weights_v8 import load_tzf


def compile_blocks(folder, doc, weights, *, observe=()):
    graph, names, declarations = expand(doc)
    bound = {ident: weights[key] for key, ident in names.items()}
    keep = list(doc["inputs"]) + list(doc["outputs"]) + list(observe)
    return compile_checked_weight_graph(
        folder, graph, bound, declarations, preserve_activations=keep
    )


def read_weights(doc, path):
    with path.open("rb") as stream:
        data = stream.read(128 * 1024**2 + 1)
    if hashlib.sha256(data).hexdigest() != doc["archive_sha256"]:
        raise ValueError("checkpoint digest mismatch")
    _, _, _, weights, pieces = load_tzf(data, dense=doc["dense_weights"])
    for key, n in doc["zero_weights"].items():
        if (
            key in weights
            or doc["tensor_storage"][key] != ["fp32", n]
            or not 0 < n <= 65536
        ):
            raise ValueError("invalid zero initializer")
        weights[key] = np.zeros(n, np.float32)
    return weights, pieces


def read_pcm(path, samples, offset):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("expected 16 kHz mono PCM16")
        if offset < 0 or offset + samples > stream.getnframes():
            raise ValueError("incomplete audio window")
        stream.setpos(offset)
        return (
            np.frombuffer(stream.readframes(samples), "<i2").astype(np.float32) / 32768
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("circuit", "archive", "wav", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--offset", type=int, default=0, help="first sample of the offline window"
    )
    args = p.parse_args()
    doc = load_unique_json(args.circuit)
    weights, pieces = read_weights(doc, args.archive)
    pcm = read_pcm(args.wav, doc["inputs"]["pcm"], args.offset)
    args.folder.mkdir(parents=True, exist_ok=True)
    fn, arena, view, _ = compile_blocks(args.folder, doc, weights)
    view("pcm")[:] = pcm
    if fn(arena, len(arena)):
        raise RuntimeError("generated request rejected input")
    np.savez(args.folder / "outputs.npz", **{key: view(key) for key in doc["outputs"]})
    if "tokens" in doc["outputs"]:
        ids = view("tokens")
        print("".join(pieces[int(i)] for i in ids[ids != 0]).replace("▁", " ").strip())


if __name__ == "__main__":
    main()
