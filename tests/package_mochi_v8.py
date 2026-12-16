"""Prepare a fixed-shape guided video package. The native host owns all inference."""

import argparse
import gc
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from tests import replay_mochi_v8 as model
from version.v8.scripts import build_mochi_v8 as graphs
from version.v8.scripts.compile_checked_bundle_v8 import ROOT, SharedWeightArena


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(out, name, graph, checkpoint, shared, sources):
    folder = out / name
    symbol = "ck_video_" + name
    graph.graph["native_entry"]["function"] = symbol
    entry = model.Entry(folder, graph, checkpoint, shared)
    identity = json.loads((folder / "build-identity.json").read_text())
    if digest(folder / "generated.so") != identity["library_sha256"]:
        raise ValueError("compiled library changed")
    inputs = identity["identity_inputs"]
    generated = folder / "generated.c"
    if digest(generated) != inputs["generated_source_sha256"]:
        raise ValueError("generated source changed")
    sources.add(generated)
    for filename, expected in inputs["source_sha256"].items():
        source = ROOT / filename
        if digest(source) != expected:
            raise ValueError("provider source changed")
        sources.add(source)
    desc = [
        f'.symbol="{symbol}"',
        f".run={symbol}",
        f".size={len(entry.arena)}ULL",
    ]
    base = np.frombuffer(entry.arena, dtype=np.uint8).ctypes.data
    ports = {k[9:]: k[9:] for k in graph.sizes if k.startswith("external:")}
    ports["output"] = graph.output
    if hasattr(graph, "velocity"):
        ports["velocity"] = graph.velocity
    for field, port in ports.items():
        data = entry.view(port)
        offset = data.ctypes.data - base
        if offset < 0 or offset + data.nbytes > len(entry.arena):
            raise ValueError("invalid binding")
        desc.append(f".{field}={{{offset}ULL,{data.nbytes}ULL}}")
    return "{" + ",\n".join(desc) + "}"


def package(root, out, prompt, frames, height, width, steps, guidance, seed):
    import sentencepiece as sp

    model.validate_checkpoint(root)
    if (
        frames < 1
        or (frames - 1) % 6
        or height % 16
        or width % 16
        or not 1 < guidance <= np.finfo(np.float32).max
    ):
        raise ValueError("expected guided 6n+1 frames, dimensions divisible by 16")
    shape = ((frames - 1) // 6 + 1, height // 8, width // 8)
    graphs.geometry(*shape)
    sigmas = model.schedule(steps)
    ids = model.token_ids(root, prompt)
    out.mkdir(parents=True, exist_ok=False)
    (out / "request.json").write_text(
        json.dumps(
            {
                "prompt": prompt,
                "frames": frames,
                "height": height,
                "width": width,
                "steps": steps,
                "guidance": guidance,
                "seed": seed,
                "compact": True,
                "fast_attention": False,
            },
            indent=2,
        )
    )
    tokenizer = sp.SentencePieceProcessor(
        model_file=str(root / "tokenizer/spiece.model")
    )
    with (out / "vocab.bin").open("xb") as stream:
        for i in range(tokenizer.get_piece_size()):
            token = tokenizer.id_to_piece(i).encode()
            stream.write(struct.pack("=If", len(token), tokenizer.get_score(i)) + token)
    names = []
    sources = set()

    def group(prefix, part, circuits):
        shared = SharedWeightArena(backing_path=out / (prefix + ".bin"))
        checkpoint = model.Checkpoint(root / part)
        try:
            for idx, graph in enumerate(circuits):
                name = prefix + str(idx)
                desc = stage(out, name, graph, checkpoint, shared, sources)
                names.append(f"extern int ck_video_{name}(uint8_t *, size_t);")
                names.append(f"static const Stage {name} = {desc};")
        finally:
            shared.backing.close()
        gc.collect()

    group(
        "text", "text_encoder", [graphs.text_encoder(len(ids)), graphs.text_encoder(1)]
    )
    group(
        "flow",
        "transformer",
        [
            graphs.denoiser(*shape, n, guided=i == 0, compact=True)
            for i, n in enumerate((len(ids), 1))
        ],
    )
    group("decoder", "vae", [graphs.decoder(*shape)])
    freq = model.Checkpoint(root / "transformer").tensor("pos_frequencies", [3, 24, 64])
    vae = json.loads((root / "vae/config.json").read_text())
    constants = {
        "noise": np.random.default_rng(seed).standard_normal(
            (*shape, 12), dtype=np.float32
        ),
        "positions": model.rope(freq, *shape),
        "buckets": model.buckets(len(ids)),
        "mean": vae["latents_mean"],
        "std": vae["latents_std"],
        "times": np.stack([model.time_features(t * 1000) for t in sigmas[:-1]]),
        "deltas": np.diff(sigmas),
        "guidance": [guidance],
    }
    with (out / "constants.bin").open("xb") as stream:
        for name, array in constants.items():
            data = np.asarray(
                array, dtype=np.int32 if name == "buckets" else np.float32
            )
            names.append(
                f"static const Span c_{name} = {{{stream.tell()}ULL,{data.nbytes}ULL}};"
            )
            data.tofile(stream)
    for name in ("vocab", "constants", "text", "flow", "decoder"):
        path = out / (name + ".bin")
        names.append(
            f'static const Asset {name}_file = {{"{path.name}",{path.stat().st_size}ULL,"{digest(path)}"}};'
        )
    names.append(
        f"enum {{ WIDTH={width}, HEIGHT={height}, FRAMES={frames}, STEPS={steps}, TOKENS={len(ids)}, VOCAB={tokenizer.get_piece_size()} }};"
    )
    (out / "bindings.h").write_text("\n".join(names) + "\n")
    compile_host(out, sources)
    check = subprocess.check_output(
        [str(out / "ck-video"), "--tokens", prompt], text=True
    )
    if list(map(int, check.split())) != ids.tolist():
        raise ValueError("native tokenization differs from SentencePiece")


def compile_host(out, generated_sources):
    """Build the host against the compiler-resolved package bindings."""
    sources = [
        ROOT / "src/tokenizer" / (name + ".c")
        for name in (
            "tokenizer",
            "tokenizer_spm",
            "memory_pool",
            "hash_table",
            "murmurhash3",
            "utf8",
        )
    ]
    subprocess.run(
        [
            "cc",
            "-std=gnu11",
            "-O2",
            "-ffp-contract=off",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
            "-pthread",
            *map(str, sorted(generated_sources)),
            "-I",
            str(ROOT / "include"),
            "-I",
            str(out),
            str(ROOT / "version/v8/video/native_video_host.c"),
            *map(str, sources),
            str(ROOT / "src/data_structures/tries/trie.c"),
            "-lcrypto",
            "-ldl",
            "-lz",
            "-lm",
            "-o",
            str(out / "ck-video"),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prompt", required=True)
    for key, value in (
        ("frames", 7),
        ("height", 32),
        ("width", 48),
        ("steps", 4),
        ("seed", 27),
    ):
        parser.add_argument("--" + key, type=int, default=value)
    parser.add_argument("--guidance", type=float, default=4.5)
    package(**vars(parser.parse_args()))
