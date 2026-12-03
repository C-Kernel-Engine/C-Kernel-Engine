"""Package the released English Phonon checkpoint for standalone Linux inference."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open

from version.v8.scripts.compile_checked_bundle_v8 import ROOT, compile_checked_weight_graph
from version.v8.tts.build_phonon31m_prompt_ingress import LATENT, PREFIX, VOCAB, WIDTH, feedback, prefix
from version.v8.tts.build_phonon31m_seanet_waveform import build_from_latents
from version.v8.tts.build_phonon31m_text_backbone import build_decode
from version.v8.tts.run_phonon31m_codec import load_codec_weights, prepare_codec_inputs
from version.v8.tts.run_phonon31m_lsd_flow import compile_flow, released_bf16_reader
from version.v8.tts.run_phonon31m_text_backbone import (
    compile_backbone, load_backbone_weights, position_tables, prepare_positions,
)
from version.v8.tts.run_phonon31m_text_to_wav import asset_path, compile_ingress


def array(kind, name, data):
    flat = np.asarray(data).reshape(-1)
    values = (float(x).hex() + "f" if kind == "float" else str(int(x)) for x in flat)
    return f"static const {kind} {name}[] = {{" + ",".join(values) + "};"


def build(checkpoint, output, *, frames=64, tokens=64, seed=42, avx2=False):
    if not (1 <= frames <= 64 and 1 <= tokens <= 64):
        raise ValueError("frame and text-token capacities must each be in 1..64")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp)/"bundle"
        bundle.mkdir()
        _package(checkpoint, bundle, frames, tokens, seed, avx2)
        bundle.rename(output)


def _package(checkpoint, folder, frames, tokens, seed, avx2):
    with safe_open(asset_path(checkpoint, "default-voice.safetensors"), framework="numpy") as f:
        voice = f.get_tensor("speaker_wavs")[0].T
    if voice.shape != (125, WIDTH) or voice.dtype != np.float32:
        raise ValueError("unexpected default voice")
    prompt_rows = len(voice) + tokens
    capacity = prompt_rows + frames
    header = [f"#define VOICE_ROWS {len(voice)}", f"#define MAX_TOKENS {tokens}",
              f"#define MAX_FRAMES {frames}", f"#define WIDTH {WIDTH}", f"#define LATENT {LATENT}"]
    links = []
    def pack(name, stage):
        directory = folder/name
        fn, arena, view = stage[:3]
        # Most planned activation pages start at zero. Keep those holes in
        # the at-rest file; mmap still sees the entire planned arena.
        raw = np.frombuffer(arena, dtype=np.uint8)
        with (directory/"arena.bin").open("xb") as f:
            f.truncate(len(arena))
            for offset in range(0, len(arena), 65536):
                chunk = raw[offset:offset + 65536]
                if chunk.any():
                    f.seek(offset)
                    f.write(chunk)
        graph = json.loads((directory/"circuit.json").read_text())
        layout = json.loads((directory/"layout.json").read_text())
        key = name.upper()
        header.extend([f"#define {key}_SIZE {len(arena)}u",
                       f"#define RUN_{key} {fn.__name__}",
                       f"extern int {fn.__name__}(uint8_t *, size_t);"])
        offsets = {x["name"]: x["abs_offset"] for x in layout["memory"]["activations"]["buffers"]}
        for port in graph["activation_buffers"]:
            header.append(f"#define {key}_{port.upper()} {offsets[port]}u")
        if name in ("prefill", "decode"):
            for port in (("rotated_k", "v") if name == "prefill" else ("cache_k", "cache_v")):
                header.append(array("size_t", f"{name}_{port}", [offsets[f"l{i}_{port}"] for i in range(6)]))
        lib = "libphonon_" + name + ".so"
        (folder/lib).symlink_to(Path(name)/"generated.so")
        links.append("-l:" + lib)

    with released_bf16_reader(checkpoint) as read:
        stage = compile_ingress(folder/"prefix", *prefix(len(voice), tokens), read)
        stage[2]("voice")[:] = voice
        pack("prefix", stage)
        stage = compile_ingress(folder/"feedback", *feedback(), read)
        stage[2]("speaker")[:] = read(PREFIX + "num_speakers.embed.weight")[1:2]
        stage[2]("duration").fill(0)
        stage[2]("duration")[:, :64] = 1
        pack("feedback", stage)
        header.append(array("float", "bos", read("flow_lm.bos_emb")))
    path = folder/"prefill"
    path.mkdir()
    stage = compile_backbone(checkpoint, path, prompt_rows)
    prepare_positions(stage[2], prompt_rows)
    pack("prefill", stage)
    path = folder/"decode"
    path.mkdir()
    graph, config, schema = build_decode(capacity)
    pack("decode", compile_checked_weight_graph(path, graph, load_backbone_weights(checkpoint, schema),
                                                schema, source_config=config))
    cos, sin = position_tables(capacity)
    header += [array("float", "cosines", cos), array("float", "sines", sin)]
    path = folder/"flow"
    path.mkdir()
    stage = compile_flow(checkpoint, path, 1)
    stage[2]("end").fill(1)
    pack("flow", stage)
    # The seed is a bundle parameter. Supply the same FP32 noise as the Python
    # reference without a runtime dependency on NumPy's Gaussian sampler.
    noise = np.random.default_rng(seed).standard_normal((frames, LATENT), dtype=np.float32)
    header.append(array("float", "noise", noise * np.float32(.8)))
    path = folder/"codec"
    path.mkdir()
    graph, config, schema = build_from_latents(frames, avx2_conv=avx2)
    weights, mean = load_codec_weights(checkpoint, schema)
    stage = compile_checked_weight_graph(path, graph, weights, schema, source_config=config)
    prepare_codec_inputs(stage[2], config, mean)
    pack("codec", stage)

    tokenizer = json.loads(asset_path(checkpoint, "tokenizer.json").read_text())
    vocab = tokenizer["model"]["vocab"]
    if len(vocab) != VOCAB or tokenizer["model"]["type"] != "Unigram":
        raise ValueError("unexpected Phonon tokenizer")
    strings, offsets, scores, types = bytearray(), [], [], []
    for i, (piece, score) in enumerate(vocab):
        offsets.append(len(strings))
        # HF reserves NUL-prefixed pieces. Native C strings must be unique;
        # a control-byte prefix makes these entries unreachable by ASCII text.
        strings.extend(piece.replace("\0", "\x01").encode() + b"\0")
        scores.append(score)
        types.append(2 if i == 0 else 3 if piece.startswith("\0") else
                     6 if piece.startswith("<0x") and len(piece) == 6 else 1)
    header.extend([array("unsigned char", "pieces", list(strings)), array("int32_t", "offsets", offsets),
                   array("float", "scores", scores), array("uint8_t", "types", types)])
    (folder/"bindings.h").write_text("\n".join(header) + "\n")
    tokenizer_sources = ["tokenizer", "tokenizer_spm", "true_bpe", "utf8", "hash_table",
                         "memory_pool", "murmurhash3"]
    subprocess.run(["cc", "-std=gnu11", "-O2", "-Wall", "-Wextra", "-I", str(ROOT/"include"),
                    "-I", str(folder), str(Path(__file__).with_name("phonon31m_speak.c")),
                    *[str(ROOT/"src/tokenizer"/(s + ".c")) for s in tokenizer_sources],
                    str(ROOT/"src/data_structures/tries/trie.c"), "-L", str(folder), "-Wl,-rpath,$ORIGIN", *links, "-lm", "-o", str(folder/"speak")],
                   check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--codec-avx2", action="store_true")
    args = parser.parse_args()
    build(args.checkpoint, args.output, frames=args.max_frames, tokens=args.max_tokens,
          seed=args.seed, avx2=args.codec_avx2)
