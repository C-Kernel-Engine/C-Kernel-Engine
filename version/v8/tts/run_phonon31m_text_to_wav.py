"""Synthesize a bounded English prompt with the released Phonon default voice."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_prompt_ingress import LATENT, PREFIX, VOCAB, WIDTH, feedback, prefix
from version.v8.tts.run_phonon31m_codec import render, write_pcm16
from version.v8.tts.run_phonon31m_lsd_flow import compile_flow, invoke, released_bf16_reader
from version.v8.tts.run_phonon31m_text_backbone import CachedBackbone, compile_backbone, prepare_positions


ASSET_HASHES = {
    "tokenizer.json": "691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936",
    "default-voice.safetensors": "dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a",
}


def asset_path(checkpoint, name):
    path = checkpoint / name
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != ASSET_HASHES[name]:
            raise ValueError(f"expected the pinned Phonon {name}")
    return path


def prepare_prompt(text):
    cleaned = " ".join(text.split())
    if not cleaned or len(cleaned) > 512 or any(not ch.isascii() for ch in cleaned):
        raise ValueError("expected a short ASCII English prompt")
    value = cleaned[0].upper() + cleaned[1:]
    if value[-1].isalnum():
        value += "."
    return value, 3 if len(value.split()) <= 4 else 1


def compile_ingress(folder, graph, config, schema, read):
    weights = {name: read(name)[:shape[0]].copy() for name, (shape, _) in schema.items()}
    folder.mkdir()
    return compile_checked_weight_graph(folder, graph, weights, schema, source_config=config)


def native_run(run, arena, stage):
    status = run(arena, len(arena))
    if status:
        raise RuntimeError(f"generated {stage} rejected the request ({status})")


def synthesize(checkpoint, folder, text, *, seed=42, max_frames=64, cached=False, avx2_conv=False, require_eos=False):
    from safetensors import safe_open
    from tokenizers import Tokenizer

    if type(max_frames) is not int or not 1 <= max_frames <= 64:
        raise ValueError("expected 1–64 allowed audio frames")
    sentence, tail = prepare_prompt(text)
    tokenizer = Tokenizer.from_file(str(asset_path(checkpoint, "tokenizer.json")))
    ids = tokenizer.encode(sentence, add_special_tokens=False).ids
    if not ids or len(ids) > 64 or any(not 0 < token < VOCAB for token in ids):
        raise ValueError("Phonon tokenizer produced unsupported IDs or more than 64 tokens")
    with safe_open(asset_path(checkpoint, "default-voice.safetensors"), framework="numpy") as voice:
        voice_rows = voice.get_tensor("speaker_wavs")[0].T.copy()
    if voice_rows.shape != (125, WIDTH) or voice_rows.dtype != np.float32:
        raise ValueError("unexpected Phonon default voice geometry")
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    with released_bf16_reader(checkpoint) as read:
        prompt = compile_ingress(folder / "prefix", *prefix(len(voice_rows), len(ids)), read)
        latent_input = compile_ingress(folder / "feedback", *feedback(), read)
        bos = read("flow_lm.bos_emb").reshape(1, LATENT)
        speaker = read(PREFIX + "num_speakers.embed.weight")[1:2]
    prun, pa, pv, _ = prompt
    pv("voice")[:] = voice_rows
    pv("ids", np.int32)[:] = ids
    native_run(prun, pa, "prompt ingress")
    lrun, la, lv, _ = latent_input
    lv("speaker")[:] = speaker
    lv("duration").fill(0)
    lv("duration")[:, :64] = 1  # cos(0) and sin(0) for the published duration default.
    rows = len(voice_rows) + len(ids) + max_frames
    backbone = folder / "backbone"
    first = len(voice_rows) + len(ids)
    if cached:
        decoder = CachedBackbone(checkpoint, backbone, rows, pv("output"))
    else:
        backbone.mkdir()
        brun, ba, bv, _ = compile_backbone(checkpoint, backbone, rows)
        prepare_positions(bv, rows)
        bv("input").fill(0)
        bv("input")[:first] = pv("output")
    flow = folder / "flow"
    flow.mkdir()
    step = compile_flow(checkpoint, flow, 1)
    rng = np.random.default_rng(seed)
    compile_seconds = perf_counter() - start
    latent = bos
    latents, eos_scores = [], []
    countdown, stop = None, "budget"
    for index in range(max_frames):
        lv("latent")[:] = latent
        native_run(lrun, la, "latent feedback")
        if cached:
            condition, eos = decoder.step(lv("output"))
        else:
            current = first + index
            bv("input")[current] = lv("output")[0]
            native_run(brun, ba, "Phonon backbone")
            condition, eos = bv("condition")[current:current + 1], float(bv("eos")[current, 0])
        noise = rng.standard_normal((1, LATENT), dtype=np.float32) * np.float32(0.8)
        latent = invoke(*step, condition, noise, "output")
        eos_scores.append(eos)
        latents.append(latent)
        if eos > 4.0 and countdown is None:
            countdown = tail
        if countdown is not None:
            if countdown == 0:
                stop = "eos"
                break
            countdown -= 1
    if require_eos and stop != "eos":
        raise RuntimeError(f"Phonon reached the {max_frames}-frame budget before end of speech")
    values = np.concatenate(latents)
    decode_start = perf_counter()
    pcm = render(checkpoint, folder / "codec", values, avx2_conv=avx2_conv)
    return pcm, values, {"text": sentence, "tokens": ids, "seed": seed, "frames": len(latents), "eos_scores": eos_scores,
                 "stop": stop, "cached": cached, "codec_avx2": avx2_conv, "compile_seconds": compile_seconds,
                 "generation_seconds": decode_start - start - compile_seconds,
                 "codec_seconds": perf_counter() - decode_start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "build-dir", "wav"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument("--cached", action="store_true", help="use generated one-row KV continuation")
    parser.add_argument("--codec-avx2", action="store_true", help="select checked AVX2/FMA convolution")
    parser.add_argument("--require-eos", action="store_true", help="publish only speech completed by the model")
    args = parser.parse_args()
    pcm, _, report = synthesize(args.checkpoint, args.build_dir, args.text, seed=args.seed, max_frames=args.max_frames,
                                cached=args.cached, avx2_conv=args.codec_avx2, require_eos=args.require_eos)
    write_pcm16(args.wav, pcm)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
