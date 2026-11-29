"""Replay a generated Phonon noise-to-latent step on supplied backbone rows."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_lsd_flow import build_flow
from version.v8.tts.run_phonon31m_codec import CHECKPOINT_SHA256, write_pcm16


@contextmanager
def released_bf16_reader(checkpoint):
    asset = checkpoint / "model.safetensors"
    with asset.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("expected the pinned Phonon 31M checkpoint")
        stream.seek(0)
        size, = struct.unpack("<Q", stream.read(8))
        index = json.loads(stream.read(size))

        def read(name):
            entry = index[name]
            start, end = entry["data_offsets"]
            if entry["dtype"] != "BF16" or end - start != 2 * int(np.prod(entry["shape"])):
                raise ValueError(f"unexpected released BF16 weight {name}")
            stream.seek(8 + size + start)
            bits = np.frombuffer(stream.read(end - start), dtype="<u2").astype(np.uint32)
            return (bits << 16).view(np.float32).reshape(entry["shape"])

        yield read


def load_flow_weights(checkpoint, declarations):
    with released_bf16_reader(checkpoint) as read_tensor:
        def read(name):
            return read_tensor("flow_lm.flow_net." + name)

        payloads, split = {}, {}
        for name, (shape, _) in declarations.items():
            direct, _, field = name.rpartition(".")
            stem, _, part = direct.rpartition(".")
            if name.startswith("constant.final_norm."):
                value = np.full(shape, 1 if field == "weight" else 0, dtype=np.float32)
            elif part in ("shift", "scale", "gate"):
                full = f"{stem}.adaLN_modulation.1.{field}"
                if full not in split:
                    split[full] = np.split(read(full), 2 if stem == "final_layer" else 3, axis=0)
                value = split[full][("shift", "scale", "gate").index(part)]
            else:
                value = read(name)
                if name.startswith("time_embed.") and name.endswith(".mlp.0.weight"):
                    cosine, sine = np.split(value, 2, axis=1)
                    value = np.concatenate((sine, cosine), axis=1)
            if list(value.shape) != shape:
                raise ValueError(f"unexpected released flow shape for {name}")
            payloads[name] = np.ascontiguousarray(value)
    return payloads


def validate_inputs(condition, noise):
    if (condition.dtype != np.float32 or noise.dtype != np.float32
            or noise.ndim != 2 or condition.shape != (len(noise), 512) or noise.shape[1] != 32
            or not 1 <= len(noise) <= 64):
        raise ValueError("expected 1–64 FP32 condition and noise rows")


def invoke(run, arena, view, condition, noise, output):
    view("noise")[:] = noise
    view("condition")[:] = condition
    view("start").fill(0)
    view("end").fill(1)
    status = run(arena, len(arena))
    if status != 0:
        raise ValueError(f"generated flow rejected request ({status})")
    return view(output).copy()


def compile_flow(checkpoint, folder, rows):
    graph, config, schema = build_flow(rows)
    weights = load_flow_weights(checkpoint, schema)
    run, arena, view, _ = compile_checked_weight_graph(folder, graph, weights, schema, source_config=config)
    return run, arena, view


def render_latent(checkpoint, folder, condition, noise):
    validate_inputs(condition, noise)
    return invoke(*compile_flow(checkpoint, folder, len(condition)), condition, noise, "output")


def render_waveform(checkpoint, folder, condition, noise):
    from version.v8.tts.build_phonon31m_lsd_flow import build_flow_to_pcm
    from version.v8.tts.run_phonon31m_codec import load_codec_weights, prepare_codec_inputs

    validate_inputs(condition, noise)
    graph, config, flow_schema, codec_schema = build_flow_to_pcm(len(noise))
    flow_weights = load_flow_weights(checkpoint, flow_schema)
    codec_weights, mean = load_codec_weights(checkpoint, codec_schema)
    run, arena, view, _ = compile_checked_weight_graph(
        folder, graph, flow_weights | codec_weights, flow_schema | codec_schema, source_config=config,
    )
    prepare_codec_inputs(view, config, mean)
    return invoke(run, arena, view, condition, noise, "pcm").reshape(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "build-dir", "condition", "noise", "wav"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    condition = np.load(args.condition, allow_pickle=False)
    noise = np.load(args.noise, allow_pickle=False)
    validate_inputs(condition, noise)
    args.build_dir.mkdir(parents=True, exist_ok=False)
    pcm = render_waveform(args.checkpoint, args.build_dir, condition, noise)
    write_pcm16(args.wav, pcm)
    print(f"{pcm.size} samples at 24000 Hz")


if __name__ == "__main__":
    main()
