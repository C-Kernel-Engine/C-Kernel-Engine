"""Write 24 kHz mono PCM from normalized Phonon latent rows with a fresh codec state."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import wave

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_seanet_waveform import build_from_latents


CHECKPOINT_SHA256 = "8a04cf833cfe69b67c2ec968b2d31244655b9accc84ade9c0ebcc176f2074607"


def load_codec_weights(checkpoint, declarations):
    from safetensors import safe_open

    asset = checkpoint / "model.safetensors"
    with asset.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("expected the pinned Phonon 31M checkpoint")
        file.seek(0)
        header_bytes, = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(header_bytes))

        def widen(name):
            spec = header[name]
            start, end = spec["data_offsets"]
            if spec["dtype"] != "BF16" or spec["shape"] != [32] or end - start != 64:
                raise ValueError(f"unexpected latent-statistic tensor {name}")
            file.seek(8 + header_bytes + start)
            bits = np.frombuffer(file.read(64), dtype="<u2").astype(np.uint32)
            return (bits << 16).view(np.float32)

        mean, std = (widen("flow_lm.emb_" + name) for name in ("mean", "std"))

    weights = {}
    with safe_open(asset, framework="numpy") as file:
        for name in declarations:
            prefix, _, tail = name.rpartition("self_attn.")
            part = tail.removesuffix(".weight")
            if name == "latent_std":
                value = std
            elif name == "upsample.weight":
                value = file.get_tensor("mimi.upsample.convtr.convtr.weight")
            elif name == "upsample.zero_bias":
                value = np.zeros(512, dtype=np.float32)
            elif name == "mimi_output_projection.weight":
                value = file.get_tensor("mimi.quantizer.output_proj.weight")[:, :, 0]
            elif part in ("q", "k", "v"):
                value = np.split(file.get_tensor(prefix + "self_attn.in_proj.weight"), 3)[
                    ("q", "k", "v").index(part)]
            else:
                value = file.get_tensor(name)
            weights[name] = np.ascontiguousarray(value)
    return weights, mean


def prepare_codec_inputs(view, config, mean):
    rows, dim = config["context_length"], config["head_dim"]
    phase = np.arange(rows, dtype=np.float32)[:, None] * (
        10000.0 ** (-np.arange(0, dim, 2, dtype=np.float32) / dim)
    )
    ends = np.arange(1, rows + 1, dtype=np.int32)
    view("ranges", np.int32)[:] = np.column_stack((np.maximum(ends - 250, 0), ends, ends, ends))
    view("cosine")[:] = np.cos(phase)
    view("sine")[:] = np.sin(phase)
    view("latent_mean")[:] = mean


def render(checkpoint, build_dir, latents, *, avx2_conv=False):
    if latents.dtype != np.float32 or latents.ndim != 2 or latents.shape[1] != 32:
        raise ValueError("expected an FP32 [frames, 32] latent array")
    graph, config, declarations = build_from_latents(len(latents), avx2_conv=avx2_conv)
    weights, mean = load_codec_weights(checkpoint, declarations)
    build_dir.mkdir(parents=True, exist_ok=True)
    run, arena, view, _ = compile_checked_weight_graph(
        build_dir, graph, weights, declarations, source_config=config,
    )
    prepare_codec_inputs(view, config, mean)
    view("latents")[:] = latents
    status = run(arena, len(arena))
    if status:
        raise RuntimeError(f"generated Phonon codec rejected the request ({status})")
    return view("pcm").reshape(-1).copy()


def write_pcm16(destination, pcm):
    with destination.open("xb") as output, wave.open(output, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(np.rint(np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "build-dir", "latents", "wav"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--codec-avx2", action="store_true", help="select checked AVX2/FMA convolution")
    args = parser.parse_args()
    pcm = render(args.checkpoint, args.build_dir, np.load(args.latents, allow_pickle=False),
                 avx2_conv=args.codec_avx2)
    write_pcm16(args.wav, pcm)
    print(f"{pcm.size} samples at 24000 Hz")


if __name__ == "__main__":
    main()
