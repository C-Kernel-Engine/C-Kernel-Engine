#!/usr/bin/env python3
"""Build Capra's Qwen3-VL vision and decoder bundles for a single camera frame."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image

from run_multimodal_bridge_v8 import (
    _apply_encoder_geometry, _compile_generated_model, _qwen3vl_geometry_overrides,
)


SCRIPTS = Path(__file__).resolve().parent


def run(name, *args):
    subprocess.run([sys.executable, str(SCRIPTS / name), *map(str, args)], cwd=SCRIPTS.parents[2], check=True)


def build_vision(stage, frame, vision, size, *, decoder):
    vision.mkdir(exist_ok=True)
    manifest_path = vision / "weights_manifest.json"
    config_path = vision / "config.json"
    run("convert_safetensors_to_bump_v8.py", "--checkpoint", stage, "--arch", "qwen3_vl_vision",
        "--vision-numerics", "native", "--output", vision / "weights.bump",
        "--config-out", config_path, "--manifest-out", manifest_path)
    resized = vision / "geometry.png"
    with Image.open(frame) as source:
        source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR).save(resized)
    manifest = json.loads(manifest_path.read_text())
    config = manifest["config"]
    # The generated decoder already needs the pinned oneDNN backend. Reuse
    # those projection providers while keeping the portable vision RoPE and
    # attention policies selected by the native profile.
    config.update(
        vision_patch_projection_reduction_policy="pytorch_onednn_conv3d_exact",
        vision_projection_reduction_policy="pytorch_onednn_brgemm_exact",
    )
    _apply_encoder_geometry(manifest, config, _qwen3vl_geometry_overrides(config, resized))
    manifest_path.write_text(json.dumps(manifest))
    config_path.write_text(json.dumps(config))
    run("build_ir_v8.py", "--manifest", manifest_path, "--mode", "prefill",
        "--output", vision / "ir1.json", "--layout-output", vision / "layout.json",
        "--lowered-output", vision / "lowered.json", "--call-output", vision / "call.json",
        "--manifest-map-output", vision / "weights_manifest.map")
    generated = vision / "encoder_v8.c"
    run("codegen_v8.py", "--ir", vision / "call.json", "--layout", vision / "layout.json", "--output", generated)
    _compile_generated_model(generated, vision / "libencoder_v8.so", runtime_dependencies=decoder)


def build(checkpoint, frame, output, *, with_history=False):
    from transformers import AutoTokenizer

    checkpoint = checkpoint.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    stage = output / "checkpoint"
    stage.mkdir(exist_ok=True)
    for asset in checkpoint.iterdir():
        if not asset.is_file():
            continue
        target = stage / asset.name
        if target.exists():
            if not target.samefile(asset):
                raise ValueError(f"staged asset already refers to a different file: {target}")
        else:
            target.symlink_to(asset)
    # Capra publishes the vocab and merges rather than a serialized fast
    # tokenizer. Export its local publisher tokenizer for native CKE import.
    tokenizer_file = stage / "tokenizer.json"
    if not tokenizer_file.is_file():
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        pending = stage / "tokenizer-export.json"
        tokenizer.backend_tokenizer.save(str(pending))
        pending.replace(tokenizer_file)
    decoder = output / "decoder"
    context = 1024 if with_history else 512
    run("ck_run_v8.py", "run", stage, "--run", decoder, "--context-len", context,
        "--prefill-chunk-len", context, "--generate-only")

    build_vision(stage, frame, output / "vision", 512, decoder=decoder)
    if with_history:
        build_vision(stage, frame, output / "history-vision", 256, decoder=decoder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "frame", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--with-history", action="store_true")
    args = parser.parse_args()
    if args.checkpoint.resolve().is_relative_to(args.output.resolve() / "checkpoint"):
        parser.error("use the original checkpoint directory for --checkpoint")
    build(args.checkpoint, args.frame, args.output.resolve(), with_history=args.with_history)


if __name__ == "__main__":
    main()
