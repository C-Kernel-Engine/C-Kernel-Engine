"""Independent Hugging Face CPU oracle for a saved v8 Mochi run."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from diffusers import (
    AutoencoderKLMochi,
    FlowMatchEulerDiscreteScheduler,
    MochiTransformer3DModel,
)
from diffusers.pipelines.mochi.pipeline_mochi import linear_quadratic_schedule
from safetensors.torch import load_file
from transformers import T5Config, T5EncoderModel, T5Tokenizer


def load(model, folder):
    # Assign directly into a meta model to avoid two full FP32 copies.
    state = {}
    for file in sorted(folder.glob("*.safetensors")):
        for name, weight in load_file(file).items():
            if name in state:
                raise ValueError("duplicate tensor " + name)
            if (
                isinstance(model, MochiTransformer3DModel)
                and weight.dtype != torch.float32
            ):
                # Let the OS reclaim inactive layers on a memory-constrained CPU host.
                with tempfile.NamedTemporaryFile() as backing:
                    block = torch.from_file(
                        backing.name,
                        shared=True,
                        size=weight.numel(),
                        dtype=torch.float32,
                    )
                    state[name] = block.view_as(weight).copy_(weight)
            else:
                state[name] = weight.float()
    if isinstance(model, T5EncoderModel):
        state["encoder.embed_tokens.weight"] = state["shared.weight"]
    if isinstance(model, AutoencoderKLMochi):
        # Only the decoder participates in text-to-video inference.
        model.decoder.load_state_dict(
            {k[8:]: v for k, v in state.items() if k.startswith("decoder.")},
            strict=True,
            assign=True,
        )
        return model.eval()
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


@torch.inference_mode()
def reference(root, out):
    args = json.loads((out / "request.json").read_text())
    tokenizer = T5Tokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    with torch.device("meta"):
        encoder = T5EncoderModel(T5Config.from_pretrained(root / "text_encoder"))
    load(encoder, root / "text_encoder")
    contexts = []
    for i, prompt in enumerate(
        [args["prompt"], ""] if args["guidance"] > 1 else [args["prompt"]]
    ):
        ids = tokenizer(prompt, return_tensors="pt")
        yield f"ids{i}", ids.input_ids[0]
        context = encoder(**ids).last_hidden_state
        contexts.append(context)
        yield f"text{i}", context[0]
    del encoder
    gc.collect()
    with torch.device("meta"):
        transformer = MochiTransformer3DModel.from_config(
            json.loads((root / "transformer/config.json").read_text())
        )
    load(transformer, root / "transformer")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(root / "scheduler")
    steps = args["steps"]
    scheduler.set_timesteps(
        steps, sigmas=np.asarray(linear_quadratic_schedule(steps, 0.025))
    )
    shape = ((args["frames"] - 1) // 6 + 1, args["height"] // 8, args["width"] // 8, 12)
    noise = np.random.default_rng(args["seed"]).standard_normal(shape, dtype=np.float32)
    yield "noise", torch.from_numpy(noise)
    x = torch.from_numpy(noise).permute(3, 0, 1, 2)[None]
    for i, t in enumerate(scheduler.timesteps):
        velocity = []
        for context in contexts:
            mask = torch.ones(context.shape[:2], dtype=torch.bool)
            velocity.append(transformer(x, context, t[None], mask).sample)
        v = (
            velocity[0]
            if len(velocity) == 1
            else velocity[1] + args["guidance"] * (velocity[0] - velocity[1])
        )
        x = scheduler.step(v, t, x).prev_sample
        yield f"step{i}", x[0].permute(1, 2, 3, 0)
    del transformer
    gc.collect()
    vae = AutoencoderKLMochi.from_config(
        json.loads((root / "vae/config.json").read_text())
    )
    load(vae, root / "vae")
    z = x * torch.tensor(vae.config.latents_std).view(1, 12, 1, 1, 1) + torch.tensor(
        vae.config.latents_mean
    ).view(1, 12, 1, 1, 1)
    yield "rgb", vae.decode(z).sample[0].permute(1, 2, 3, 0)


def verify(root, out):
    results = {}
    for name, tensor in reference(root, out):
        expected = tensor.cpu().numpy()
        actual = np.load(out / (name + ".npy"))
        if (
            actual.shape != expected.shape
            or not np.isfinite(expected).all()
            or not np.isfinite(actual).all()
        ):
            raise ValueError("invalid values or shape at " + name)
        diff = np.abs(expected - actual)
        limit = 0 if name.startswith("ids") or name == "noise" else 1e-3
        results[name] = {
            "elements": diff.size,
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
            "limit": limit,
            "passed": bool(diff.max() <= limit),
        }
        print(name, results[name], flush=True)
    from PIL import Image, ImageSequence

    args = json.loads((out / "request.json").read_text())
    rgb = np.load(out / "rgb.npy")
    if rgb.shape != (args["frames"], args["height"], args["width"], 3):
        raise ValueError("decoded video dimensions differ from request")
    pixels = np.rint(np.clip(rgb * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)
    with Image.open(out / "clip.png") as clip:
        # PNG writers can coalesce consecutive identical frames.
        i = 0
        for frame in ImageSequence.Iterator(clip):
            count, rem = divmod(frame.info.get("duration", 100), 100)
            if rem or count < 1 or i + count > len(pixels):
                raise ValueError("invalid frame duration")
            for _ in range(int(count)):
                np.testing.assert_array_equal(
                    np.asarray(frame.convert("RGB")), pixels[i]
                )
                i += 1
        if i != len(pixels):
            raise ValueError("truncated animation")
    results["clip"] = {"frames": i, "passed": True}
    (out / "parity.json").write_text(json.dumps(results, indent=2))
    if not all(v["passed"] for v in results.values()):
        raise SystemExit("Mochi reference mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    verify(**vars(parser.parse_args()))
