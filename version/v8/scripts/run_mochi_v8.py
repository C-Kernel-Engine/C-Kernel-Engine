"""Compile and run a Genmo Mochi 1 preview Diffusers directory on CPU."""

import argparse
import gc
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from version.v8.scripts import build_mochi_v8 as circuits
from version.v8.scripts.compile_checked_bundle_v8 import (
    SharedWeightArena,
    compile_checked_weight_graph,
)


def validate_checkpoint(root):
    """Reject a different topology before reserving the weight arenas."""
    required = {
        "text_encoder": {
            "d_model": 4096,
            "d_kv": 64,
            "d_ff": 10240,
            "num_heads": 64,
            "num_layers": 24,
            "feed_forward_proj": "gated-gelu",
            "vocab_size": 32128,
            "relative_attention_num_buckets": 32,
        },
        "transformer": {
            "_class_name": "MochiTransformer3DModel",
            "num_layers": 48,
            "num_attention_heads": 24,
            "attention_head_dim": 128,
            "in_channels": 12,
            "patch_size": 2,
            "text_embed_dim": 4096,
            "pooled_projection_dim": 1536,
            "time_embed_dim": 256,
            "qk_norm": "rms_norm",
            "activation_fn": "swiglu",
        },
        "vae": {
            "_class_name": "AutoencoderKLMochi",
            "temporal_expansions": [1, 2, 3],
            "spatial_expansions": [2, 2, 2],
            "layers_per_block": [3, 3, 4, 6, 3],
            "latent_channels": 12,
            "scaling_factor": 1.0,
        },
        "scheduler": {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "invert_sigmas": True,
            "shift": 1.0,
            "use_dynamic_shifting": False,
            "num_train_timesteps": 1000,
        },
    }
    for part, fields in required.items():
        path = (
            root
            / part
            / ("scheduler_config.json" if part == "scheduler" else "config.json")
        )
        config = json.loads(path.read_text())
        for key, value in fields.items():
            if config.get(key) != value:
                raise ValueError(f"unsupported {part} configuration at {key}")
    if json.loads((root / "model_index.json").read_text()).get(
        "force_zeros_for_empty_prompt", False
    ):
        raise ValueError("masked empty prompts require separate attention handling")


def schedule(steps):
    """Inverted linear-quadratic flow schedule, including the terminal sigma."""
    if type(steps) != int or not 2 <= steps <= 1000:
        raise ValueError("expected 2 to 1000 flow steps")
    split = steps // 2
    i = np.arange(steps, dtype=np.float64)
    fraction = i / split
    curve = np.maximum(i - split, 0) / (steps - split)
    noise = 0.025 * fraction + (1 - 0.025 * steps / split) * curve**2
    return np.append(1 - np.float32(1 - noise), np.float32(1))


def time_features(timestep):
    freq = np.exp(np.arange(128, dtype=np.float32) * (-math.log(10000) / 128))
    phase = np.float32(timestep) * freq
    return np.concatenate([np.cos(phase), np.sin(phase)])


def buckets(length):
    offset = np.arange(length)[None, :] - np.arange(length)[:, None]
    distance = abs(offset)
    large = 8 + np.floor(8 * np.log(np.maximum(8, distance) / 8) / math.log(16))
    return (
        16 * (offset > 0) + np.where(distance < 8, distance, np.minimum(15, large))
    ).astype(np.int32)


def rope(freq, t, h, w):
    h, w = h // 2, w // 2
    scale = 192 / math.sqrt(h * w)

    def centers(size):
        # Match FP32 endpoints and two-sided stepping in the reference.
        # Rounding only at the end perturbs non-square rotary coordinates.
        end = np.float32(size * scale / 2)
        step = np.float32(end * 2 / size)
        i = np.arange(size + 1, dtype=np.float64)
        edges = np.where(
            i < (size + 1) // 2, i * step - end, end - (size - i) * step
        ).astype(np.float32)
        return (edges[1:] + edges[:-1]) / 2

    coords = np.stack(
        np.meshgrid(
            np.arange(t, dtype=np.float32), centers(h), centers(w), indexing="ij"
        ),
        -1,
    )
    angles = coords.reshape(-1, 3) @ freq.reshape(3, -1)
    return np.stack([np.cos(angles), np.sin(angles)], axis=-1)


def token_ids(root, prompt):
    import sentencepiece as sp

    tokenizer = sp.SentencePieceProcessor(
        model_file=str(root / "tokenizer/spiece.model")
    )
    ids = tokenizer.encode(prompt) + [tokenizer.eos_id()]
    if len(ids) > 256 or tokenizer.eos_id() != 1:
        raise ValueError("expected T5 input with at most 256 tokens including EOS")
    return np.array(ids, dtype=np.int32)


class Checkpoint:
    """Read only local safetensors with the expected rank and storage."""

    def __init__(self, folder):
        import ml_dtypes  # noqa: F401 - register NumPy bfloat16
        from safetensors import safe_open

        self.index = {}
        for file in sorted(folder.glob("*.safetensors")):
            shard = safe_open(file, framework="np")
            for name in shard.keys():  # noqa: SIM118 - safe_open is not a mapping
                if name in self.index:
                    raise ValueError("duplicate tensor " + name)
                self.index[name] = shard
        if not self.index:
            raise ValueError("missing safetensors under " + str(folder))

    def tensor(self, key, shape, dtype="F32"):
        if key.startswith(("ones_", "zeros_")):
            return np.full(shape, int(key.startswith("ones_")), np.float32)
        raw = self.index[key].get_slice(key)
        expected = shape
        if key == "patch_embed.proj.weight":
            expected = [3072, 12, 2, 2]
        if key == "decoder.conv_in.weight":
            expected = [768, 12, 1, 1, 1]
        if key.endswith(".conv.weight"):
            expected = [shape[0], shape[0], 3, 3, 3]
        if raw.get_shape() != expected or raw.get_dtype() not in ("BF16", "F32"):
            raise ValueError("incompatible tensor " + key)
        if dtype == "BF16" and raw.get_dtype() != "BF16":
            raise ValueError("compact storage requires original BF16 weights")
        value = self.index[key].get_tensor(key).reshape(shape)
        if dtype == "F32":
            value = value.astype(np.float32, copy=False)
        if key in ("proj_out.weight", "proj_out.bias"):
            # Diffusers emits patch, patch, channel. Depth-to-space reads channel first.
            value = value.reshape(4, 12, *shape[1:]).swapaxes(0, 1).reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError("nonfinite tensor " + key)
        return value.view(np.uint16) if dtype == "BF16" else value


class Entry:
    def __init__(self, folder, circuit, checkpoint, shared):
        self.circuit = circuit
        folder.mkdir()

        def load(name):
            yield checkpoint.tensor(name, *circuit.weights[name])

        fresh = shared.layout is None
        self.run, self.arena, self.view, self.library = compile_checked_weight_graph(
            folder,
            circuit.graph,
            None if fresh else shared.weights,
            circuit.weights,
            source_config=circuit.config(),
            shared_arena=shared,
            weight_loader=load if fresh else None,
            preserve_activations=[circuit.output]
            + ([circuit.velocity] if hasattr(circuit, "velocity") else []),
        )
        print(
            folder.name,
            len(circuit.ops),
            "calls",
            len(self.arena),
            "arena bytes",
            flush=True,
        )

    def __call__(self, **inputs):
        expected = {
            name[9:] for name in self.circuit.sizes if name.startswith("external:")
        }
        if set(inputs) != expected:
            raise ValueError("external input mismatch")
        for name, value in inputs.items():
            dtype = np.int32 if name in self.circuit.int_inputs else np.float32
            arr = np.asarray(value, dtype=dtype).ravel()
            dest = self.view(name, dtype)
            if arr.size != dest.size:
                raise ValueError("wrong length for " + name)
            dest[:] = arr
        status = self.run(self.arena, len(self.arena))
        if status:
            raise RuntimeError(
                f"generated {self.circuit.graph['name']} returned {status}"
            )
        return self.view(self.circuit.output).copy()


def encode(root, out, prompts):
    checkpoint = Checkpoint(root / "text_encoder")
    shared = SharedWeightArena(directory=out)
    rows = []
    for i, prompt in enumerate(prompts):
        ids = token_ids(root, prompt)
        np.save(out / f"ids{i}.npy", ids)
        entry = Entry(
            out / f"t5_{i}", circuits.text_encoder(len(ids)), checkpoint, shared
        )
        rows.append(entry(ids=ids, buckets=buckets(len(ids))).reshape(len(ids), 4096))
        np.save(out / f"text{i}.npy", rows[-1])
    return rows


def sample(
    root, out, initial, rows, steps, guidance, compact=False, fast_attention=False
):
    t, h, w, _ = initial.shape
    ckpt = Checkpoint(root / "transformer")
    angles = rope(ckpt.tensor("pos_frequencies", [3, 24, 64]), t, h, w)
    shared = SharedWeightArena(directory=out)
    branches = [
        Entry(
            out / f"dit_{i}",
            circuits.denoiser(
                t,
                h,
                w,
                len(x),
                guided=i == 0 and len(rows) == 2,
                compact=compact,
                fast_attention=fast_attention,
            ),
            ckpt,
            shared,
        )
        for i, x in enumerate(rows)
    ]
    sigmas = schedule(steps)
    x = initial
    for i, (sigma, next_sigma) in enumerate(itertools.pairwise(sigmas)):
        args = {
            "latent": x,
            "time_features": time_features(sigma * 1000),
            "angles": angles,
            "unit": np.ones(3072, np.float32),
        }
        if len(rows) == 2:
            branch = branches[1]
            branch(text=rows[1], delta=0, **args)
            args.update(
                negative=branch.view(branch.circuit.velocity).copy(), guidance=guidance
            )
        x = branches[0](text=rows[0], delta=next_sigma - sigma, **args).reshape(
            initial.shape
        )
        np.save(out / f"step{i}.npy", x)
        print("flow step", i + 1, flush=True)
    return x


def decode(root, out, x):
    t, h, w, _ = x.shape
    config = json.loads((root / "vae/config.json").read_text())
    entry = Entry(
        out / "decoder",
        circuits.decoder(t, h, w),
        Checkpoint(root / "vae"),
        SharedWeightArena(directory=out),
    )
    if config["scaling_factor"] != 1:
        raise ValueError("unexpected latent scale")
    result = entry(latent=x, mean=config["latents_mean"], std=config["latents_std"])
    return result.reshape((t - 1) * 6 + 1, h * 8, w * 8, 3)


def generate(
    root,
    out,
    prompt,
    frames=7,
    height=16,
    width=16,
    steps=2,
    guidance=1.0,
    seed=0,
    compact=False,
    fast_attention=False,
):
    from PIL import Image

    if not os.environ.get("CK_BLAS_LIBRARY"):
        raise ValueError("set CK_BLAS_LIBRARY to an LP64 CBLAS library")
    if (
        frames < 1
        or (frames - 1) % 6
        or height % 16
        or width % 16
        or not math.isfinite(guidance)
        or guidance < 1
    ):
        raise ValueError(
            "expected 6n+1 frames, multiples of 16 pixels and guidance >= 1"
        )
    shape = ((frames - 1) // 6 + 1, height // 8, width // 8)
    circuits.geometry(*shape)
    schedule(steps)
    validate_checkpoint(root)
    out.mkdir(parents=True, exist_ok=False)
    params = {
        "prompt": prompt,
        "frames": frames,
        "height": height,
        "width": width,
        "steps": steps,
        "guidance": guidance,
        "seed": seed,
        "compact": compact,
        "fast_attention": fast_attention,
    }
    (out / "request.json").write_text(json.dumps(params, indent=2))
    start = time.monotonic()
    text = encode(root, out, [prompt, ""] if guidance > 1 else [prompt])
    gc.collect()
    encoded = time.monotonic()
    noise = np.random.default_rng(seed).standard_normal((*shape, 12), dtype=np.float32)
    np.save(out / "noise.npy", noise)
    latent = sample(root, out, noise, text, steps, guidance, compact, fast_attention)
    gc.collect()
    sampled = time.monotonic()
    rgb = decode(root, out, latent)
    np.save(out / "rgb.npy", rgb)
    images = [
        Image.fromarray(frame)
        for frame in np.rint(np.clip(rgb * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)
    ]
    images[0].save(
        out / "clip.png", save_all=True, append_images=images[1:], duration=100, loop=0
    )
    finished = time.monotonic()
    timings = {
        "text": encoded - start,
        "flow": sampled - encoded,
        "decoder_and_output": finished - sampled,
        "total": finished - start,
    }
    (out / "seconds.json").write_text(json.dumps(timings, indent=2))
    print(out / "clip.png", len(images), "frames", timings["total"], "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prompt", required=True)
    for name, default in [
        ("frames", 7),
        ("height", 16),
        ("width", 16),
        ("steps", 2),
        ("seed", 0),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--fast-attention", action="store_true")
    generate(**vars(parser.parse_args()))
