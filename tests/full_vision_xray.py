"""Independent dense GGUF oracle for full-depth checked image encoders. Test use only."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tests.vision_checkpoint_xray import certify, check_rmsnorm_reductions
from version.v8.scripts.convert_gguf_to_bump_v8 import GGUFReader, read_gguf_directory
from version.v8.scripts.vision_checkpoint_v8 import compile_checkpoint


def reference(path, image, name, folder, view):
    # Share only directory parsing. Read original channel-first weights directly.
    with path.open("rb") as stream:
        reader = GGUFReader(stream)
        if stream.read(4) != b"GGUF" or reader.u32() != 3:
            raise ValueError("expected GGUF v3")
        count = reader.u64()
        meta, tensors, base = read_gguf_directory(reader, reader.u64(), count, None)

    def weight(key):
        t = tensors[key]
        return np.memmap(
            path,
            mode="r",
            offset=base + t.offset,
            shape=t.dims[::-1],
            dtype={0: "<f4", 1: "<f2"}[t.ggml_type],
        ).astype(np.float64)

    cfg = {k[12:]: v for k, v in meta.items() if k.startswith("clip.vision.")}
    hd = name == "clip_hd"
    patch = cfg["patch_size"]
    rows, cols = (n // patch for n in image.shape[:2])
    channels = cfg["embedding_length"]
    heads = cfg["attention.head_count"]
    depth = cfg["block_count"] - int(hd)
    if (patch, channels, heads, cfg["block_count"], cfg["feed_forward_length"]) != (14, 1024, 16, 24, 4096):
        raise ValueError("full checkpoint test requires the 24-block 1024-wide tower")
    dim = channels // heads
    eps = cfg["attention.layer_norm_epsilon"]
    if not hd:
        check_rmsnorm_reductions(folder, view, weight, eps, depth)

    def norm(x, key):
        x = x - x.mean(-1, keepdims=True) if hd else x
        z = x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)
        return z * weight(key + ".weight") + (weight(key + ".bias") if hd else 0)

    def linear(x, key):
        return x @ weight(key + ".weight").T + (weight(key + ".bias") if hd else 0)

    def split(x):
        return x.reshape(-1, heads, dim).transpose(1, 0, 2)

    def join(x):
        return x.transpose(1, 0, 2).reshape(-1, channels)

    def gelu(x):
        return x * (1 + np.vectorize(math.erf)(x / math.sqrt(2))) * 0.5

    pixels = (image.astype(np.float64) / 255 - cfg["image_mean"]) / cfg["image_std"]
    windows = pixels.reshape(rows, patch, cols, patch, 3).transpose(0, 2, 4, 1, 3)
    patches = windows.reshape(rows * cols, -1) @ weight("v.patch_embd.weight").reshape(channels, -1).T
    checkpoints = {
        "pixels" if hd else "normalized": pixels.reshape(-1, 3),
        "patches" if hd else "embedded": patches,
    }
    if hd:
        patches = np.vstack([weight("v.class_embd"), patches]) + weight("v.position_embd.weight")
        checkpoints["position"] = patches
    else:
        freq = meta["clip.rope.freq_base"] ** (-np.arange(0, dim, 2) / dim)
        y, x = np.indices((rows, cols))
        phase = np.hstack([np.outer(y, freq[::2]), np.outer(x, freq[1::2])])
        rot = np.exp(1j * phase)

        def rotate(z):
            pair = (z[..., ::2] + 1j * z[..., 1::2]) * rot
            return np.stack([pair.real, pair.imag], -1).reshape(z.shape)

    state = norm(patches, "v.pre_ln")
    checkpoints["pre"] = state
    for i in range(depth):
        key = f"v.blk.{i}."
        prefix = f"layer{i}" if hd else f"block{i}"
        u = norm(state, key + "ln1")
        q, k, v = [split(linear(u, key + "attn_" + a)) for a in "qkv"]
        if not hd:
            q, k = rotate(q), rotate(k)
            checkpoints[prefix + "_q_rot"] = join(q)
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(dim)
        scores -= scores.max(-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(-1, keepdims=True)
        ctx = join(scores @ v)
        checkpoints[prefix + "_context"] = ctx
        skip = state + linear(ctx, key + "attn_out")
        u = norm(skip, key + "ln2")
        if hd:
            fc = linear(u, key + "ffn_down")
            state = skip + linear(fc / (1 + np.exp(-1.702 * fc)), key + "ffn_up")
        else:
            gate = linear(u, key + "ffn_gate")
            state = skip + linear(gate / (1 + np.exp(-gate)) * linear(u, key + "ffn_up"), key + "ffn_down")
        checkpoints[prefix + "_sum"] = state

    if hd:
        packed = (
            state[1:]
            .reshape(rows // 2, 2, cols // 2, 2, channels)
            .transpose(0, 2, 1, 3, 4)
            .reshape(rows // 2, cols // 2, -1)
        )
        sep = np.broadcast_to(weight("v.sub_gn").reshape(-1), (rows // 2, 1, channels * 4))
        local = np.concatenate([packed, sep], 1).reshape(-1, channels * 4)
        combined = np.vstack([local, weight("v.glb_gn").reshape(-1), local])
        checkpoints["combined"] = combined
        output = linear(gelu(linear(combined, "mm.0")), "mm.2")
    else:
        m = cfg["spatial_merge_size"]
        post = norm(state, "mm.input_norm")
        checkpoints["post"] = post
        packed = post.reshape(rows // m, m, cols // m, m, channels).transpose(0, 2, 4, 1, 3)
        merged = linear(packed.reshape(-1, channels * m * m), "mm.patch_merger")
        out = linear(gelu(linear(merged, "mm.1")), "mm.2")
        checkpoints["projected"] = out
        sep = np.broadcast_to(weight("v.token_embd.img_break"), (rows // m, 1, out.shape[1]))
        output = np.concatenate([out.reshape(rows // m, cols // m, -1), sep], 1).reshape(-1, out.shape[1])[
            :-1
        ]
    checkpoints["output"] = output
    return checkpoints


def run(name, path, folder, isa, seed=1701):
    size = (336, 336) if name == "clip_hd" else (448, 448)
    folder.mkdir(parents=True, exist_ok=False)
    fn, arena, view, loaded = compile_checkpoint(
        name, folder, path, size=None if name == "clip_hd" else size, target_isa=isa
    )
    image = np.random.default_rng(seed).integers(0, 256, (*size, 3), dtype=np.uint8)
    view("input")[:] = image.reshape(-1, 3)
    if fn(arena, len(arena)):
        raise RuntimeError("generated encoder failed")
    expected = reference(path, image, name, folder, view)
    if len(expected) != (52 if name == "clip_hd" else 78):
        raise ValueError("incomplete full-depth coverage")
    from version.v8.scripts.xray_numerical_parity_v8 import sha256_file
    identity = sha256_file(path)
    info = {
        "checkpoint_sha256": identity,
        "rgb_sha256": hashlib.sha256(image).hexdigest(),
        "seed": seed,
        "size": size,
        "isa": isa,
        "circuit": name,
        "checkpoints": len(expected),
    }
    (folder / "fixture.json").write_text(json.dumps(info, indent=2) + "\n")
    certify(
        folder, loaded, view, expected, 0.05, rmse=0.0002, relative=1e-5, mixed=(0.002, 0.0002), source=identity
    )
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["pixtral", "clip_hd"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--isa", default="portable")
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    run(args.name, args.checkpoint, args.folder, args.isa, args.seed)
