"""Declare a fixed-resolution RGB patch encoder using checked v8 operations."""

from version.v8.scripts.checked_vision_circuit_v8 import image_graph


def patch_encoder(height, width, patch, channels, heads, inner, layers, output, merge, epsilon):
    """RGB samples are in [0,255]. The output includes separators between image rows."""
    if any(
        type(n) is not int or n <= 0
        for n in (height, width, patch, channels, heads, inner, layers, output, merge)
    ):
        raise ValueError("positive integer geometry required")
    if max(height, width) > 512 or channels > 1024 or max(merge, patch) > 64:
        raise ValueError("resolution exceeds spatial window provider limits")
    if channels % (heads * 4) or height % (patch * merge) or width % (patch * merge):
        raise ValueError("incomplete patch, merge group or rotary head")
    h, w = height // patch, width // patch
    rows, cols = h // merge, w // merge
    stride = (cols + 1) * output
    return image_graph(
        "pixtral", height=height, width=width, patch=patch, merge=merge, channels=channels,
        heads=heads, inner=inner, layers=layers, output_width=output, tokens=h * w,
        epsilon=epsilon, quarter=channels // heads // 4, half=channels // heads // 2,
        line=cols * output, separator=output, stride=stride, padded_elements=rows * stride,
        projected_rows=rows * cols, output_rows=rows * (cols + 1) - 1,
        output_elements=rows * stride - output,
    )


def compile_encoder(folder, path, height, width, *, rope_theta=None, target_isa="portable"):
    """Convert a dense Pixtral projector GGUF and compile the checked native entry."""
    import math
    from version.v8.scripts.convert_gguf_to_bump_v8 import (
        GGUFReader,
        read_gguf_directory,
        validate_gguf_payload,
    )
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph, dense_f32_loader

    with path.open("rb") as stream:
        reader = GGUFReader(stream)
        if stream.read(4) != b"GGUF" or reader.u32() != 3:
            raise ValueError("expected GGUF v3")
        count = reader.u64()
        meta, tensors, base = read_gguf_directory(reader, reader.u64(), count, None)
        validate_gguf_payload(
            tensors, base, meta.get("general.alignment", 32), reader.file_size(), require_known_sizes=True
        )
    if meta.get("clip.projector_type") != "pixtral" or meta.get("clip.use_silu") is not True:
        raise ValueError("expected Pixtral with SiLU")
    cfg = {k[12:]: v for k, v in meta.items() if k.startswith("clip.vision.")}
    if max(height, width) > cfg["image_size"]:
        raise ValueError("image exceeds configured resolution")
    patch, merge = cfg["patch_size"], cfg["spatial_merge_size"]
    channels, heads = cfg["embedding_length"], cfg["attention.head_count"]
    (output,) = tensors["v.token_embd.img_break"].dims
    g = patch_encoder(
        height,
        width,
        patch,
        channels,
        heads,
        cfg["feed_forward_length"],
        cfg["block_count"],
        output,
        merge,
        cfg["attention.layer_norm_epsilon"],
    )
    # The input transform is a fixed three-channel affine projection.
    mean, std = cfg["image_mean"], cfg["image_std"]
    theta = meta.get("clip.rope.freq_base", rope_theta)
    if theta is None:
        raise ValueError("missing rotary base, specify --rope-theta from the vision configuration")
    if rope_theta is not None and rope_theta != theta:
        raise ValueError("rotary base conflicts with the projector metadata")
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(map(math.isfinite, [*mean, *std, theta]))
        or min(std) <= 0
        or theta <= 0
    ):
        raise ValueError("invalid RGB statistics or rotary base")
    constants = {
        "rgb.weight": [[1 / (255 * std[i]) if i == j else 0 for j in range(3)] for i in range(3)],
        "rgb.bias": [-m / s for m, s in zip(mean, std)],
    }
    h, w = height // patch, width // patch
    d = channels // heads
    for i, axis in enumerate("yx"):
        constants[axis + ".positions"] = [divmod(t, w)[i] for t in range(h * w)]
        constants[axis + ".frequencies"] = [theta ** (-j / d) for j in range(i * 2, d, 4)]
    sources = {}
    for name in tensors:
        if name not in g.weights or name in constants:
            raise ValueError(f"unexpected tensor: {name}")
        info = tensors[name]
        shape = tuple(reversed(info.dims))
        if info.ggml_type not in (0, 1):
            raise ValueError(f"{name}: expected F32 or F16")
        expected = tuple(g.weights[name][0])
        tile = {"v.patch_embd.weight": patch, "mm.patch_merger.weight": merge}.get(name)
        source = (channels, 3, patch, patch) if name == "v.patch_embd.weight" else expected
        if shape != source:
            raise ValueError(f"{name}: expected {source}, got {shape}")
        axes = None
        if tile:
            # Store channel-first convolution columns in HWC window order.
            shape = (shape[0], math.prod(shape[1:]) // (tile * tile), tile, tile)
            axes = (0, 2, 3, 1)
        sources[name] = (base + info.offset, ("<f4", "<f2")[info.ggml_type], shape, axes)
    load = dense_f32_loader(path, g.weights, constants, sources)
    folder.mkdir(parents=True, exist_ok=True)
    return compile_checked_weight_graph(folder, g.circuit, None, g.weights, weight_loader=load, target_isa=target_isa)


def export_encoder(folder, projector, decoder, height, width, *, rope_theta=None, target_isa="portable"):
    """Persist a fresh arena for the stdlib session host, with the decoder identity."""
    import json
    from version.v8.scripts.compile_checked_bundle_v8 import export_image_arena

    config = json.loads((decoder / "config.json").read_text())
    if config.get("model_type") != "mistral3":
        raise ValueError("expected a mistral3 decoder")
    _, arena, view, _ = compile_encoder(folder, projector, height, width, rope_theta=rope_theta, target_isa=target_isa)
    export_image_arena(folder, decoder, config["hidden_size"], arena, view, {
        "placeholder": "[IMG]", "end": "[IMG_END]", "placeholder_id": 10, "end_id": 13,
    })


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("projector", "decoder", "folder"):
        parser.add_argument(key, type=Path)
    for key in ("height", "width"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--rope-theta", type=float, help="vision rotary base for exports missing this field")
    parser.add_argument("--target-isa", default="portable")
    args = parser.parse_args()
    export_encoder(args.folder, args.projector, args.decoder, args.height, args.width,
                   rope_theta=args.rope_theta, target_isa=args.target_isa)
