"""Declare a single-crop class-token encoder and local/global HD image projection."""

from version.v8.scripts.checked_vision_circuit_v8 import image_graph


def single_crop(side=336, patch=14, c=1024, heads=16, inner=4096, depth=23, width=3072):
    if not all(type(n) is int and n > 0 for n in (side, patch, c, heads, inner, depth, width)):
        raise ValueError("invalid grid dimensions")
    if side % (2 * patch) or c % heads or side > 512 or c > 1024 or patch > 64:
        raise ValueError("unsupported patch geometry")
    grid = side // patch
    tokens = grid**2 + 1
    rows, group = grid // 2, 4 * c
    local = rows * (rows + 1)
    total = 2 * local + 1
    return image_graph(
        "clip_hd", height=side, width=side, patch=patch, merge=2, channels=c, heads=heads,
        inner=inner, layers=depth, output_width=width, tokens=tokens, patch_elements=grid**2 * c,
        norm_scratch=tokens * (c + 2), line=rows * group, stride=(rows + 1) * group,
        separator=group, local_elements=local * group, global_elements=(local + 1) * group,
        global_rows=local + 1, combined_elements=total * group, projected_rows=total, output_rows=total,
    )


def compile_hd(folder, path, *, target_isa="portable"):
    """Load the class-token HD GGUF layout with two learned separators."""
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
        n = reader.u64()
        meta, tensors, base = read_gguf_directory(reader, reader.u64(), n, None)
        validate_gguf_payload(
            tensors, base, meta.get("general.alignment", 32), reader.file_size(), require_known_sizes=True
        )
        expected = {
            "image_size": 336,
            "patch_size": 14,
            "embedding_length": 1024,
            "block_count": 24,
            "feed_forward_length": 4096,
            "attention.head_count": 16,
        }
        if (
            meta.get("clip.projector_type") != "mlp"
            or meta.get("clip.use_gelu") is not False
            or any(meta.get("clip.vision." + k) != v for k, v in expected.items())
            or not math.isclose(meta["clip.vision.attention.layer_norm_epsilon"], 1e-5, rel_tol=1e-6)
        ):
            raise ValueError("unsupported class-token encoder geometry")
        for i in range(23):
            for norm, alt in (("ln1", "attn_norm"), ("ln2", "ffn_norm")):
                for suffix in ("weight", "bias"):
                    name = f"v.blk.{i}.{alt}.{suffix}"
                    if name not in tensors:
                        continue
                    parts = []
                    for item in (tensors[name], tensors[f"v.blk.{i}.{norm}.{suffix}"]):
                        if item.dims != (1024,) or item.ggml_type != 0:
                            raise ValueError(f"invalid norm alias {name}")
                        stream.seek(base + item.offset)
                        parts.append(stream.read(4096))
                    if parts[0] != parts[1]:
                        raise ValueError(f"conflicting norm alias {name}")

    mean, std = (meta["clip.vision.image_" + field] for field in ("mean", "std"))
    if len(mean) != 3 or len(std) != 3 or min(std) <= 0 or not all(map(math.isfinite, [*mean, *std])):
        raise ValueError("invalid RGB statistics")
    constants = {
        "rgb.weight": [[1 / (255 * std[i]) if i == j else 0 for j in range(3)] for i in range(3)],
        "rgb.bias": [-a / b for a, b in zip(mean, std)],
        "quick_gelu.scale": [1.702] * 4096,
    }
    g = single_crop()
    sources = {}
    for name, (shape, _) in g.weights.items():
        if name in constants:
            continue
        info = tensors[name]
        source = tuple(reversed(info.dims))
        axes = None
        required = {
            "v.patch_embd.weight": (1024, 3, 14, 14),
            "v.position_embd.weight": (577, 1024),
            "v.sub_gn": (1, 1, 1, 4096),
            "v.glb_gn": (1, 1, 4096),
        }.get(name, tuple(shape))
        if len(shape) == 4:
            panels, halves, inputs, lanes = shape
            required = (panels * halves * lanes, inputs)
        if info.ggml_type not in (0, 1) or source != required:
            raise ValueError(f"invalid encoder tensor {name}")
        if name == "v.patch_embd.weight":
            axes = (0, 2, 3, 1)
        elif len(shape) == 4:
            source = (panels, halves, lanes, inputs)
            axes = (0, 1, 3, 2)
        elif source != tuple(shape):
            axes = tuple(range(len(source)))
        sources[name] = (base + info.offset, ("<f4", "<f2")[info.ggml_type], source, axes)
    folder.mkdir(parents=True, exist_ok=True)
    return compile_checked_weight_graph(
        folder,
        g.circuit,
        None,
        g.weights,
        weight_loader=dense_f32_loader(path, g.weights, constants, sources),
        target_isa=target_isa,
    )


def export_encoder(folder, projector, decoder, target_isa):
    import json
    from version.v8.scripts.compile_checked_bundle_v8 import export_image_arena

    cfg = json.loads((decoder / "config.json").read_text())
    if cfg.get("model_type") != "phi3" or cfg.get("hidden_size") != 3072:
        raise ValueError("expected the 3072-channel HD decoder")
    placeholder = "<|placeholder1|>"
    chat = cfg.get("chat_contract")
    markers = chat.get("template_markers") if isinstance(chat, dict) else None
    if not isinstance(markers, list) or markers.count(placeholder) != 1:
        raise ValueError("decoder chat contract must declare the HD image placeholder")
    _, arena, view, _ = compile_hd(folder, projector, target_isa=target_isa)
    export_image_arena(
        folder,
        decoder,
        3072,
        arena,
        view,
        {"placeholder": placeholder, "placeholder_id": 32002, "end": "", "end_id": None},
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("projector", "decoder", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--target-isa", default="portable")
    args = parser.parse_args()
    export_encoder(args.folder, args.projector, args.decoder, args.target_isa)
