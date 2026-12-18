"""Declare a single-crop class-token encoder and local/global HD image projection."""

from version.v8.scripts.vision_checkpoint_v8 import compile_checkpoint, contract, grid_graph


def single_crop(side=336, patch=14, c=1024, heads=16, inner=4096, depth=23, width=3072):
    return grid_graph(contract("clip_hd"), side, side, patch, c, heads, inner, depth, width, 2, 1e-5)


def compile_hd(folder, path, *, target_isa="portable"):
    return compile_checkpoint("clip_hd", folder, path, target_isa=target_isa)


def export_encoder(folder, projector, decoder, target_isa):
    from version.v8.scripts.visual_prefix_v8 import export_visual_prefix

    export_visual_prefix("clip_hd", folder, projector, decoder, target_isa)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("projector", "decoder", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--target-isa", default="portable")
    args = parser.parse_args()
    export_encoder(args.folder, args.projector, args.decoder, args.target_isa)
