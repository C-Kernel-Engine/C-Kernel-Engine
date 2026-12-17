"""Declare a fixed-resolution RGB patch encoder using checked v8 operations."""

from version.v8.scripts.vision_checkpoint_v8 import compile_checkpoint, contract, grid_graph


def patch_encoder(height, width, patch, channels, heads, inner, layers, output, merge, epsilon):
    """RGB samples are in [0,255]. The output includes separators between image rows."""
    return grid_graph(contract("pixtral"), height, width, patch, channels, heads, inner,
                      layers, output, merge, epsilon)


def compile_encoder(folder, path, height, width, *, rope_theta=None, target_isa="portable"):
    return compile_checkpoint("pixtral", folder, path, size=(height, width),
                              theta=rope_theta, target_isa=target_isa)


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
