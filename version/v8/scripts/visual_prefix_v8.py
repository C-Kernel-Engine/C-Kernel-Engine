"""Bind checked encoder ports to the native decoder visual prefix ABI."""

import json
from pathlib import Path


def validate_decoder(link, config):
    fields = {
        "schema",
        "encoder",
        "entry",
        "image",
        "embeddings",
        "consumer",
        "decoder",
        "width",
        "positions",
        "require_template_marker",
        "boundary",
    }
    if (
        not isinstance(link, dict)
        or set(link) != fields
        or link["schema"] != "cke.visual_prefix.v1"
        or link["consumer"] != "ck_session_v8_generate_visual"
        or link["positions"] not in ("sequential", "grid_2d")
        or type(link["require_template_marker"]) is not bool
        or any(
            not isinstance(link[k], str) or not link[k].isidentifier()
            for k in ("encoder", "entry", "image", "embeddings", "decoder")
        )
        or link["image"] == link["embeddings"]
    ):
        raise ValueError("unsupported visual prefix composition")
    width = config.get("hidden_size")
    if (
        config.get("model_type") != link["decoder"]
        or type(width) is not int
        or width <= 0
        or not (link["width"] == "hidden_size" or type(link["width"]) is int and link["width"] == width)
    ):
        raise ValueError("incompatible visual decoder")
    b = link["boundary"]
    if (
        not isinstance(b, dict)
        or set(b) != {"placeholder", "placeholder_id", "end", "end_id"}
        or not isinstance(b["placeholder"], str)
        or not b["placeholder"]
        or not isinstance(b["end"], str)
        or b["end"] == b["placeholder"]
        or (not b["end"] and b["end_id"] is not None)
    ):
        raise ValueError("invalid visual boundary")
    if link["require_template_marker"]:
        chat = config.get("chat_contract")
        markers = chat.get("template_markers") if isinstance(chat, dict) else None
        if not isinstance(markers, list) or markers.count(b["placeholder"]) != 1:
            raise ValueError("decoder chat contract must declare the HD image placeholder")
    ids = [b["placeholder_id"]] + ([b["end_id"]] if b["end"] else [])
    vocab = config.get("vocab_size")
    if (
        type(vocab) is not int
        or any(type(t) is not int or not 0 <= t < vocab for t in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("invalid visual boundary token IDs")
    return width


def bind_ports(link, config, spec):
    """Resolve the actual entry writer, storage type and consumer dimensions."""
    width = validate_decoder(link, config)
    if [param.get("c_type") for param in spec.get("entry_parameters", [])] != ["uint8_t *", "size_t"]:
        raise ValueError("incompatible visual entry ABI")
    entry = spec["entries"].get(link["entry"])
    source = spec["ports"].get(link["image"])
    target = spec["ports"].get(link["embeddings"])
    if not entry or not source or not target:
        raise ValueError("missing visual entry or port")
    writes = spec["entry_writes"].get(entry, [])
    if target["buffer"] not in writes or source["buffer"] in writes:
        raise ValueError("incompatible visual port ownership")
    props = spec["properties"]
    if (
        type(config.get("max_position_embeddings")) is not int
        or any(type(props.get(k)) is not int or props[k] <= 0 for k in ("width", "height"))
        or props.get("format") != "rgb8"
        or source["shape"] != [props["width"] * props["height"], 3]
        or len(target["shape"]) != 2
        or target["shape"][1] != width
        or not 0 < target["shape"][0] < config["max_position_embeddings"]
    ):
        raise ValueError("incompatible visual geometry")
    for port in (source, target):
        rows, cols = port["shape"]
        if port["dtype"] != "fp32" or port["elements"] != rows * cols or port["bytes"] != rows * cols * 4:
            raise ValueError("incompatible visual port storage")
    position_args(link, props, target["shape"][0], 0)
    return entry, source, target


def position_args(link, properties, rows, before):
    """Map encoder row order to the native linear or M-RoPE session positions."""
    if link["positions"] == "sequential":
        return dict(grid_x=0, grid_y=0, text_position=before + rows)
    x, y = properties.get("grid_x"), properties.get("grid_y")
    if link["positions"] != "grid_2d" or any(type(v) is not int or v <= 0 for v in (x, y)) or x * y != rows:
        raise ValueError("incompatible visual grid")
    return dict(grid_x=x, grid_y=y, text_position=before + max(x, y))


def export_visual_prefix(name, folder, projector, decoder, target_isa, *, size=None, theta=None):
    from version.v8.scripts.compile_checked_bundle_v8 import export_image_arena
    from version.v8.scripts.vision_checkpoint_v8 import compile_checkpoint
    from version.v8.scripts.checked_execution_exports_v8 import load_exports

    if not name.isidentifier():
        raise ValueError("invalid encoder name")
    path = Path(__file__).resolve().parents[1] / "circuits/vision/compositions" / (name + ".json")
    link = json.loads(path.read_text())
    config = json.loads((decoder / "config.json").read_text())
    width = validate_decoder(link, config)
    if link["encoder"] != name:
        raise ValueError("wrong visual prefix encoder")
    _, arena, view, loaded = compile_checkpoint(
        name, folder, projector, size=size, theta=theta, target_isa=target_isa, composition=link
    )
    _, _, target = bind_ports(link, config, load_exports(folder, loaded))
    export_image_arena(folder, decoder, width, arena, view, link["boundary"], output=target["buffer"])
