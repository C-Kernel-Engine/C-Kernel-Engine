"""Author the base-image Unlimited-OCR bridge; model arithmetic runs in C."""

from version.v8.scripts.sam_attention_circuit_v8 import _op, _projection


def unlimited_ocr_bridge_circuit(height=16, width=16, clip_width=1024, sam_width=1024, embed_dim=1280):
    if any(type(x) is not int or x <= 0 for x in (height,width,clip_width,sam_width,embed_dim)):
        raise ValueError("bridge extents must be positive integers")
    if max(height,width) > 64 or clip_width+sam_width > 4096 or embed_dim > 4096:
        raise ValueError("unsupported bridge extents")
    r, d = height*width, clip_width+sam_width
    out_rows = height*(width+1)+1
    kind = "slice_bf16_checked"
    ops = [
        _op(kind,"drop_clip_class",{"input": "external:clip_with_class"},{"out": "clip"},
            {"S": (r+1)*clip_width, "N": r*clip_width},
            {"input_elements": (r+1)*clip_width, "offset": clip_width, "elements": r*clip_width}),
        _op("concat_features_bf16_checked","join_features",{"left": "clip", "right": "external:sam"},
            {"out": "joined"}, {"R": r, "A": clip_width, "B": sam_width, "C": d},
            {"rows": r, "left_width": clip_width, "right_width": sam_width,
             "left_elements": r*clip_width, "right_elements": r*sam_width,
             "out_width": d, "out_elements": r*d}),
        _projection("joined","projected",r,d,embed_dim,"projector"),
        _op("frame_token_grid_bf16_checked","image_prefix",{"grid": "projected"},{"out": "prefix"},
            {"R": r, "O": out_rows, "D": embed_dim},
            {"height": height, "width": width, "channels": embed_dim,
             "input_elements": r*embed_dim, "output_elements": out_rows*embed_dim},
            newline="image_newline", separator="view_separator"),
    ]
    shapes = {
        "clip_with_class": [r+1,clip_width], "clip": [r,clip_width], "sam": [r,sam_width],
        "joined": [r,d], "projected": [r,embed_dim], "prefix": [out_rows,embed_dim],
    }
    return {
        "version": 3, "name": "unlimited_ocr_bridge", "family": "bounded_graph",
        "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name,shape in shapes.items()},
        "activation_bindings": {name: name for name in shapes},
        "native_entry": {
            "function": "ck_unlimited_ocr_bridge",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {"sequence": ["header", "body", "footer"],
                                  "header": [], "body": {"type": "dense", "ops": ops}, "footer": []}},
    }
