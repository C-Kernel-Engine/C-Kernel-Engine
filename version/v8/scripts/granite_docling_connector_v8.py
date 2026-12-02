"""Generate the Granite Docling V2 normalized-tile to projection boundary."""

from version.v8.scripts.sam_attention_circuit_v8 import _op, _projection


def granite_docling_connector_projection_circuit(route, height=32, width=32, channels=768, output_width=1024):
    """Bind one connector route, before positional addition and DeepStack merges."""
    if route not in ("coarse", "fine"):
        raise ValueError("expected coarse or fine connector route")
    factor = 4 if route == "coarse" else 2
    extents = (height, width, channels, output_width)
    if (any(type(n) is not int or not 0 < n <= cap for n, cap in zip(extents, (32, 32, 768, 1024)))
            or height % factor or width % factor):
        raise ValueError("unsupported connector tile geometry")
    rows = (height // factor) * (width // factor)
    packed_width = factor * factor * channels
    elements = height * width * channels
    shapes = {"normalized": [height * width, channels], "packed": [rows, packed_width],
              "projected": [rows, output_width]}
    pack = _op(
        "spatial_window_layout_bf16_checked", "pack_tiles",
        {"input": "external:normalized"}, {"output": "packed"},
        {"IR": height * width, "IC": channels, "OR": rows, "OC": packed_width},
        {"input_elements": elements, "output_elements": elements, "height": height, "width": width,
         "window_h": factor, "window_w": factor, "heads": 1, "channels": channels, "unpack": 0},
    )
    project = _projection("packed", "projected", rows, packed_width, output_width,
                          f"model.vision_model.connector.{route}.projection", bias=False)
    return {
        "version": 3, "name": f"granite_docling_{route}_projection", "family": "bounded_graph",
        "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name, shape in shapes.items()},
        "activation_bindings": {name: name for name in shapes},
        "native_entry": {
            "function": f"ck_granite_docling_{route}_projection",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["tile"],
        "block_types": {"tile": {"sequence": ["header", "body", "footer"], "header": [],
                                 "body": {"type": "dense", "ops": [pack, project]}, "footer": []}},
    }
