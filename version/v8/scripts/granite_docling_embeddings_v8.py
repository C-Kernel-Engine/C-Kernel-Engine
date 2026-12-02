"""Generate Granite Docling V2's fixed-tile patch and position embeddings."""

from version.v8.scripts.sam_attention_circuit_v8 import _op, _projection


def granite_docling_vision_embeddings_circuit(tile=512, patch=16, width=768):
    """Consume one already-normalized BF16 RGB tile stored in HWC order."""
    if (any(type(v) is not int or v <= 0 for v in (tile, patch, width))
            or tile > 512 or patch > 16 or tile % patch or width > 768):
        raise ValueError("unsupported fixed-tile patch geometry")
    rows, k = (tile // patch)**2, 3 * patch**2
    stem = "model.vision_model.embeddings"
    shapes = {"pixels": [tile * tile, 3], "patches": [rows, k],
              "projected": [rows, width], "positioned": [rows, width]}
    pack = _op(
        "spatial_window_layout_bf16_checked", "patchify",
        {"input": "external:pixels"}, {"output": "patches"},
        {"IR": tile * tile, "IC": 3, "OR": rows, "OC": k},
        {"input_elements": 3 * tile * tile, "output_elements": rows * k,
         "height": tile, "width": tile, "window_h": patch, "window_w": patch,
         "heads": 3, "channels": 1, "unpack": 0},
    )
    project = _projection("patches", "projected", rows, k, width, f"{stem}.patch_embedding")
    position = _op(
        "add_bf16_checked", "positioned", {"left": "projected"}, {"out": "positioned"},
        {"N": rows * width}, {"elements": rows * width},
        kernel="add_weight_bf16_checked", right=f"{stem}.position_embedding.weight",
    )
    return {
        "version": 3, "name": "granite_docling_vision_embeddings", "family": "bounded_graph",
        "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name, shape in shapes.items()},
        "activation_bindings": {name: name for name in shapes},
        "native_entry": {
            "function": "ck_granite_docling_vision_embeddings",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["tile"],
        "block_types": {"tile": {"sequence": ["header", "body", "footer"], "header": [],
                                 "body": {"type": "dense", "ops": [pack, project, position]}, "footer": []}},
    }
