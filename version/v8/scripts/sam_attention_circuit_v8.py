"""Author a checked SAM attention graph from post-normalization inputs."""


def sam_attention_circuit(height, width, window_h, window_w, heads, channels):
    values = (height, width, window_h, window_w, heads, channels)
    if any(type(n) is not int or n < 1 for n in values):
        raise ValueError("attention geometry must be positive integer extents")
    if max(values[:4]) > 64 or heads > 32 or channels > 128 or heads * channels > 1024:
        raise ValueError("unsupported attention geometry")
    windows = ((height + window_h - 1) // window_h) * ((width + window_w - 1) // window_w)
    tokens, planes = window_h * window_w, windows * heads
    if planes > 384 or planes * tokens > 64 * 64 * 64:
        raise ValueError("unsupported attention plane extent")
    width_model = heads * channels
    raster, padded, rows = height * width, windows * tokens, planes * tokens
    axes = window_h + window_w
    shapes = {
        "normalized": [raster, width_model], "padded": [padded, width_model],
        "qkv": [padded, 3 * width_model], "query": [rows, channels],
        "key": [rows, channels], "value": [rows, channels], "terms": [rows, axes],
        "window_result": [rows, channels], "raster_result": [raster, width_model],
        "output": [raster, width_model],
    }

    def op(kind, name, inputs, outputs, dims, constants, **weights):
        result = {
            "id": name, "op": kind, "kernel": kind, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": outputs},
            "params": {**dims, "call_constants": constants},
        }
        if weights:
            result["weight_refs"] = weights
        return result

    def layout(src, dst, nh, inverse=False):
        out_shape = shapes[dst]
        in_shape = shapes[src.removeprefix("external:")]
        return op("spatial_window_layout_bf16_checked", dst, {"input": src}, {"output": dst},
                  dict(zip(("IR", "IC", "OR", "OC"), in_shape + out_shape)),
                  {"input_elements": in_shape[0] * in_shape[1],
                   "output_elements": out_shape[0] * out_shape[1],
                   "height": height, "width": width, "window_h": window_h,
                   "window_w": window_w, "heads": nh, "channels": width_model // nh,
                   "unpack": int(inverse)})

    def projection(src, dst, name):
        m, k = shapes[src]
        _, n = shapes[dst]
        return op("linear_rows_bias_bf16_checked", dst, {"input": src}, {"output": dst},
                  {"M": m, "K": k, "N": n},
                  {"rows": m, "input_width": k, "output_width": n, "input_elements": m*k,
                   "weight_elements": n*k, "bias_elements": n, "output_elements": m*n,
                   "staged_elements": m*n}, weight=name+".weight", bias=name+".bias")

    plane_dims = {"planes": planes, "height": window_h, "width": window_w, "channels": channels}
    term_dims = {"R": rows, "D": channels, "A": axes}
    qkv = {name: name for name in ("query", "key", "value")}
    ops = [
        layout("external:normalized", "padded", 1),
        projection("padded", "qkv", "qkv"),
        op("window_qkv_split_bf16_checked", "split", {"packed": "qkv"}, qkv,
           {"M": padded, "K": 3*width_model, "R": rows, "D": channels},
           {"packed_elements": 3*rows*channels, "plane_elements": rows*channels,
            "windows": windows, "tokens": tokens, "heads": heads, "channels": channels}),
        op("relative_position_terms_bf16_checked", "position_terms", {"query": "query"}, {"terms": "terms"},
           {**term_dims, "RH": 2*window_h-1, "RW": 2*window_w-1},
           {**plane_dims, "query_elements": rows*channels, "height_elements": (2*window_h-1)*channels,
            "width_elements": (2*window_w-1)*channels, "term_elements": rows*axes},
           height_table="rel.h", width_table="rel.w"),
        op("attention_spatial_terms_bf16_checked", "attend", {**qkv, "terms": "terms"},
           {"output": "window_result"}, {**term_dims, "T": tokens},
           {**plane_dims, "qkv_elements": rows*channels, "term_elements": rows*axes,
            "score_elements": tokens}),
        layout("window_result", "raster_result", heads, inverse=True),
        projection("raster_result", "output", "proj"),
    ]
    return {
        "version": 3, "name": "sam_attention", "family": "bounded_graph",
        "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name, shape in shapes.items()},
        "activation_bindings": {name: name for name in shapes},
        "native_entry": {
            "function": "ck_sam_attention",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {"sequence": ["header", "body", "footer"],
                                  "header": [], "body": {"type": "dense", "ops": ops}, "footer": []}},
    }
