"""Author checked SAM attention and transformer block graphs."""

_BLOCK_FP32_BUFFERS = frozenset(("norm1_in", "norm1_out", "norm2_in", "norm2_out", "gelu_in", "gelu_out"))


def sam_activation_dtypes(graph):
    """Return the activation storage policy for the source manifest, not the circuit."""
    return {name: "u8" if name == "rgb" else "fp32" if name.rsplit("__", 1)[-1] in _BLOCK_FP32_BUFFERS else "bf16"
            for name in graph["activation_buffers"]}

def _op(kind, name, inputs, outputs, dims, constants, *, kernel=None, **weights):
    result = {
        "id": name, "op": kind, "kernel": kernel or kind, "returns_status": True,
        "graph_slots": {"inputs": inputs, "outputs": outputs},
        "params": {**dims, "call_constants": constants},
    }
    if weights:
        result["weight_refs"] = weights
    return result


def _projection(src, dst, m, k, n, name):
    return _op("linear_rows_bias_bf16_checked", dst, {"input": src}, {"output": dst},
               {"M": m, "K": k, "N": n},
               {"rows": m, "input_width": k, "output_width": n, "input_elements": m*k,
                "weight_elements": n*k, "bias_elements": n, "output_elements": m*n,
                "staged_elements": m*n}, weight=name+".weight", bias=name+".bias")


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

    def layout(src, dst, nh, inverse=False):
        out_shape = shapes[dst]
        in_shape = shapes[src.removeprefix("external:")]
        return _op("spatial_window_layout_bf16_checked", dst, {"input": src}, {"output": dst},
                  dict(zip(("IR", "IC", "OR", "OC"), in_shape + out_shape)),
                  {"input_elements": in_shape[0] * in_shape[1],
                   "output_elements": out_shape[0] * out_shape[1],
                   "height": height, "width": width, "window_h": window_h,
                   "window_w": window_w, "heads": nh, "channels": width_model // nh,
                   "unpack": int(inverse)})

    plane_dims = {"planes": planes, "height": window_h, "width": window_w, "channels": channels}
    term_dims = {"R": rows, "D": channels, "A": axes}
    qkv = {name: name for name in ("query", "key", "value")}
    ops = [
        layout("external:normalized", "padded", 1),
        _projection("padded", "qkv", padded, width_model, 3*width_model, "qkv"),
        _op("window_qkv_split_bf16_checked", "split", {"packed": "qkv"}, qkv,
           {"M": padded, "K": 3*width_model, "R": rows, "D": channels},
           {"packed_elements": 3*rows*channels, "plane_elements": rows*channels,
            "windows": windows, "tokens": tokens, "heads": heads, "channels": channels}),
        _op("relative_position_terms_bf16_checked", "position_terms", {"query": "query"}, {"terms": "terms"},
           {**term_dims, "RH": 2*window_h-1, "RW": 2*window_w-1},
           {**plane_dims, "query_elements": rows*channels, "height_elements": (2*window_h-1)*channels,
            "width_elements": (2*window_w-1)*channels, "term_elements": rows*axes},
           height_table="rel.h", width_table="rel.w"),
        _op("attention_spatial_terms_bf16_checked", "attend", {**qkv, "terms": "terms"},
           {"output": "window_result"}, {**term_dims, "T": tokens},
           {**plane_dims, "qkv_elements": rows*channels, "term_elements": rows*axes,
            "score_elements": tokens}),
        layout("window_result", "raster_result", heads, inverse=True),
        _projection("raster_result", "output", raster, width_model, width_model, "proj"),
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


def sam_block_circuit(height, width, window_h, window_w, heads, channels, inner):
    if type(inner) is not int or not 1 <= inner <= 4096:
        raise ValueError("unsupported MLP width")
    graph = sam_attention_circuit(height, width, window_h, window_w, heads, channels)
    graph["name"] = "sam_block"
    graph["native_entry"]["function"] = "ck_sam_block"
    m, d = height * width, heads * channels
    row_shape = [m, d]
    for name in ("hidden", "post_attn", "norm2", "mlp_down", "block_output"):
        graph["activation_buffers"][name] = {"shape": row_shape}
    for name in ("mlp_up", "activated"):
        graph["activation_buffers"][name] = {"shape": [m, inner]}
    for name, extent in (("norm1_in", d), ("norm1_out", d), ("norm2_in", d), ("norm2_out", d),
                         ("gelu_in", inner), ("gelu_out", inner)):
        graph["activation_buffers"][name] = {"shape": [m, extent]}
    graph["activation_bindings"] = {name: name for name in graph["activation_buffers"]}

    def cast(src, dst, extent, widen):
        op = "widen_bf16_checked" if widen else "narrow_f32_bf16_checked"
        return _op(op, dst, {"input": src}, {"out": dst}, {"N": m*extent}, {"elements": m*extent})

    def norm(src, dst, name):
        return [
            cast(src, name+"_in", d, True),
            _op("layernorm_rows_param_checked", name+"_out", {"input": name+"_in"}, {"output": name+"_out"},
                {"M": m, "C": d, "Q": m*(d+2), "epsilon": 1e-6},
                {"norm_input_elements": m*d, "norm_input_stride": d, "norm_gamma_elements": d,
                 "norm_beta_elements": d, "norm_output_elements": m*d, "norm_output_stride": d,
                 "norm_scratch_elements": m*(d+2), "norm_rows": m, "norm_channels": d},
                kernel="layernorm_rows_checked_param_epsilon_f32", gamma=name+".weight", beta=name+".bias"),
            cast(name+"_out", dst, d, False),
        ]

    def add(left, right, dst):
        return _op("add_bf16_checked", dst, {"left": left, "right": right}, {"out": dst},
                   {"N": m*d}, {"elements": m*d})

    ops = graph["block_types"]["block"]["body"]["ops"]
    ops[0]["graph_slots"]["inputs"]["input"] = "normalized"
    graph["block_types"]["block"]["body"]["ops"] = [
        *norm("external:hidden", "normalized", "norm1"), *ops,
        add("external:hidden", "output", "post_attn"),
        *norm("post_attn", "norm2", "norm2"),
        _projection("norm2", "mlp_up", m, d, inner, "mlp_up"),
        cast("mlp_up", "gelu_in", inner, True),
        _op("gelu", "gelu_out", {"input": "gelu_in"}, {"output": "gelu_out"},
            {"M": m, "C": inner, "Q": m*inner},
            {"gelu_input_elements": m*inner, "gelu_input_stride": inner,
             "gelu_output_elements": m*inner, "gelu_output_stride": inner,
             "gelu_scratch_elements": m*inner, "gelu_rows": m, "gelu_channels": inner},
            kernel="gelu_rows_erf_checked_f32"),
        cast("gelu_out", "activated", inner, False),
        _projection("activated", "mlp_down", m, inner, d, "mlp_down"),
        add("post_attn", "mlp_down", "block_output"),
    ]
    return graph


def sam_image_block_circuit(height, width, patch, window_h, window_w, heads, channels, inner):
    if (any(type(x) is not int or x < 1 for x in (height,width,patch)) or
            max(height,width) > 1024 or patch > 32 or height % patch or width % patch):
        raise ValueError("invalid image patch geometry")
    ph, pw = height // patch, width // patch
    graph = sam_block_circuit(ph, pw, window_h, window_w, heads, channels, inner)
    graph["name"] = "sam_image_block"
    graph["native_entry"]["function"] = "ck_sam_image_block"
    m, d, k = ph * pw, heads * channels, 3 * patch * patch
    graph["activation_buffers"].update({
        "rgb": {"shape": [height,width,3]}, "patches": {"shape": [m,k]},
        "patch_projection": {"shape": [m,d]},
    })
    graph["activation_bindings"] = {name: name for name in graph["activation_buffers"]}
    body = graph["block_types"]["block"]["body"]
    for op in body["ops"]:
        inputs = op["graph_slots"]["inputs"]
        for port in inputs:
            if inputs[port] == "external:hidden":
                inputs[port] = "hidden"
    body["ops"] = [
        _op("image_patchify_rgb8_bf16_checked", "patchify", {"rgb": "external:rgb"}, {"patches": "patches"},
            {"H": height, "W": width, "R": m, "D": k},
            {"height": height, "width": width, "patch": patch, "rgb_elements": m*k, "patch_elements": m*k}),
        _projection("patches", "patch_projection", m, k, d, "patch"),
        _op("add_bf16_checked", "absolute_position", {"left": "patch_projection"}, {"out": "hidden"},
            {"N": m*d}, {"elements": m*d}, kernel="add_weight_bf16_checked", right="absolute_position"),
        *body["ops"],
    ]
    return graph


def sam_image_prefix_circuit(height, width, patch, windows, heads, channels, inner):
    """Compose up to three SAM blocks without releasing intermediate boundaries."""
    if not 1 <= len(windows) <= 3:
        raise ValueError("the retained-checkpoint SAM prefix supports one to three blocks")
    graph = sam_image_block_circuit(height, width, patch, *windows[0], heads, channels, inner)
    graph["name"] = "sam_image_prefix"
    graph["native_entry"]["function"] = "ck_sam_image_prefix"
    body = graph["block_types"]["block"]["body"]
    previous = "block_output"
    for index, window in enumerate(windows[1:], 1):
        namespace = f"block_{index}__"
        nxt = sam_block_circuit(height // patch, width // patch, *window, heads, channels, inner)
        bindings = {name: namespace + name for name in nxt["activation_buffers"]}
        for name, spec in nxt["activation_buffers"].items():
            if name != "hidden":
                graph["activation_buffers"][bindings[name]] = spec
        for step in nxt["block_types"]["block"]["body"]["ops"]:
            step["id"] = namespace + step["id"]
            slots = step["graph_slots"]
            slots["inputs"] = {port: previous if source == "external:hidden" else bindings[source]
                               for port, source in slots["inputs"].items()}
            slots["outputs"] = {port: bindings[dest] for port, dest in slots["outputs"].items()}
            if "weight_refs" in step:
                step["weight_refs"] = {port: namespace + key for port, key in step["weight_refs"].items()}
            body["ops"].append(step)
        previous = bindings["block_output"]
    graph["activation_bindings"] = {name: name for name in graph["activation_buffers"]}
    return graph


def prepare_sam_base_rgb(image, size=1024):
    """Publisher base geometry: contain with bicubic resize, center on RGB 127."""
    from PIL import Image

    rgb = image.convert("RGB")
    w, h = rgb.size
    if not w or not h or type(size) is not int or size < 1:
        raise ValueError("invalid image dimensions")
    target = (size, round(h/w*size)) if w >= h else (round(w/h*size), size)
    if not min(target):
        raise ValueError("image aspect ratio leaves an empty axis")
    resized = rgb.resize(target, Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size,size), (127,127,127))
    canvas.paste(resized, tuple(round((size-n)*0.5) for n in target))
    return canvas
