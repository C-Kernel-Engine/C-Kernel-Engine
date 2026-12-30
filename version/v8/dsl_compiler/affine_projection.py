"""Compiler lowering for calibrated panel32 projections in checked graphs."""


def lower_affine_projections(graph, weights, scales, sites, pack, *, flat=True):
    """Lower the selected consumers, sharing one U8 conversion per source.

    The caller supplies a fresh graph and the provider's parameter packer.
    All graph, tensor and weight declarations are emitted together.
    """
    sites = frozenset(sites)
    if not sites <= set(scales):
        raise ValueError("missing input calibration")
    values = weights.copy()
    types = {}
    projections = []
    ops = list(graph.ops)
    graph.ops.clear()

    def emit(name, kernel, source, shape, constants, refs=None, **dims):
        graph.buffers[name] = {"shape": shape}
        if kernel.endswith("_u8"):
            types[name] = "u8"
        op = dict(id=name, op=kernel+"_checked", kernel=kernel, returns_status=True,
                  graph_slots=dict(inputs=dict(input=source), outputs=dict(output=name)),
                  params=dict(call_constants=constants, **dims))
        if refs:
            op["weight_refs"] = refs
        graph.ops.append(op)

    for op in ops:
        site = op["graph_slots"]["inputs"].get("input")
        if op["kernel"] != "linear_rows_panel32_checked_f32" or site not in sites:
            graph.ops.append(op)
            continue
        name = op["id"]
        projections.append(name)
        p, k, n = (op["params"][key] for key in "MKN")
        xs, xz = scales[site]
        ys, yz = scales[name]
        source = site + "_bytes"
        if source not in types:
            emit(source, "affine_quantize_f32_u8", site, [p, k], dict(n=p*k, zero=xz),
                 N=p*k, scale=xs)
        w, b = (op["weight_refs"][key] for key in ("weight", "bias"))
        matrix = values.pop(w).transpose(0, 1, 3, 2).reshape(n, k)
        panel, bias, ratio = pack(matrix, values.pop(b).reshape(n), xs, xz, ys)
        r = w + ".ratio"
        for key, data, dtype in [(w, panel, "I8"), (b, bias, "I32"), (r, ratio, "F32")]:
            values[key] = data
            graph.weights[key] = (list(data.shape), dtype)
        blocks = panel.shape[0]
        emit(name+"_bytes", "affine_pointwise_u8_i8_u8", source, [p, n],
             dict(input_bytes=p*k, weight_bytes=panel.nbytes, bias_elements=bias.size,
                  scale_elements=ratio.size, output_bytes=p*n, channels=k, outputs=n,
                  positions=p, blocks=blocks, output_zero=yz),
             dict(weights=w, bias=b, scales=r), K=k, O=n, P=p, B=blocks)
        if flat:
            emit(name, "affine_dequantize_pc_u8_f32", name+"_bytes", [p, n],
                 dict(n=p*n, positions=1, channels=p*n, zero=yz), P=1, C=p*n, scale=ys)
            continue
        emit(name+"_cp", "affine_dequantize_pc_u8_f32", name+"_bytes", [n, p],
             dict(n=p*n, positions=p, channels=n, zero=yz), P=p, C=n, scale=ys)
        emit(name, "transpose_strided_f32_checked", name+"_cp", [p, n],
             dict(transpose_input_elements=n*p, transpose_input_stride=p,
                  transpose_output_elements=n*p, transpose_output_stride=n,
                  transpose_rows=n, transpose_columns=p), R=n, C=p)
        graph.ops[-1]["op"] = "transpose_strided_checked"
    if any(site+"_bytes" not in types for site in sites):
        raise ValueError("expected a panel32 consumer at each intervention")
    return values, types, projections
