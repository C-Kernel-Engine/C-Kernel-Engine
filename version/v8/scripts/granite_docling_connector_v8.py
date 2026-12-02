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


def granite_docling_connector_circuit(route, height=32, width=32, channels=768, output_width=1024):
    """Generate one route's primary visual tokens and all three DeepStack streams."""
    graph = granite_docling_connector_projection_circuit(route,height,width,channels,output_width)
    graph["name"] = f"granite_docling_{route}_connector"
    graph["native_entry"]["function"] = f"ck_granite_docling_{route}_connector"
    shapes, bindings = graph["activation_buffers"], graph["activation_bindings"]
    dtypes = dict.fromkeys(shapes,"bf16")
    rows, packed_width = shapes["packed"]["shape"]
    base = "model.vision_model.connector."
    body = graph["block_types"]["tile"]["body"]
    pack, projection = body["ops"]
    pack["graph_slots"]["inputs"]["input"] = "normalized"
    ops = []

    def slot(name, count, dim, dtype="bf16"):
        shapes[name], bindings[name], dtypes[name] = {"shape": [count,dim]}, name, dtype
        return name

    def cast(src, dst, count, dim, widen):
        kind = "widen_bf16_checked" if widen else "narrow_f32_bf16_checked"
        n = count * dim
        ops.append(_op(kind,dst,{"input": src},{"out": dst},{"N": n},{"elements": n}))

    def norm(src, dst, count, dim, stem):
        n = count * dim
        raw = slot(dst+"_input_f32",count,dim,"fp32")
        wide = slot(dst+"_norm_f32",count,dim,"fp32")
        cast(src,raw,count,dim,True)
        ops.append(_op("layernorm_rows_param_checked",wide,{"input": raw},{"output": wide},
                       {"M": count,"C": dim,"Q": count*(dim+2),"epsilon": 1e-5},
                       {"norm_input_elements": n,"norm_input_stride": dim,"norm_gamma_elements": dim,
                        "norm_beta_elements": dim,"norm_output_elements": n,"norm_output_stride": dim,
                        "norm_scratch_elements": count*(dim+2),"norm_rows": count,"norm_channels": dim},
                       kernel="layernorm_rows_checked_param_epsilon_f32",gamma=stem+".weight",beta=stem+".bias"))
        cast(wide,slot(dst,count,dim),count,dim,False)

    def gelu(src, dst):
        dim = output_width
        count = rows * dim
        raw = slot(dst+"_input_f32",rows,dim,"fp32")
        wide = slot(dst+"_gelu_f32",rows,dim,"fp32")
        cast(src,raw,rows,dim,True)
        ops.append(_op("gelu",wide,{"input": raw},{"output": wide},
                       {"M": rows,"C": dim,"Q": count},
                       {"gelu_input_elements": count,"gelu_input_stride": dim,
                        "gelu_output_elements": count,"gelu_output_stride": dim,
                        "gelu_scratch_elements": count,"gelu_rows": rows,"gelu_channels": dim},
                       kernel="gelu_rows_erf_checked_f32"))
        cast(wide,slot(dst,rows,dim),rows,dim,False)

    slot("encoder_final",height*width,channels)
    norm("external:encoder_final","normalized",height*width,channels,base+"ln_in")
    ops.extend((pack,projection))
    n = rows * output_width
    ops.append(_op("add_bf16_checked","positioned",{"left": "projected"},
                   {"out": slot("positioned",rows,output_width)},{"N": n},{"elements": n},
                   kernel="add_weight_bf16_checked",right=base+route+".fixed_position"))
    norm("positioned","mid_norm",rows,output_width,base+"ln_mid")
    gelu("mid_norm","main_activated")
    ops.append(_projection("main_activated",slot("bridge_projected",rows,output_width),
                           rows,output_width,output_width,base+"mlp_fc2",bias=False))
    norm("bridge_projected","prefix",rows,output_width,base+"ln_out")

    for index in range(3):
        tap = slot(f"tap_{index}",height*width,channels)
        packed = slot(f"tap_{index}_packed",rows,packed_width)
        stem = f"{base}{route}.deepstack_mergers.{index}."
        ops.append({**pack,"id": packed,"graph_slots": {
            "inputs": {"input": "external:"+tap},"outputs": {"output": packed},
        }})
        normalized = f"tap_{index}_norm"
        norm(packed,normalized,rows,packed_width,stem+"layer_norm")
        up = slot(f"tap_{index}_up",rows,output_width)
        ops.append(_projection(normalized,up,rows,packed_width,output_width,stem+"linear_1"))
        activated = f"tap_{index}_activated"
        gelu(up,activated)
        output = slot(f"deepstack_{index}",rows,output_width)
        ops.append(_projection(activated,output,rows,output_width,output_width,stem+"linear_2"))
    body["ops"] = ops
    return graph,dtypes
