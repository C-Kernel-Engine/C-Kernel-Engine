"""Generate one Granite Docling V2 vision transformer block."""

from version.v8.scripts.sam_attention_circuit_v8 import _op, _projection


def granite_docling_vision_block_circuit(rows=1024, width=768, heads=12, inner=3072, layer=0):
    for value, cap in zip((rows, width, heads, inner), (1024, 768, 12, 3072)):
        if type(value) is not int or not 0 < value <= cap:
            raise ValueError("unsupported vision block geometry")
    if width % heads or type(layer) is not int or not 0 <= layer < 12:
        raise ValueError("unsupported head geometry or vision layer")
    ops, shapes, dtypes = [], {}, {}
    dim, size = width // heads, rows * width
    stem = f"model.vision_model.encoder.layers.{layer}."

    def buf(name, channels=width, dtype="bf16"):
        shapes[name] = {"shape": [rows, channels]}
        dtypes[name] = dtype
        return name

    def cast(src, dst, channels, wide):
        kind = "widen_bf16_checked" if wide else "narrow_f32_bf16_checked"
        ops.append(_op(kind, dst, {"input": src}, {"out": dst}, {"N": rows*channels},
                       {"elements": rows*channels}))

    def norm(src, dst, weight_stem):
        raw = buf(dst+"_input", dtype="fp32")
        wide = buf(dst+"_f32", dtype="fp32")
        cast(src, raw, width, True)
        ops.append(_op("layernorm_rows_param_checked", wide, {"input": raw}, {"output": wide},
                       {"M": rows, "C": width, "Q": rows*(width+2), "epsilon": 1e-6},
                       {"norm_input_elements": size, "norm_input_stride": width, "norm_gamma_elements": width,
                        "norm_beta_elements": width, "norm_output_elements": size, "norm_output_stride": width,
                        "norm_scratch_elements": rows*(width+2), "norm_rows": rows, "norm_channels": width},
                       kernel="layernorm_rows_checked_param_epsilon_f32",
                       gamma=stem+weight_stem+".weight", beta=stem+weight_stem+".bias"))
        cast(wide, dst, width, False)

    def add(a, b, dst):
        ops.append(_op("add_bf16_checked", dst, {"left": a, "right": b}, {"out": dst},
                       {"N": size}, {"elements": size}))

    buf("hidden")
    norm("external:hidden", buf("attention_norm"), "layer_norm1")
    qkv = {}
    for port, short in (("query", "q"), ("key", "k"), ("value", "v")):
        ops.append(_projection("attention_norm", buf(port), rows, width, width, f"{stem}self_attn.{short}_proj"))
        qkv[port] = buf(port+"_f32", dtype="fp32")
        cast(port, qkv[port], width, True)
    wide = buf("context_f32", dtype="fp32")
    ops.append(_op("attention_full_token_major_checked", wide, qkv, {"output": wide},
                   {"T": rows, "H": heads, "D": dim},
                   {"attention_query_elements": size, "attention_key_elements": size,
                    "attention_value_elements": size, "attention_output_elements": size,
                    "attention_tokens": rows, "attention_heads": heads, "attention_head_dim": dim},
                   kernel="attention_full_token_major_online_bf16_exp_checked"))
    cast(wide, buf("context"), width, False)
    ops.append(_projection("context", buf("attention_out"), rows, width, width, f"{stem}self_attn.out_proj"))
    add("external:hidden", "attention_out", buf("post_attention"))
    norm("post_attention", buf("ffn_norm"), "layer_norm2")
    ops.append(_projection("ffn_norm", buf("up", inner), rows, width, inner, stem+"mlp.fc1"))
    cast("up", buf("up_f32", inner, "fp32"), inner, True)
    wide = buf("activated_f32", inner, "fp32")
    count = rows * inner
    ops.append(_op("gelu", wide, {"input": "up_f32"}, {"output": wide},
                   {"M": rows, "C": inner, "Q": count},
                   {"gelu_input_elements": count, "gelu_input_stride": inner,
                    "gelu_output_elements": count, "gelu_output_stride": inner,
                    "gelu_scratch_elements": count, "gelu_rows": rows, "gelu_channels": inner},
                   kernel="gelu_rows_tanh_checked_f32"))
    cast(wide, buf("activated", inner), inner, False)
    ops.append(_projection("activated", buf("down"), rows, inner, width, stem+"mlp.fc2"))
    add("post_attention", "down", buf("output"))

    return {
        "version": 3, "name": "granite_docling_vision_block", "family": "bounded_graph",
        "checked_native_entry": True,
        "required_numerical_contracts": {
            "layernorm_rows_param_checked": {
                "op": "layernorm",
                "template_ops": [
                    "layernorm_rows_param_checked"
                ],
                "operation_interface": "normalization.layernorm.rows.checked.fp32.v1",
                "phases": {
                    "prefill": {
                        "contract_id": "layernorm_rows_checked_fp32_ggml_chunked_contracted_param_epsilon",
                        "validation": "validated",
                        "evidence": "tests/test_v8_granite_docling_vision_stack.py"
                    }
                },
                "checkpoint": {
                    "id": "checked.layernorm_rows_param_checked",
                    "producer": "layernorm_rows_param_checked",
                    "logical_layout": "token_major",
                    "axis_names": [
                        "token",
                        "channel"
                    ]
                }
            },
            "attention_full_token_major_checked": {
                "op": "attention_full_token_major_checked",
                "template_ops": [
                    "attention_full_token_major_checked"
                ],
                "operation_interface": "attention.full_unmasked.token_major.online512_bf16_exp.checked.v1",
                "phases": {
                    "prefill": {
                        "contract_id": "attention_full_token_major_online_bf16_exp_checked",
                        "validation": "validated",
                        "evidence": "tests/test_v8_granite_docling_vision_stack.py"
                    }
                },
                "checkpoint": {
                    "id": "checked.attention_full_token_major_checked",
                    "producer": "attention_full_token_major_checked",
                    "logical_layout": "token_major",
                    "axis_names": [
                        "token",
                        "channel"
                    ]
                }
            }
        },
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": shapes, "activation_bindings": {name: name for name in shapes},
        "native_entry": {
            "function": "ck_granite_docling_vision_block",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {"sequence": ["header", "body", "footer"], "header": [],
                                  "body": {"type": "dense", "ops": ops}, "footer": []}},
    }, dtypes


def granite_docling_vision_stack_circuit(rows=1024, width=768, heads=12, inner=3072):
    """Connect the twelve blocks, preserving their BF16 residual outputs."""
    graph, dtypes = granite_docling_vision_block_circuit(rows, width, heads, inner)
    graph["name"] = "granite_docling_vision_stack"
    graph["native_entry"]["function"] = "ck_granite_docling_vision_stack"
    shapes, bindings = graph["activation_buffers"], graph["activation_bindings"]
    body = graph["block_types"]["block"]["body"]
    ops = body["ops"]
    previous = "output"
    for layer in range(1,12):
        block, _ = granite_docling_vision_block_circuit(rows,width,heads,inner,layer)
        scope = f"layer_{layer}__"
        for name in block["activation_buffers"]:
            if name == "hidden":
                continue
            storage = scope+name if name == "output" else name
            if storage != name:
                shapes[storage], dtypes[storage] = shapes[name], dtypes[name]
            bindings[scope+name] = storage
        for op in block["block_types"]["block"]["body"]["ops"]:
            slots = op["graph_slots"]
            ops.append({**op, "id": scope+op["id"], "graph_slots": {
                "inputs": {port: previous if src == "external:hidden" else scope+src
                           for port,src in slots["inputs"].items()},
                "outputs": {port: scope+dst for port,dst in slots["outputs"].items()},
            }})
        previous = scope+"output"

    size = rows * width
    for name, dtype in (("final_input_f32","fp32"),("final_norm_f32","fp32"),("final","bf16")):
        shapes[name], bindings[name], dtypes[name] = {"shape": [rows,width]}, name, dtype
    stem = "model.vision_model.post_layernorm"
    ops.extend([
        _op("widen_bf16_checked", "final_input_f32", {"input": previous}, {"out": "final_input_f32"},
            {"N": size}, {"elements": size}),
        _op("layernorm_rows_param_checked", "final_norm_f32", {"input": "final_input_f32"},
            {"output": "final_norm_f32"}, {"M": rows,"C": width,"Q": rows*(width+2),"epsilon": 1e-6},
            {"norm_input_elements": size,"norm_input_stride": width,"norm_gamma_elements": width,
             "norm_beta_elements": width,"norm_output_elements": size,"norm_output_stride": width,
             "norm_scratch_elements": rows*(width+2),"norm_rows": rows,"norm_channels": width},
            kernel="layernorm_rows_checked_param_epsilon_f32",gamma=stem+".weight",beta=stem+".bias"),
        _op("narrow_f32_bf16_checked", "final", {"input": "final_norm_f32"}, {"out": "final"},
            {"N": size}, {"elements": size}),
    ])
    return graph, dtypes


def granite_docling_image_encoder_circuit(tile=512, patch=16, width=768, heads=12, inner=3072):
    """Accept one prepared BF16 HWC tile, retaining pre-connector encoder outputs."""
    from version.v8.scripts.granite_docling_embeddings_v8 import granite_docling_vision_embeddings_circuit

    ingress = granite_docling_vision_embeddings_circuit(tile, patch, width)
    rows = ingress["activation_buffers"]["positioned"]["shape"][0]
    graph, dtypes = granite_docling_vision_stack_circuit(rows, width, heads, inner)
    graph["name"] = "granite_docling_image_encoder"
    graph["native_entry"]["function"] = "ck_granite_docling_image_encoder"
    for key in ("activation_buffers","activation_bindings"):
        del graph[key]["hidden"]
        graph[key].update(ingress[key])
    del dtypes["hidden"]
    dtypes.update(dict.fromkeys(ingress["activation_buffers"],"bf16"))
    encoder_ops = graph["block_types"]["block"]["body"]["ops"]
    for op in encoder_ops:
        inputs = op["graph_slots"]["inputs"]
        for port,source in inputs.items():
            if source == "external:hidden":
                inputs[port] = "positioned"
    patch_ops = ingress["block_types"]["tile"]["body"]["ops"]
    graph["block_types"]["block"]["body"]["ops"] = patch_ops + encoder_ops
    return graph, dtypes


def granite_docling_image_prefix_circuit(route, tile=512, patch=16, width=768, heads=12,
                                       inner=3072, text_width=1024):
    """Bind one prepared tile's encoder outputs to an explicitly resolved connector."""
    from version.v8.scripts.granite_docling_connector_v8 import granite_docling_connector_circuit

    graph,dtypes = granite_docling_image_encoder_circuit(tile,patch,width,heads,inner)
    grid = tile // patch
    connector, connector_dtypes = granite_docling_connector_circuit(route,grid,grid,width,text_width)
    graph["name"] = f"granite_docling_{route}_image_prefix"
    graph["native_entry"]["function"] = f"ck_granite_docling_{route}_image_prefix"
    sources = {"encoder_final": "final", **{f"tap_{i}": f"layer_{layer}__output"
                                           for i,layer in enumerate((3,7,10))}}
    scope = "bridge__"
    for name,shape in connector["activation_buffers"].items():
        if name in sources:
            continue
        key = scope+name
        graph["activation_buffers"][key] = shape
        graph["activation_bindings"][key] = key
        dtypes[key] = connector_dtypes[name]
    body = graph["block_types"]["block"]["body"]
    for op in connector["block_types"]["tile"]["body"]["ops"]:
        slots = op["graph_slots"]
        body["ops"].append({**op,"id": scope+op["id"],"graph_slots": {
            "inputs": {port: sources[src.removeprefix("external:")] if src.startswith("external:") else scope+src
                       for port,src in slots["inputs"].items()},
            "outputs": {port: scope+dst for port,dst in slots["outputs"].items()},
        }})
    return graph,dtypes
