"""Author the base-grid Unlimited-OCR CLIP tower on SAM feature rows."""

from version.v8.scripts.sam_attention_circuit_v8 import _op, _projection


def unlimited_ocr_clip_circuit(grid=16, width=1024, heads=16, inner=4096, layers=24):
    if (any(type(v) is not int or v < 1 for v in (grid, width, heads, inner, layers))
            or grid > 16 or width > 1024 or heads > 32 or width % heads
            or inner > 4096 or layers > 24):
        raise ValueError("unsupported base CLIP geometry")

    rows, dim = grid * grid + 1, width // heads
    shapes, bindings, ops = {}, {}, []
    source = "external:sam_features"

    def buffer(name, columns, *, count=rows, namespace=""):
        shapes[name] = {"shape": [count, columns]}
        bindings[namespace + name] = name
        return namespace + name

    def emit(kind, name, inputs, outputs, dims, constants, **refs):
        ops.append(_op(kind, name, inputs, outputs, dims, constants, **refs))

    def cast(src, dst, cols, widening):
        kind = "widen_bf16_checked" if widening else "narrow_f32_bf16_checked"
        emit(kind, dst, {"input": src}, {"out": dst}, {"N": rows*cols}, {"elements": rows*cols})

    def norm(src, dst, stem, namespace=""):
        name = stem.rsplit(".", 1)[-1]
        wide, normalized = (buffer(name+k, width, namespace=namespace)
                            for k in ("_input_f32", "_result_f32"))
        cast(src, wide, width, True)
        size = rows*width
        emit("layernorm_rows_param_checked", dst + "_norm", {"input": wide}, {"output": normalized},
             {"M": rows, "C": width, "Q": rows*(width+2), "epsilon": 1e-5},
             {"norm_input_elements": size, "norm_input_stride": width, "norm_gamma_elements": width,
              "norm_beta_elements": width, "norm_output_elements": size, "norm_output_stride": width,
              "norm_scratch_elements": rows*(width+2), "norm_rows": rows, "norm_channels": width},
             kernel="layernorm_rows_checked_param_epsilon_f32", gamma=stem+".weight", beta=stem+".bias")
        cast(normalized, dst, width, False)

    buffer("sam_features", width, count=rows-1)
    joined = buffer("class_and_sam", width)
    positioned = buffer("positioned", width)
    emit("prepend_weight_row_bf16_checked", joined, {"input": source}, {"out": joined},
         {"R": rows-1, "O": rows, "D": width},
         {"input_elements": (rows-1)*width,
          "row_elements": width, "output_elements": rows*width}, row="class_embedding")
    emit("add_bf16_checked", positioned, {"left": joined}, {"out": positioned},
         {"N": rows*width}, {"elements": rows*width},
         kernel="add_weight_bf16_checked", right="position_embedding")
    previous = buffer("pre_norm", width)
    norm(positioned, previous, "pre_layrnorm")

    for layer in range(layers):
        prefix = f"layer_{layer}__"
        stem = f"layers.{layer}."

        def slot(name, cols=width):
            return buffer(name, cols, namespace=prefix)

        def project(src, dst, cin, cout, suffix):
            ops.append(_projection(src, dst, rows, cin, cout, stem+suffix))

        def residual(left, right, dst):
            emit("add_bf16_checked", dst, {"left": left, "right": right}, {"out": dst},
                 {"N": rows*width}, {"elements": rows*width})

        n1 = slot("attn_norm")
        norm(previous, n1, stem+"layer_norm1", prefix)
        qkv = {}
        for port in ("query", "key", "value"):
            low, high = slot(port), slot(port+"_f32")
            project(n1, low, width, width, "self_attn."+port)
            cast(low, high, width, True)
            qkv[port] = high
        ctx, wide_ctx = slot("context"), slot("context_f32")
        size = rows*width
        emit("attention_full_token_major_checked", wide_ctx, qkv, {"output": wide_ctx},
             {"T": rows, "H": heads, "D": dim},
             {"attention_query_elements": size, "attention_key_elements": size,
              "attention_value_elements": size, "attention_output_elements": size,
              "attention_tokens": rows, "attention_heads": heads, "attention_head_dim": dim},
             kernel="attention_full_token_major_f32_checked")
        cast(wide_ctx, ctx, width, False)
        projected, residual_input = slot("attn_projected"), slot("post_attention")
        project(ctx, projected, width, width, "self_attn.out_proj")
        residual(previous, projected, residual_input)
        n2, up, scaled, activated = slot("ffn_norm"), slot("up", inner), slot("scaled", inner), slot("activated", inner)
        norm(residual_input, n2, stem+"layer_norm2", prefix)
        project(n2, up, width, inner, "mlp.fc1")
        emit("scale_bf16_checked", scaled, {"input": up}, {"out": scaled},
             {"N": rows*inner, "scale": 1.702}, {"elements": rows*inner},
             kernel="scale_scalar_f32_bf16_checked")
        emit("sigmoid_mul_bf16_checked", activated, {"gate": scaled, "up": up}, {"out": activated},
             {"N": rows*inner}, {"elements": rows*inner})
        down = slot("down")
        project(activated, down, inner, width, "mlp.fc2")
        output = slot("clip_with_class" if layer == layers-1 else "block_output")
        residual(residual_input, down, output)
        previous = output

    return {
        "version": 3, "name": "unlimited_ocr_clip", "family": "bounded_graph",
        "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": shapes,
        "activation_bindings": bindings,
        "native_entry": {
            "function": "ck_unlimited_ocr_clip",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {"sequence": ["header", "body", "footer"],
                                  "header": [], "body": {"type": "dense", "ops": ops}, "footer": []}},
    }


def clip_activation_dtypes(graph):
    return {name: "fp32" if name.endswith("_f32") else "bf16" for name in graph["activation_buffers"]}
