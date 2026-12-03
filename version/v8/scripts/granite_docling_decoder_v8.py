"""Checked Granite Docling V2 500M text-layer circuit."""

from version.v8.scripts.sam_attention_circuit_v8 import _op, _projection


def granite_docling_text_block_circuit(
    rows, width=1024, heads=16, kv_heads=4, inner=2048, *, layer=0, past_rows=0,
):
    """Emit one causal prefill block or one continuation with explicit past K/V."""
    geometry = (rows, width, heads, kv_heads, inner, layer, past_rows)
    if (any(type(n) is not int for n in geometry)
            or min(geometry[:5]) < 1 or not 0 <= layer < 28
            or past_rows < 0 or rows + past_rows > 32768
            or (past_rows and rows != 1)
            or heads % kv_heads or width % (2 * heads)):
        raise ValueError("unsupported Docling text block geometry")
    dim = width // heads
    kv_width = kv_heads * dim
    memory = rows + past_rows
    hidden_size = rows * width
    shapes = {"hidden": [rows, width], "cosine": [rows, dim // 2],
              "sine": [rows, dim // 2], "ranges": [rows, 4]}
    ops = []
    prefix = f"model.text_model.layers.{layer}."

    def emit(kind, name, inputs, shape, dims, constants, *, out="out", **refs):
        shapes[name] = shape
        ops.append(_op(kind, name, inputs, {out: name}, dims, constants, **refs))
        return name

    def norm(name, src):
        return emit("rmsnorm_rows_bf16_checked", name, {"input": src}, [rows, width],
                    {"M": rows, "K": width, "epsilon": 1e-5},
                    {"input_elements": hidden_size, "gamma_elements": width,
                     "output_elements": hidden_size, "work_elements": hidden_size + width,
                     "rows": rows, "width": width},
                    out="output", gamma=prefix + name + ".weight")

    def project(name, src, cin, cout, weight):
        shapes[name] = [rows, cout]
        ops.append(_projection(src, name, rows, cin, cout, prefix + weight, bias=False))
        return name

    def rotate(name, src, count):
        return emit("rope_split_tables_bf16_checked", name,
                    {"input": src, "cosine": "external:cosine", "sine": "external:sine"},
                    [rows, count * dim], {"T": rows, "H": count, "D": dim, "U": dim},
                    {"tokens": rows, "heads": count, "dim": dim, "rotary_dim": dim,
                     "elements": rows * count * dim, "table_elements": rows * dim // 2})

    def attention_input(role, current):
        if not past_rows:
            return current
        past = "past_" + role
        shapes[past] = [past_rows, kv_width]
        old, new, total = past_rows * kv_width, rows * kv_width, memory * kv_width
        return emit("concat_features_bf16_checked", "attention_" + role,
                    {"left": "external:" + past, "right": current}, [memory, kv_width],
                    {"R": 1, "A": old, "B": new, "C": total},
                    {"rows": 1, "left_width": old, "right_width": new, "out_width": total,
                     "left_elements": old, "right_elements": new, "out_elements": total})

    def residual(name, src, update):
        scaled = emit("scale_bf16_checked", name + "_scaled", {"input": update}, [rows, width],
                      {"N": hidden_size, "scale": 0.263}, {"elements": hidden_size},
                      kernel="scale_scalar_f32_bf16_checked")
        return emit("add_bf16_checked", name, {"left": src, "right": scaled}, [rows, width],
                    {"N": hidden_size}, {"elements": hidden_size})

    hidden = "external:hidden"
    normalized = norm("input_layernorm", hidden)
    q = rotate("positioned_q", project("q", normalized, width, width, "self_attn.q_proj"), heads)
    k = rotate("positioned_k", project("k", normalized, width, kv_width, "self_attn.k_proj"), kv_heads)
    v = project("v", normalized, width, kv_width, "self_attn.v_proj")
    scratch = memory + hidden_size
    ctx = emit("attention_ranges_checked", "context",
               {"query": q, "key": attention_input("key", k), "value": attention_input("value", v),
                "ranges": "external:ranges"}, [rows, width],
               {"Q": rows, "S": memory, "H": heads, "G": kv_heads, "D": dim, "X": scratch,
                "scale": 0.015625},
               {"query_elements": hidden_size, "key_elements": memory * kv_width,
                "value_elements": memory * kv_width, "output_elements": hidden_size,
                "scratch_elements": scratch, "range_elements": rows * 4, "query_tokens": rows,
                "memory_tokens": memory, "heads": heads, "kv_heads": kv_heads, "head_dim": dim},
               out="output", kernel="attention_ranges_checked_bf16")
    post = residual("post_attention", hidden, project("attn_out", ctx, width, width, "self_attn.o_proj"))
    normalized = norm("post_attention_layernorm", post)
    gate = project("gate", normalized, width, inner, "mlp.gate_proj")
    up = project("up", normalized, width, inner, "mlp.up_proj")
    active = emit("swiglu_bf16_checked", "active", {"gate": gate, "up": up}, [rows, inner],
                  {"N": rows * inner}, {"elements": rows * inner})
    residual("output", post, project("down", active, inner, width, "mlp.down_proj"))
    name = "granite_docling_text_cached" if past_rows else "granite_docling_text_prefill"
    return {
        "version": 3, "name": name, "family": "bounded_graph",
        "checked_native_entry": True, "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name, shape in shapes.items()},
        "activation_bindings": {name: name for name in shapes},
        "native_entry": {"function": "ck_" + name,
                         "params": [{"c_type": "uint8_t *", "name": "arena"},
                                    {"c_type": "size_t", "name": "arena_bytes"}],
                         "arena": {"pointer": "arena", "bytes": "arena_bytes"}},
        "sequence": ["block"],
        "block_types": {"block": {"sequence": ["header", "body", "footer"], "header": [],
                                  "body": {"type": "dense", "ops": ops}, "footer": []}},
    }
