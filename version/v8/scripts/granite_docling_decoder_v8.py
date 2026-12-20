"""Checked Granite Docling V2 500M text-layer circuit."""

from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_weight_lookup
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
    ctx = emit("attention_packed_scalar_fp64", "context",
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


def granite_docling_text_logits_circuit(
    rows, width=1024, heads=16, kv_heads=4, inner=2048, *,
    layers=28, vocab=133800, past_rows=0, visual_start=0, visual_rows=0,
    token_input=False, visual_spans=(),
):
    """Generate last-position logits from unscaled embeddings and optional packed taps."""
    graph = granite_docling_text_block_circuit(rows, width, heads, kv_heads, inner, past_rows=past_rows)
    if (any(type(n) is not int for n in (layers, vocab, visual_start, visual_rows))
            or not 1 <= layers <= 28 or not 1 <= vocab <= 133800
            or visual_start < 0 or visual_rows < 0 or visual_start + visual_rows > rows
            or (not visual_rows and visual_start)
            or (visual_spans and (visual_rows or visual_start))):
        raise ValueError("unsupported Docling text stack geometry")
    spans = tuple(visual_spans)
    if visual_rows:
        spans = ((visual_start, visual_rows),)
    end = 0
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise ValueError("Docling visual spans must be (start, count) pairs")
        start, count = span
        if type(start) is not int or type(count) is not int or start < end or count < 1 or start + count > rows:
            raise ValueError("Docling visual spans must be nonempty, ordered and disjoint")
        end = start + count
    if spans and (past_rows or layers < 3):
        raise ValueError("Docling visual spans require at least three prefill layers")
    visual_rows = sum(count for _, count in spans)
    if len(spans) == 1:
        visual_start = spans[0][0]
    name = "granite_docling_cached_logits" if past_rows else "granite_docling_prefill_logits"
    graph["name"] = name
    graph["native_entry"]["function"] = "ck_" + name
    shapes, bindings = graph["activation_buffers"], graph["activation_bindings"]
    body = graph["block_types"]["block"]["body"]
    first = body["ops"]
    ops = body["ops"] = []

    def slot(name, count, cols=width):
        shapes[name] = {"shape": [count, cols]}
        bindings[name] = name
        return name

    def scale(name, src, count, factor):
        elements = count * width
        ops.append(_op("scale_bf16_checked", name, {"input": src}, {"out": slot(name, count)},
                       {"N": elements, "scale": factor}, {"elements": elements},
                       kernel="scale_scalar_f32_bf16_checked"))
        return name

    def slice_rows(name, src, start, count, source_rows=rows):
        ops.append(_op("slice_bf16_checked", name, {"input": src}, {"out": slot(name, count)},
                       {"S": source_rows * width, "N": count * width},
                       {"input_elements": source_rows * width, "offset": start * width, "elements": count * width}))
        return name

    def concat(name, left, right, left_rows, right_rows):
        a, b = left_rows * width, right_rows * width
        ops.append(_op("concat_features_bf16_checked", name, {"left": left, "right": right},
                       {"out": slot(name, left_rows + right_rows)}, {"R": 1, "A": a, "B": b, "C": a + b},
                       {"rows": 1, "left_width": a, "right_width": b, "out_width": a + b,
                        "left_elements": a, "right_elements": b, "out_elements": a + b}))
        return name

    def inject(layer, source):
        tag = f"inject_{layer}__"
        tap = "external:" + slot(f"deepstack_{layer}", visual_rows)
        if len(spans) == 1:
            image = slice_rows(tag + "image", source, visual_start, visual_rows)
        else:
            strips = [(slice_rows(f"{tag}image_{i}", source, start, count), count)
                      for i, (start, count) in enumerate(spans)]
            image = join_rows(tag + "image_", strips)
        total = visual_rows * width
        combined = slot(tag + "added", visual_rows)
        ops.append(_op("add_bf16_checked", combined, {"left": image, "right": tap}, {"out": combined},
                       {"N": total}, {"elements": total}))
        return splice(tag, source, combined)

    def splice(tag, source, combined):
        if len(spans) > 1:
            strips = []
            written = packed_offset = 0
            for i, (start, count) in enumerate(spans):
                if start > written:
                    gap = start - written
                    strips.append((slice_rows(f"{tag}text_{i}", source, written, gap), gap))
                tile = slice_rows(f"{tag}tile_{i}", combined, packed_offset, count, visual_rows)
                strips.append((tile, count))
                written, packed_offset = start + count, packed_offset + count
            if written < rows:
                strips.append((slice_rows(tag + "tail", source, written, rows - written), rows - written))
            return join_rows(tag + "page_", strips)
        # Single contiguous image span; text rows pass through unchanged.
        if visual_start:
            before = slice_rows(tag + "before", source, 0, visual_start)
            combined = concat(tag + "leading", before, combined, visual_start, visual_rows)
        end = visual_start + visual_rows
        if end < rows:
            after = slice_rows(tag + "after", source, end, rows - end)
            combined = concat(tag + "joined", combined, after, end, rows - end)
        return combined

    def join_rows(tag, strips):
        # Pairwise concatenation avoids recopying the full prefix for each tile.
        level = 0
        while len(strips) > 1:
            joined = []
            for i in range(0, len(strips) - 1, 2):
                (a, na), (b, nb) = strips[i:i + 2]
                joined.append((concat(f"{tag}{level}_{i}", a, b, na, nb), na + nb))
            if len(strips) % 2:
                joined.append(strips[-1])
            strips, level = joined, level + 1
        return strips[0][0]

    embeddings = "external:hidden"
    if token_input:
        del shapes["hidden"], bindings["hidden"]
        shapes["input_token_rows"] = {"shape": [rows]}
        bindings["input_token_rows"] = "input_token_rows"
        embeddings = slot("token_embeddings", rows)
        ops.append(bf16_weight_lookup(embeddings, "external:input_token_rows", embeddings, vocab, rows, width,
                                      "model.text_model.embed_tokens.weight"))
        if visual_rows:
            image = "external:" + slot("image_prefix", visual_rows)
            embeddings = splice("prefix__", embeddings, image)
    previous = scale("scaled_embeddings", embeddings, rows, 12)
    external = {"cosine", "sine", "ranges"}
    per_layer = {"positioned_k", "v", "past_key", "past_value"}
    for layer in range(layers):
        tag = f"layer_{layer}__" if layer else ""
        if layer:
            base = granite_docling_text_block_circuit(
                rows, width, heads, kv_heads, inner, layer=layer, past_rows=past_rows,
            )
            layer_ops = base["block_types"]["block"]["body"]["ops"]
            for key, shape in base["activation_buffers"].items():
                if key in external | {"hidden"}:
                    continue
                storage = tag + key if key in per_layer else key
                shapes.setdefault(storage, shape)
                bindings[tag + key] = storage
        else:
            layer_ops = first

        def resolve(source):
            if source == "external:hidden":
                return previous
            if source.startswith("external:"):
                key = source.removeprefix("external:")
                return source if key in external else "external:" + tag + key
            return tag + source

        for op in layer_ops:
            ports = op["graph_slots"]
            ops.append({**op, "id": tag + op["id"], "graph_slots": {
                "inputs": {port: resolve(src) for port, src in ports["inputs"].items()},
                "outputs": {port: tag + dst for port, dst in ports["outputs"].items()},
            }})
        previous = tag + "output"
        if visual_rows and layer < 3:
            previous = inject(layer, previous)
    last = slice_rows("last_hidden", previous, rows - 1, 1)
    ops.append(_op("rmsnorm_rows_bf16_checked", "final_norm", {"input": last},
                   {"output": slot("final_norm", 1)}, {"M": 1, "K": width, "epsilon": 1e-5},
                   {"input_elements": width, "gamma_elements": width, "output_elements": width,
                    "work_elements": 2 * width, "rows": 1, "width": width},
                   gamma="model.text_model.norm.weight"))
    ops.append(_projection("final_norm", slot("vocab_unscaled", 1, vocab), 1, width, vocab,
                           "model.text_model.embed_tokens", bias=False))
    ops.append(_op("scale_bf16_checked", "vocab_scaled", {"input": "vocab_unscaled"},
                   {"out": slot("vocab_scaled", 1, vocab)}, {"N": vocab, "scale": 0.25},
                   {"elements": vocab}, kernel="scale_scalar_f32_bf16_checked"))
    ops.append(_op("widen_bf16_checked", "logits", {"input": "vocab_scaled"},
                   {"out": slot("logits", 1, vocab)}, {"N": vocab}, {"elements": vocab}))
    return graph
