"""Lower a bounded REKI action-expert pass with explicit cache and VLM inputs."""

from version.v8.scripts.build_reki_adaptive_norm_v8 import build_circuit as adaptive_norm
from version.v8.scripts.build_reki_adaptive_norm_v8 import build_mlp_circuit
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph
from version.v8.scripts.reki_projection_layout_v8 import declare_projection


def build_circuit(rows, register_rows, prior_rows, source_rows, *, width, source_width,
                  heads, inner, rotary_dim, layers, packed_projections=False):
    geometry = (rows, register_rows, prior_rows, source_rows, width, source_width, heads, inner, rotary_dim, layers)
    if (any(type(n) is not int for n in geometry)
            or min(rows, source_rows, width, source_width, heads, inner, rotary_dim, layers) < 1
            or not 0 <= register_rows < rows or not 0 <= prior_rows <= 96
            or max(rows, source_rows, width, source_width) > 4096 or inner > 16384 or layers > 32
            or width % heads or rotary_dim % 2 or rotary_dim > width // heads):
        raise ValueError("invalid action-expert stack geometry")
    dim = width // heads
    graph = projection_graph(rows, width, width)
    graph["name"] = "reki_action_stack"
    graph["native_entry"]["function"] = "ck_reki_action_stack"
    graph["activation_buffers"].clear()
    graph["activation_bindings"].clear()
    ops, weights, dtypes = [], {}, {}

    def buffer(name, shape, dtype="bf16"):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        dtypes[name] = dtype

    def external(name, shape, dtype="bf16"):
        buffer(name, shape, dtype)
        return "external:" + name

    def add(name, provider, inputs, outputs, params, weight_refs=None, *, op=None):
        node = {
            "id": name, "op": op or provider, "kernel": provider, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": outputs}, "params": params,
        }
        if weight_refs:
            node["weight_refs"] = weight_refs
        ops.append(node)

    def project(name, data, count, incoming, outgoing, weight):
        fragment = projection_graph(count, incoming, outgoing)
        node = fragment["block_types"]["block"]["body"]["ops"][0]
        weights[weight] = ([outgoing, incoming], "BF16")
        buffer(name, [count, outgoing])
        add(name, node["kernel"], {"input": data}, {"output": name}, node["params"], {"weight": weight})
        return name

    def pointwise(provider, name, left, right):
        count = rows * width
        buffer(name, [rows, width])
        add(name, provider, {"left": left, "right": right}, {"out": name},
            {"N": count, "call_constants": {"elements": count}})
        return name

    def normalize(prefix, data, weight):
        node = adaptive_norm(rows, width, register_rows)[0]["block_types"]["block"]["body"]["ops"][0]
        output, gate = prefix + ".norm", prefix + ".gate"
        buffer(output, [rows, width])
        buffer(gate, [rows, width])
        weights[weight] = ([width], "BF16")
        modulation = external(prefix + ".modulation", [3, width])
        add(output, node["kernel"], {"input": data, "modulation": modulation},
            {"output": output, "gate": gate}, node["params"], {"register_weight": weight})
        return output, gate

    def head_norm(name, data, count, weight):
        elements = count * width
        weights[weight] = ([dim], "BF16")
        buffer(name, [count, width])
        add(name, "rmsnorm_rows_centered_single_round_bf16_checked", {"input": data},
            {"output": name}, {
                "M": count * heads, "K": dim, "epsilon": 1e-6, "call_constants": {
                    "input_elements": elements, "gamma_elements": dim, "output_elements": elements,
                    "work_elements": elements + dim, "rows": count * heads, "width": dim,
                },
            }, {"gamma": weight}, op="rmsnorm_rows_bf16_checked")
        return name

    def rotate(name, data, count, tables):
        elements = count * width
        buffer(name, [count, width])
        add(name, "rope_split_tables_bf16_checked",
            {"input": data, "cosine": tables[0], "sine": tables[1]}, {"out": name}, {
                "T": count, "H": heads, "D": dim, "U": rotary_dim, "call_constants": {
                    "tokens": count, "heads": heads, "dim": dim, "rotary_dim": rotary_dim,
                    "elements": elements, "table_elements": count * (rotary_dim // 2),
                },
            })
        return name

    def combine(name, left, right):
        tail = rows * width
        past = prior_rows * width
        sizes = {"left": past, "right": tail, "out": past + tail}
        buffer(name, [prior_rows + rows, width])
        op = "concat_features_bf16_checked"
        add(name, op, {"left": left, "right": right}, {"out": name},
            {"R": 1, "A": past, "B": tail, "C": past + tail, "call_constants": {
                "rows": 1, **{side + "_width": n for side, n in sizes.items()},
                **{side + "_elements": n for side, n in sizes.items()},
            }})
        return name

    def attention(name, q, k, v, ranges, memory_rows):
        workspace = rows * width + memory_rows
        buffer(name, [rows, width])
        add(name, "attention_ranges_checked_bf16_math",
            {"query": q, "key": k, "value": v, "ranges": ranges}, {"output": name}, {
                "Q": rows, "S": memory_rows, "H": heads, "G": heads, "D": dim,
                "X": workspace, "scale": dim ** -0.5, "call_constants": {
                    "query_elements": rows * width, "key_elements": memory_rows * width,
                    "value_elements": memory_rows * width, "output_elements": rows * width,
                    "scratch_elements": workspace, "range_elements": rows * 4,
                    "query_tokens": rows, "memory_tokens": memory_rows,
                    "heads": heads, "kv_heads": heads, "head_dim": dim,
                },
            }, op="attention_ranges_bf16_output_only")
        return name

    def tables(label, count):
        return tuple(external(f"{label}_{port}", [count, rotary_dim // 2]) for port in ("cos", "sin"))

    hidden = external("input", [rows, width])
    features = external("vlm", [source_rows, source_width])
    self_pe = tables("self", rows)
    prior_pe = tables("prior", prior_rows) if prior_rows else ()
    cross_pe = tables("cross", rows)
    source_pe = tables("source", source_rows)
    self_ranges = external("self_ranges", [rows, 4], "i32")
    cross_ranges = external("cross_ranges", [rows, 4], "i32")
    mlp, _, mlp_weights = build_mlp_circuit(rows, width, register_rows, inner)
    mlp_ops = mlp["block_types"]["block"]["body"]["ops"]

    for layer in range(layers):
        prefix = f"layers.{layer}."
        for tag, context, count, pe, ranges, norm_role in (
            ("self_attn", None, rows, self_pe, self_ranges, "input_layernorm"),
            ("cross_attn", features, source_rows, cross_pe, cross_ranges, "cross_attn_layernorm"),
        ):
            p = prefix + tag
            norm, gate = normalize(p, hidden, prefix + norm_role + ".register_weight")

            def qkv(role, data, length, incoming):
                return project(f"{p}.{role}_proj", data, length, incoming, width, f"{p}.{role}_proj.weight")

            query = qkv("q", norm, rows, width)
            query = head_norm(p + ".q_norm", query, rows, p + ".q_norm.weight")
            query = rotate(p + ".q_rot", query, rows, pe)
            incoming = source_width if context else width
            key = qkv("k", context or norm, count, incoming)
            key = head_norm(p + ".k_norm", key, count, p + ".k_norm.weight")
            key = rotate(p + ".k_rot", key, count, source_pe if context else self_pe)
            value = qkv("v", context or norm, count, incoming)
            if context is None and prior_rows:
                prior_key = external(p + ".prior_k", [prior_rows, width])
                prior_value = external(p + ".prior_v", [prior_rows, width])
                prior_key = rotate(p + ".prior_rot", prior_key, prior_rows, prior_pe)
                key = combine(p + ".memory_k", prior_key, key)
                value = combine(p + ".memory_v", prior_value, value)
                count += prior_rows
            attended = attention(p + ".context", query, key, value, ranges, count)
            projected = project(p + ".out", attended, rows, width, width, p + ".o_proj.weight")
            gated = pointwise("mul_bf16_checked", p + ".gated", gate, projected)
            hidden = pointwise("add_bf16_checked", p + ".residual", hidden, gated)

        def layer_weight(name):
            if name == "register_weight":
                return prefix + "post_attention_layernorm.register_weight"
            return prefix + name

        mlp_prefix = prefix + "ff."
        for name, data in mlp["activation_buffers"].items():
            if name != "input":
                buffer(mlp_prefix + name, data["shape"])
        for name, spec in mlp_weights.items():
            weights[layer_weight(name)] = spec
        for node in mlp_ops:
            slots = node["graph_slots"]
            mapping = {"external:input": hidden, "external:modulation": "external:" + mlp_prefix + "modulation"}
            add(mlp_prefix + node["id"], node["kernel"],
                {role: mapping.get(ref, mlp_prefix + ref) for role, ref in slots["inputs"].items()},
                {role: mlp_prefix + ref for role, ref in slots["outputs"].items()},
                node["params"],
                {role: layer_weight(ref) for role, ref in node.get("weight_refs", {}).items()}, op=node["op"])
        hidden = mlp_prefix + "output"

    if packed_projections:
        for node in ops:
            if node["op"] == "linear_rows_bf16_checked":
                declare_projection(node)
    graph["block_types"]["block"]["body"]["ops"] = ops
    config = {
        "num_layers": 1, "embed_dim": width, "num_heads": heads, "num_kv_heads": heads,
        "head_dim": dim, "intermediate_size": inner, "context_length": max(rows + prior_rows, source_rows),
        "activation_buffer_dtypes": dtypes,
    }
    return graph, config, weights


def fill_ranges(rows, register_rows, prior_rows, source_rows):
    """Visibility for compact past registers and a caller-provided valid VLM prefix."""
    if not 0 <= register_rows < rows or prior_rows < 0 or source_rows < 1:
        raise ValueError("invalid compact register attention ranges")
    end = prior_rows + rows
    own = [[0, prior_rows + register_rows, end, end]] * register_rows
    own += [[0, end, end, end]] * (rows - register_rows)
    return own, [[0, source_rows, source_rows, source_rows]] * rows
