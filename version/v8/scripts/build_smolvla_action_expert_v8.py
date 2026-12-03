"""Compose SmolVLA action denoising over a read-only, prepared VLM prefix."""

from version.v8.scripts.build_smolvla_action_ingress_v8 import build_circuit as ingress
from version.v8.scripts.build_smolvla_action_readout_v8 import build_circuit as readout
from version.v8.scripts.checked_circuit_authoring_v8 import linear

EXPERT = "model.vlm_with_expert.lm_expert"


def build_circuit(memory, *, rows=50, action_width=32, width=720, heads=15, kv_heads=5,
                  dim=64, inner=2048, depth=16, steps=10):
    """Bind explicit suffix rotary tables and key visibility for the prepared prefix."""
    if (any(type(n) is not int or not 1 <= n <= 4096
            for n in (memory, rows, action_width, width, heads, kv_heads, dim, inner, depth, steps))
            or dim % 2 or width % 2 or heads % kv_heads or depth > 32 or steps > 32):
        raise ValueError("invalid SmolVLA action expert geometry")
    graph, config, _ = ingress(rows, action_width, width)
    shape, types, ops, weights = {}, {}, [], {}
    q_width, kv_width = heads * dim, kv_heads * dim

    def buffer(name, dimensions, dtype="fp32"):
        shape[name] = {"shape": dimensions}
        types[name] = dtype

    for name, dimensions, dtype in (
        ("noise", [rows, action_width], "fp32"), ("dt", [1], "fp32"),
        ("local_cos", [rows, dim // 2], "fp32"), ("local_sin", [rows, dim // 2], "fp32"),
        ("absolute_cos", [rows, dim // 2], "fp32"), ("absolute_sin", [rows, dim // 2], "fp32"),
        ("self_ranges", [rows, 4], "i32"), ("cross_ranges", [rows, 4], "i32"),
    ):
        buffer(name, dimensions, dtype)

    def emit(name, dimensions, kind, provider, inputs, dims, constants, refs=None):
        buffer(name, dimensions)
        operation = {
            "id": name, "op": kind, "kernel": provider, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": {"output": name}},
            "params": {**dims, "call_constants": constants},
        }
        if refs:
            operation["weight_refs"] = refs
        ops.append(operation)

    def project(name, source, columns, output_width, tensor_rows, prefix):
        buffer(name, [tensor_rows, output_width])
        op = linear(name, source, name, columns, output_width, tensor_rows, prefix)
        op.update(op="linear_rows_checked_no_bias", kernel="linear_rows_checked_no_bias_f32")
        del op["weight_refs"]["bias"], op["params"]["call_constants"]["linear_bias_elements"]
        weights[prefix + ".weight"] = ([output_width, columns], "F32")
        ops.append(op)

    def norm(name, source, prefix):
        weights[prefix + ".weight"] = ([width], "F32")
        emit(name, [rows, width], "rmsnorm_rows_checked", "rmsnorm_rows_checked_f32", {"input": source},
             {"R": rows, "C": width, "eps": 1e-5},
             {"input_elements": rows * width, "input_stride": width, "gamma_elements": width,
              "output_elements": rows * width, "output_stride": width, "rows": rows, "width": width},
             {"gamma": prefix + ".weight"})

    def rotate(name, source, nheads, tables):
        elements = rows * nheads * dim
        emit(name, [rows, nheads * dim], "rope_split_rows_checked", "rope_split_rows_f32_checked",
             {"input": source, "cosine": f"external:{tables}_cos", "sine": f"external:{tables}_sin"},
             {"T": rows, "H": nheads, "D": dim},
             {"rotation_input_elements": elements, "rotation_output_elements": elements,
              "rotation_table_elements": rows * (dim // 2), "rotation_tokens": rows,
              "rotation_heads": nheads, "rotation_head_dim": dim})

    def concat(name, left, right):
        before, after = memory * kv_width, rows * kv_width
        emit(name, [memory + rows, kv_width], "concat_feature_rows_checked", "concat_feature_rows_checked_f32",
             {"left": left, "right": right}, {"R": 1, "L": before, "C": after, "J": before + after},
             {"left_elements": before, "right_elements": after, "output_elements": before + after,
              "rows": 1, "left_width": before, "right_width": after, "width": before + after})

    def add(name, left, right):
        emit(name, [rows, width], "add_rows_checked", "add_rows_checked_f32",
             {"left": left, "right": right}, {"N": rows * width},
             dict.fromkeys(("left_elements", "right_elements", "output_elements", "elements"), rows * width))

    def attach(fragment, prefix, bindings):
        child, child_config, child_weights = fragment
        weights.update(child_weights)
        for name, spec in child["activation_buffers"].items():
            if name not in bindings:
                buffer(prefix + name, spec["shape"], child_config["activation_buffer_dtypes"][name])
        for op in child["block_types"]["block"]["body"]["ops"]:
            op["id"] = prefix + op["id"]
            inputs = op["graph_slots"]["inputs"]
            for port, ref in inputs.items():
                key = ref.removeprefix("external:")
                inputs[port] = bindings.get(key, prefix + key)
            outputs = op["graph_slots"]["outputs"]
            op["graph_slots"]["outputs"] = {port: prefix + ref for port, ref in outputs.items()}
            ops.append(op)

    caches = []
    for layer in range(depth):
        prefix = f"prefix_{layer}."
        for kind in ("key", "value"):
            buffer(prefix + kind, [memory, kv_width])
        key, value = "external:" + prefix + "key", "external:" + prefix + "value"
        if layer % 2:
            namespace = f"{EXPERT}.layers.{layer}.self_attn"
            project(prefix + "projected_key", key, kv_width, kv_width, memory, namespace + ".k_proj")
            project(prefix + "projected_value", value, kv_width, kv_width, memory, namespace + ".v_proj")
            key, value = prefix + "projected_key", prefix + "projected_value"
        caches.append((key, value))

    current = "external:noise"
    for step in range(steps):
        prefix = f"step_{step}."
        buffer(prefix + "timestep", [1])
        attach(ingress(rows, action_width, width), prefix,
               {"actions": current, "timestep": "external:" + prefix + "timestep"})
        hidden = prefix + "suffix"
        for layer, (key, value) in enumerate(caches):
            scope = prefix + f"layer_{layer}."
            namespace = f"{EXPERT}.layers.{layer}"
            norm(scope + "norm1", hidden, namespace + ".input_layernorm")
            attention = namespace + ".self_attn."
            project(scope + "q", scope + "norm1", width, q_width, rows, attention + "q_proj")
            cross = bool(layer % 2)
            rotate(scope + "query", scope + "q", heads, "local" if cross else "absolute")
            if not cross:
                project(scope + "k", scope + "norm1", width, kv_width, rows, attention + "k_proj")
                project(scope + "v", scope + "norm1", width, kv_width, rows, attention + "v_proj")
                rotate(scope + "rotary_key", scope + "k", kv_heads, "absolute")
                concat(scope + "keys", key, scope + "rotary_key")
                concat(scope + "values", value, scope + "v")
                key, value = scope + "keys", scope + "values"
            tokens = memory if cross else memory + rows
            elements = rows * q_width
            emit(scope + "context", [rows, q_width], "attention_ranges_checked", "attention_ranges_checked_f32",
                 {"query": scope + "query", "key": key, "value": value,
                  "ranges": "external:cross_ranges" if cross else "external:self_ranges"},
                 {"Q": rows, "S": tokens, "H": heads, "G": kv_heads, "D": dim,
                  "X": elements + tokens, "scale": dim ** -0.5},
                 {"query_elements": elements, "key_elements": tokens * kv_width,
                  "value_elements": tokens * kv_width, "output_elements": elements,
                  "scratch_elements": elements + tokens, "range_elements": rows * 4,
                  "query_tokens": rows, "memory_tokens": tokens, "heads": heads,
                  "kv_heads": kv_heads, "head_dim": dim})
            project(scope + "attention", scope + "context", q_width, width, rows, attention + "o_proj")
            add(scope + "residual", hidden, scope + "attention")
            norm(scope + "norm2", scope + "residual", namespace + ".post_attention_layernorm")
            for kind in ("gate", "up"):
                project(scope + kind, scope + "norm2", width, inner, rows, namespace + ".mlp." + kind + "_proj")
            emit(scope + "activated", [rows, inner], "silu_mul_rows_checked", "silu_mul_rows_checked_f32",
                 {"gate": scope + "gate", "up": scope + "up"}, {"N": rows * inner},
                 dict.fromkeys(("gate_elements", "up_elements", "output_elements", "elements"), rows * inner))
            project(scope + "down", scope + "activated", inner, width, rows, namespace + ".mlp.down_proj")
            hidden = scope + "output"
            add(hidden, scope + "residual", scope + "down")
        norm(prefix + "normalized", hidden, EXPERT + ".norm")
        attach(readout(rows, action_width, width), prefix,
               {"normalized_suffix": prefix + "normalized", "current_action": current, "dt": "external:dt"})
        current = prefix + "next_action"

    graph["name"] = "smolvla_action_expert"
    graph["native_entry"]["function"] = "ck_smolvla_action_expert"
    graph["activation_buffers"] = shape
    graph["activation_bindings"] = {name: name for name in shape}
    graph["block_types"]["block"]["body"]["ops"] = ops
    config.update(context_length=memory + rows, max_seq_len=memory + rows, activation_buffer_dtypes=types)
    return graph, config, weights
