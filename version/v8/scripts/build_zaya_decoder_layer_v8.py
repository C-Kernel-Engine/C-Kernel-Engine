"""Connect one ZAYA decoder layer with explicit attention, router and residual state."""

from version.v8.scripts.build_zaya_cca_ingress_v8 import build_attention
from version.v8.scripts.build_zaya_router_v8 import build_router
from version.v8.scripts.checked_circuit_authoring_v8 import concat_bf16, slice_bf16
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_row_norm


def build_layer(rows, *, prefix_rows=0, width=2048, heads=8, kv_heads=2, head_dim=128, rotary_dim=64,
                router_width=256, experts=16, expert_inner=2048, use_prior_state=False, canvas=0, epsilon=1e-5, packed=False, reference_arithmetic=False):
    if reference_arithmetic and not packed:
        raise ValueError("reference arithmetic requires checked packed projections")
    graph, config, weights = build_attention(
        rows, prefix_rows=prefix_rows, width=width, heads=heads, kv_heads=kv_heads,
        head_dim=head_dim, rotary_dim=rotary_dim, epsilon=epsilon, packed=packed,
        reference_arithmetic=reference_arithmetic, canvas=canvas,
    )
    graph["name"] = "zaya_decoder_layer"
    graph["native_entry"]["function"] = "ck_zaya_decoder_layer"
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops[0]["graph_slots"]["inputs"]["input"] = "input"
    buffers = graph["activation_buffers"]
    dtypes = config["activation_buffer_dtypes"]
    elements = rows * width

    def register(name, dtype="bf16", shape=None):
        buffers[name] = {"shape": shape if shape is not None else [rows, width]}
        dtypes[name] = dtype
        return name

    def cast(name, source):
        return {
            "id": name, "op": "cast_f32_bf16_checked", "kernel": "cast_f32_bf16_checked", "returns_status": True,
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
            "params": {"N": elements, "call_constants": {"count": elements}},
        }

    def residual(name, branch, carry, stage):
        provider = "affine_residual_bf16_f32_checked"
        stem = f"post_{stage}_residual_scale."
        refs = {port: stem + key for port, key in (
            ("branch_bias", "hidden_states_bias"), ("branch_scale", "hidden_states_scale"),
            ("residual_bias", "residual_bias"), ("residual_scale", "residual_scale"),
        )}
        weights.update({key: ([width], "BF16") for key in refs.values()})
        return {
            "id": name, "op": provider, "kernel": provider, "returns_status": True,
            "graph_slots": {"inputs": {"branch": branch, "residual": carry},
                            "outputs": {"output": register(name, "fp32")}},
            "weight_refs": refs, "params": {"T": rows, "W": width, "call_constants": {
                "rows": rows, "width": width, "elements": elements,
            }},
        }

    register("hidden", "fp32")
    ops.insert(0, cast("input", "external:hidden"))
    ops.append(residual("post_attention", "attention_output", "external:hidden", "attention"))
    ops.append(cast(register("post_attention_bf16"), "post_attention"))
    norm = "post_attention_layernorm.weight"
    weights[norm] = ([width], "BF16")
    ops.append(bf16_row_norm("router_input", "post_attention_bf16", register("router_input"),
                             rows, width, epsilon, "rmsnorm_rows_bf16_checked", norm))

    def route(scope, start, count):
        router, router_config, router_weights = build_router(
            count, width=width, router_width=router_width, experts=experts, expert_inner=expert_inner,
            use_prior_state=use_prior_state, epsilon=epsilon, packed=packed,
            reference_arithmetic=reference_arithmetic,
        )
        weights.update(router_weights)
        names = {"external:input": "router_input", "external:prior_state": "external:prior_state"}
        if scope:
            for key, size in (("input", width), ("prior_state", router_width)):
                if key == "prior_state" and not use_prior_state:
                    continue
                name = register(scope + key, "bf16", [count, size])
                ops.append(slice_bf16(name, names["external:" + key], rows * size, start * size, count * size))
                names["external:" + key] = name
        for key, spec in router["activation_buffers"].items():
            if key == "input" or (scope and key == "prior_state"):
                continue
            target = key if key in ("prior_state", "router_state", "expert", "expert_output") else "moe_" + key
            names[key] = register(scope + target, router_config["activation_buffer_dtypes"][key], spec["shape"])
        for node in router["block_types"]["block"]["body"]["ops"]:
            node["id"] = scope + "moe_" + node["id"]
            slots = node["graph_slots"]
            for side in ("inputs", "outputs"):
                slots[side] = {port: names[tensor] for port, tensor in slots[side].items()}
            if scope == "candidate_" and node["kernel"] == "routed_swiglu_packed_bf16_checked":
                # A later proposal choosing the same expert must never change
                # an earlier token's choice of BF16 reduction partition.
                constants = node["params"]["call_constants"]
                constants["multi_row_pairs"] = constants["single_row_pairs"]
            ops.append(node)

    if canvas and packed:
        # Packed expert arithmetic depends on the number of rows routed to
        # each expert. Keep the prefix, candidates and canvas independent.
        prompt = rows - canvas - 7
        if use_prior_state:
            register("prior_state", "bf16", [rows, router_width])
        route("prefix_", 0, prompt)
        route("candidate_", prompt, 7)
        route("canvas_", prompt + 7, canvas)
        for key, size in (("router_state", router_width), ("expert_output", width)):
            joined = register("verify_" + key, "bf16", [prompt + 7, size])
            ops.append(concat_bf16(joined, "prefix_" + key, "candidate_" + key, prompt * size, 7 * size))
            register(key, "bf16", [rows, size])
            ops.append(concat_bf16(key, joined, "canvas_" + key, (prompt + 7) * size, canvas * size))
    else:
        route("", 0, rows)
    ops.append(residual("output", "expert_output", "post_attention", "mlp"))
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, weights
