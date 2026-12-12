"""Connect one ZAYA decoder layer with explicit attention, router and residual state."""

from version.v8.scripts.build_zaya_cca_ingress_v8 import build_attention
from version.v8.scripts.build_zaya_router_v8 import build_router
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_row_norm


def build_layer(rows, *, prefix_rows=0, width=2048, heads=8, kv_heads=2, head_dim=128, rotary_dim=64,
                router_width=256, experts=16, expert_inner=2048, use_prior_state=False, epsilon=1e-5, packed=False, reference_arithmetic=False):
    if reference_arithmetic and not packed:
        raise ValueError("reference arithmetic requires checked packed projections")
    graph, config, weights = build_attention(
        rows, prefix_rows=prefix_rows, width=width, heads=heads, kv_heads=kv_heads,
        head_dim=head_dim, rotary_dim=rotary_dim, epsilon=epsilon, packed=packed,
        reference_arithmetic=reference_arithmetic,
    )
    router, router_config, router_weights = build_router(
        rows, width=width, router_width=router_width, experts=experts, expert_inner=expert_inner,
        use_prior_state=use_prior_state, epsilon=epsilon, packed=packed,
        reference_arithmetic=reference_arithmetic,
    )
    weights.update(router_weights)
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
    def router_buffer(name):
        outputs = {"prior_state", "router_state", "expert", "expert_output"}
        return name if name in outputs else "moe_" + name

    names = {key: router_buffer(key) for key in router["activation_buffers"] if key != "input"}
    for name, target in names.items():
        register(target, router_config["activation_buffer_dtypes"][name],
                 router["activation_buffers"][name]["shape"])

    def router_source(tensor):
        if tensor == "external:input":
            return "router_input"
        if tensor.startswith("external:"):
            return "external:" + names[tensor.removeprefix("external:")]
        return names[tensor]

    for node in router["block_types"]["block"]["body"]["ops"]:
        node["id"] = "moe_" + node["id"]
        slots = node["graph_slots"]
        slots["inputs"] = {port: router_source(tensor) for port, tensor in slots["inputs"].items()}
        slots["outputs"] = {port: names[tensor] for port, tensor in slots["outputs"].items()}
        ops.append(node)
    ops.append(residual("output", names["expert_output"], "post_attention", "mlp"))
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, weights
