"""Single-layer production-width probes. No model files and no runtime downloads."""

from version.v8.scripts.intellect4_preflight import (
    gguf,
    packed_layouts,
    router_circuit,
    stream_circuit,
)
from version.v8.scripts.intellect4_decode import geometry

ROLES = ("gate", "up", "down", "shared_gate", "shared_up", "shared_down")


def bank_graph(profile, layer, *, width=4096, inner=2048, slots=6, vocab=129280):
    """Map expert IDs to resident slots. Use slots=256 for a complete bank."""
    if not 6 <= slots <= 256 or width not in range(256, 4097, 256) or inner not in range(256, 2049, 256):
        raise ValueError("invalid bank geometry")
    graph, config, schema = router_circuit(layer, 1, width, 256, 6, vocab)
    formats = dict(packed_layouts())[profile][layer]
    graph["name"] = "intellect4_packed_bank"
    graph["native_entry"]["function"] = "ck_intellect4_packed_bank"
    for name, shape, dtype in (("lookup", [256], "i32"), ("output", [1, width], "fp32")):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype
    constants = dict(
        width=width,
        inner=inner,
        experts=256,
        slots=slots,
        top_k=6,
        lookup_elements=256,
        hidden_elements=width,
        ids_elements=6,
        routes_elements=6,
        output_elements=width,
    )
    params = dict(W=width, I=inner, S=slots, E=256, K=6, call_constants=constants)
    refs = {}
    for role, fmt in zip(ROLES, formats):
        kind = getattr(gguf, "GGML_TYPE_" + fmt.upper())
        k, n = (inner, width) if role.endswith("down") else (width, inner)
        size = n * gguf.ggml_row_bytes(kind, k) * (1 if role.startswith("shared") else slots)
        constants[role + "_type"] = kind
        constants[role + "_bytes"] = size
        params[role.upper() + "_BYTES"] = size
        suffix = role.replace("shared_", "") + ("_shexp" if role.startswith("shared") else "_exps")
        refs[role] = f"blk.{layer}.ffn_{suffix}.weight"
        # Preserve byte layout exactly. C revalidates the span against type and dimensions.
        schema[refs[role]] = ([size], "I8")
    graph["block_types"]["block"]["body"]["ops"].append(
        dict(
            id="bank",
            op="routed_packed_clamped_checked",
            kernel="routed_packed_clamped_checked_f32",
            returns_status=True,
            weight_refs=refs,
            params=params,
            graph_slots=dict(
                inputs=dict(
                    hidden="external:hidden",
                    ids="indices",
                    routes="route_weights",
                    lookup="external:lookup",
                ),
                outputs=dict(output="output"),
            ),
        )
    )
    return graph, config, schema


def attention_graph(ratio, capacity):
    const, dims = geometry(ratio, capacity, heads=64, dim=512, index_heads=64, index_dim=128, pairs=32)
    graph, config, _ = stream_circuit(1, 512)
    graph["name"] = "compressed_mx_attention"
    graph["native_entry"]["function"] = "ck_compressed_mx_attention"
    sizes = dict(
        position=1,
        queries=dims["Q"],
        features=dims["F"],
        cache=dims["C"],
        candidate=dims["C"],
        output=dims["O"],
    )
    graph["activation_buffers"] = {
        k: {"shape": [1, v] if k in ("queries", "features", "output") else [v]} for k, v in sizes.items()
    }
    graph["activation_bindings"] = {k: k for k in sizes}
    config["activation_buffer_dtypes"] = dict.fromkeys(sizes, "fp32")
    config["activation_buffer_dtypes"]["position"] = "i32"
    const.update({k + "_elements": v for k, v in sizes.items()}, params_elements=dims["P"])
    graph["block_types"]["block"]["body"]["ops"] = [
        dict(
            id="attend",
            op="compressed_window_step_mx_checked",
            kernel="compressed_window_step_mx_checked_f32",
            returns_status=True,
            params=dict(dims, call_constants=const),
            weight_refs=dict(params="params"),
            graph_slots=dict(
                inputs={k: "external:" + k for k in ("position", "queries", "features", "cache")},
                outputs=dict(output="output", candidate="candidate"),
            ),
        )
    ]
    return graph, config, {"params": ([dims["P"]], "F32")}
