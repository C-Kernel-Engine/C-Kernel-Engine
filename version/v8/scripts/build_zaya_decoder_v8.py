"""Declare the ZAYA token-to-logit stack and its caller-owned history buffers."""

from version.v8.scripts.build_zaya_decoder_layer_v8 import build_layer
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_row_norm, bf16_weight_lookup
from version.v8.scripts.checked_circuit_authoring_v8 import slice_bf16
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_decoder(rows, *, layers=40, vocab=262272, width=2048, prefix_rows=0, diffusion=False, draft_dtype="BF16", epsilon=1e-5, **geometry):
    if any(type(value) is not int or value < 1 for value in (rows, layers, vocab, width)):
        raise ValueError("invalid decoder geometry")
    if not diffusion and draft_dtype != "BF16":
        raise ValueError("packed drafts require diffusion")
    graph = projection_graph(rows, width, vocab)
    graph["name"] = "zaya_decoder"
    graph["native_entry"]["function"] = "ck_zaya_decoder"
    buffers, dtypes = {}, {}
    weights = {}
    shared = {"cosine", "sine", "ranges"}
    elements = rows * width

    def buffer(name, shape, dtype="bf16"):
        if name in buffers and (buffers[name]["shape"] != shape or dtypes[name] != dtype):
            raise ValueError(f"incompatible decoder buffer {name}")
        buffers[name] = {"shape": shape}
        dtypes[name] = dtype
        return name

    def node(name, provider, inputs, outputs, constants, *, refs=None, **symbols):
        return {
            "id": name, "op": provider, "kernel": provider, "returns_status": True, "weight_refs": refs or {},
            "graph_slots": {"inputs": inputs, "outputs": outputs},
            "params": {**symbols, "call_constants": constants},
        }

    token_table = "model.embed_tokens.weight"
    weights[token_table] = ([vocab, width], "BF16")
    buffer("prompt_ids", [rows], "i32")
    ops = [bf16_weight_lookup("embedding", "external:prompt_ids", buffer("embedding", [rows, width]),
                              vocab, rows, width, token_table)]
    embed_bias, embed_scale = "model.input_hidden_states_bias", "model.input_hidden_states_scale"
    weights[embed_bias] = weights[embed_scale] = ([width], "BF16")
    ops.extend((
        node("embed_biased", "bias_rows_bf16_checked", {"input": "embedding"},
             {"out": buffer("embed_biased", [rows, width])}, {"elements": elements, "bias_elements": width},
             refs={"bias": embed_bias}, N=elements, D=width),
        node("embed_scaled", "scale_rows_bf16_checked", {"input": "embed_biased"},
             {"out": buffer("embed_scaled", [rows, width])}, {"elements": elements, "gain_elements": width},
             refs={"weight": embed_scale}, N=elements, D=width),
        node("embed_residual", "cast_bf16_f32_checked", {"input": "embed_scaled"},
             {"output": buffer("embed_residual", [rows, width], "fp32")}, {"count": elements}, N=elements),
    ))

    carry, router_state = "embed_residual", None
    for layer_index in range(layers):
        layer, layer_config, schema = build_layer(rows, prefix_rows=prefix_rows, width=width, epsilon=epsilon,
                                       canvas=16 if diffusion else 0, use_prior_state=layer_index > 0, **geometry)
        weight_prefix = f"model.layers.{layer_index}."
        scope = f"layer_{layer_index}__"
        weights.update({weight_prefix + key: spec for key, spec in schema.items()})
        for name, spec in layer["activation_buffers"].items():
            if name not in ("hidden", "prior_state"):
                buffer(name if name in shared else scope + name, spec["shape"],
                       layer_config["activation_buffer_dtypes"][name])

        def source(tensor):
            if tensor == "external:hidden":
                return carry
            if tensor == "external:prior_state":
                return router_state
            if tensor.startswith("external:"):
                name = tensor.removeprefix("external:")
                return tensor if name in shared else "external:" + scope + name
            return scope + tensor

        for original in layer["block_types"]["block"]["body"]["ops"]:
            slots = original["graph_slots"]
            ops.append({
                **original, "id": scope + original["id"],
                "weight_refs": {port: weight_prefix + key for port, key in original.get("weight_refs", {}).items()},
                "graph_slots": {
                    "inputs": {port: source(tensor) for port, tensor in slots["inputs"].items()},
                    "outputs": {port: scope + tensor for port, tensor in slots["outputs"].items()},
                },
            })
        carry, router_state = scope + "output", scope + "router_state"

    ops.append(node("readout_input", "cast_f32_bf16_checked", {"input": carry},
                    {"output": buffer("readout_input", [rows, width])}, {"count": elements}, N=elements))
    norm = "model.norm.weight"
    weights[norm] = ([width], "BF16")

    def readout(start, count, table, stem, output):
        hidden = buffer(stem + "_hidden", [count, width])
        normalized = buffer(stem + "_norm", [count, width])
        ops.append(slice_bf16(hidden, "readout_input", elements, start * width, count * width))
        ops.append(bf16_row_norm(normalized, hidden, normalized, count, width, epsilon,
                                 "rmsnorm_rows_bf16_checked", norm))
        precision = weights[table][1]
        if precision != "BF16":
            from version.v8.scripts.packed_draft_projection_v8 import packed_draft_ops
            ops.extend(packed_draft_ops(count, width, vocab, precision, normalized, table, output, buffer))
            return
        project = projection_graph(count, width, vocab)["block_types"]["block"]["body"]["ops"][0]
        project.update(id=output, weight_refs={"weight": table}, graph_slots={
            "inputs": {"input": normalized}, "outputs": {"output": buffer(output, [count, vocab])}})
        ops.append(project)

    if diffusion:
        graph["name"] = "zaya_single_forward"
        graph["native_entry"]["function"] = "ck_zaya_single_forward"
        draft = "diffusion_output_layer.weight"
        weights[draft] = ([vocab, width], draft_dtype)
        readout(rows - 24, 8, token_table, "final", "readout_logits")
        readout(rows - 16, 16, draft, "canvas", "draft_logits")
    else:
        readout(rows - 1, 1, token_table, "final", "readout_logits")
    graph["block_types"]["block"]["body"]["ops"] = ops
    graph["activation_buffers"] = buffers
    graph["activation_bindings"] = {key: key for key in buffers}
    config = {
        "num_layers": 1, "embed_dim": width, "intermediate_size": width,
        "num_heads": 1, "num_kv_heads": 1, "head_dim": width,
        "context_length": rows, "max_seq_len": rows, "vocab_size": vocab,
        "activation_buffer_dtypes": dtypes,
    }
    return graph, config, weights
