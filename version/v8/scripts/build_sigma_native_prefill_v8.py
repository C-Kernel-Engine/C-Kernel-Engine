"""Build the clean-token encoder entry that supplies Sigma's read-only prefix K/V."""
from version.v8.scripts.build_sigma_bf16_denoiser_stack_v8 import build_circuit as encoder
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_weight_lookup


def build_circuit(rows, *, vocabulary=131072, **geometry):
    graph, config, schema = encoder(rows, vocabulary=vocabulary, readout=False, **geometry)
    graph["name"] = "sigma_native_clean_prefix"
    graph["native_entry"]["function"] = "ck_sigma_native_clean_prefix"
    width = config["embed_dim"]
    graph["activation_buffers"]["prefix_tokens"] = {"shape": [rows]}
    graph["activation_bindings"]["prefix_tokens"] = "prefix_tokens"
    config["activation_buffer_dtypes"]["prefix_tokens"] = "i32"
    schema["encoder.embed_tokens.weight"] = ([vocabulary, width], "BF16")
    ops = graph["block_types"]["block"]["body"]["ops"]
    for node in ops:
        inputs = node["graph_slots"]["inputs"]
        for port, source in inputs.items():
            if source == "external:input":
                inputs[port] = "input"
    ops.insert(0, bf16_weight_lookup(
        "prefix_token_lookup", "external:prefix_tokens", "input", vocabulary, rows, width,
        "encoder.embed_tokens.weight",
    ))
    return graph, config, schema
