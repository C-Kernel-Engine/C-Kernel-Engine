"""Bounded FP32 BLOOM prefill with per-head packed QKV and causal ALiBi.

Only unpadded token IDs are external. The causal bias and attention scale
are static geometry owned by the compiled bundle. The input and output
embedding table share the same storage.
"""
import math
from pathlib import Path

from jsonschema import Draft202012Validator

from version.v8.scripts.attention_positions_v8 import alibi_bias
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear, linear_fp64_contract
from version.v8.scripts.strict_json_v8 import load_unique_json


CONFIG = Draft202012Validator({
    "type": "object",
    "required": ["model_type"],
    "properties": {
        "model_type": {"const": "bloom"},
        "tie_word_embeddings": {"const": True},
        "apply_residual_connection_post_layernorm": {"const": False},
        "pretraining_tp": {"const": 1},
    },
})


def _dimension(config, *aliases):
    # BLOOM-560M uses n_embed and num_attention_heads. Transformers saves
    # the same dimensions as hidden_size and n_head in current exports.
    sizes = [config[key] for key in aliases if key in config]
    if not sizes or any(type(n) is not int or not 0 < n < 2**31 or n != sizes[0] for n in sizes):
        raise ValueError(f"invalid or contradictory {aliases[0]}")
    return sizes[0]


def build_circuit(config, tokens):
    """Describe an unpadded causal prefix and its tied vocabulary projection."""
    if not CONFIG.is_valid(config):
        raise ValueError("expected tied pre-norm BLOOM with unsplit projections")
    c = _dimension(config, "hidden_size", "n_embed")
    h = _dimension(config, "n_head", "num_attention_heads")
    layers = _dimension(config, "n_layer", "num_hidden_layers")
    vocab = _dimension(config, "vocab_size")
    eps = config.get("layer_norm_epsilon")
    if (c % h or type(tokens) is not int or tokens <= 0 or tokens*tokens*h >= 2**31
            or config.get("n_inner") not in (None, 4*c)
            or type(eps) not in (float, int) or not math.isfinite(eps) or eps <= 0):
        raise ValueError("invalid BLOOM geometry or normalization epsilon")
    t, d, inner = tokens, c//h, 4*c
    g = Graph("bloom_forward", t, c, h, inner)
    rules = load_unique_json(Path(__file__).resolve().parents[1] /
                             "circuits/shared/gpt2_forward_contracts.json")
    rules["linear_rows_checked"] = linear_fp64_contract()
    g.circuit["required_numerical_contracts"] = rules
    g.buffers.clear()
    g.buffers["word_ids"] = {"shape": [t]}
    block = g.circuit["block_types"]["block"]
    g.ops = block["header"]
    g.op("word", "embedding_lookup_token_major_checked", "audio_text_embedding_token_major_f32",
         {"ids": "external:word_ids"}, c,
         dict(id_elements=t, table_elements=vocab*c, vocabulary=vocab, channels=c,
              table_stride=c, output_elements=t*c, tokens=t, output_stride=c),
         refs={"table": g.weight("word_embeddings.weight", vocab, c)}, T=t, V=vocab, C=c)
    g.norm("embedded", "word", c, "word_embeddings_layernorm", epsilon=eps)
    g.op("alibi", "tensor_constant", "tensor_constant_f32_checked", {}, t*h, {},
         refs={"data": g.weight("causal_bias", t, t, h)}, data_n=t*t*h, output_n=t*t*h)
    g.weight("query_scale", c)
    state = "embedded"
    g.ops = block["body"]["ops"]
    for layer in range(layers):
        p, key = f"b{layer}_", f"h.{layer}."
        g.norm(p+"normalized", state, c, key+"input_layernorm", epsilon=eps)
        g.project(p+"qkv", p+"normalized", c, 3*c, key+"self_attention.query_key_value")
        # Each [token, head] contains adjacent Q, K and V slices.
        for j, role in enumerate(("query", "key", "value")):
            g.op(p+role, "column_slice_f32_checked", "column_slice_f32_checked",
                 {"input": p+"qkv"}, c,
                 dict(input_elements=t*3*c, output_elements=t*c, r=t*h, c=3*d, n=d, start=j*d),
                 R=t*h, C=3*d, N=d, START=j*d)
        # The checked attention provider adds its bias to an unscaled dot.
        g.op(p+"scaled", "channel_scale_rows_checked", "channel_scale_rows_checked_f32",
             {"input": p+"query"}, c,
             dict(input_elements=t*c, input_stride=c, scale_elements=c, output_elements=t*c,
                  output_stride=c, rows=t, channels=c), refs={"scale": "query_scale"}, R=t, C=c)
        g.op(p+"context", "attention_additive_bias_f32_checked", "attention_additive_bias_f32_checked",
             dict(query=p+"scaled", key=p+"key", value=p+"value", bias="alibi"), c,
             dict(query_elements=t*c, key_elements=t*c, value_elements=t*c, bias_elements=t*t*h,
                  output_elements=t*c, r=t, h=h, d=d), R=t, H=h, D=d)
        g.project(p+"attention", p+"context", c, c, key+"self_attention.dense")
        g.add(p+"skip", state, p+"attention", c)
        g.norm(p+"post", p+"skip", c, key+"post_attention_layernorm", epsilon=eps)
        g.project(p+"up", p+"post", c, inner, key+"mlp.dense_h_to_4h")
        g.op(p+"gelu", "gelu", "gelu_rows_tanh_checked_f32", {"input": p+"up"}, inner,
             dict(gelu_input_elements=t*inner, gelu_input_stride=inner, gelu_output_elements=t*inner,
                  gelu_output_stride=inner, gelu_scratch_elements=t*inner, gelu_rows=t, gelu_channels=inner),
             M=t, C=inner, Q=t*inner)
        g.project(p+"down", p+"gelu", inner, c, key+"mlp.dense_4h_to_h")
        state = p+"output"
        g.add(state, p+"skip", p+"down", c)

    g.ops = block["footer"]
    g.norm("hidden", state, c, "ln_f", epsilon=eps)
    head = linear("logits", "hidden", "logits", c, vocab, t, "word_embeddings")
    head.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
    del head["weight_refs"]["bias"], head["params"]["call_constants"]["linear_bias_elements"]
    g.buffers["logits"] = {"shape": [t, vocab]}
    g.ops.append(head)
    source = dict(model=g.circuit["name"], arch=g.circuit["name"], num_layers=1,
                  embed_dim=c, num_heads=h, num_kv_heads=h, head_dim=d, intermediate_size=inner,
                  context_length=t, max_seq_len=t, vocab_size=vocab, epsilon=eps,
                  activation_buffer_dtypes={"word_ids": "i32"})
    return g.finish(), source


def compile_checkpoint(folder, checkpoint, tokens, **policy):
    """Bind a single complete base or LM-head namespace to the generated entry."""
    from version.v8.scripts.convert_safetensors_to_bump_v8 import dense_checkpoint_reader, fp32_table
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    graph, source = build_circuit(load_unique_json(checkpoint / "config.json"), tokens)
    names, read = dense_checkpoint_reader(checkpoint)
    expected = graph.weights.keys() - {"causal_bias", "query_scale"}
    roots = [root for root in ("", "transformer.") if {root+k for k in expected} == names]
    if len(roots) != 1:
        raise ValueError("expected one complete tied BLOOM checkpoint namespace")

    def load(key):
        if key == "causal_bias":
            yield fp32_table(alibi_bias(tokens, source["num_heads"]))
        elif key == "query_scale":
            yield fp32_table([source["head_dim"]**-0.5] * source["embed_dim"])
        else:
            yield read(roots[0] + key, "F32")

    return compile_checked_weight_graph(folder, graph.circuit, None, graph.weights,
                                        source_config=source, weight_loader=load, **policy)
