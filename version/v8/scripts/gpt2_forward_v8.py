"""Bounded, unpadded GPT-2 prefill with learned positions and a tied LM head.

Token and position IDs and the two-range causal mask are external int32 ports.
All transformer arithmetic runs through checked generated operations.
"""

import math
from pathlib import Path

from jsonschema import Draft202012Validator

from version.v8.scripts.strict_json_v8 import load_unique_json
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear, linear_fp64_contract

CONFIG = Draft202012Validator({
    "type": "object",
    "required": ["model_type", "activation_function", "n_embd", "n_head", "n_layer",
                 "vocab_size", "n_positions", "layer_norm_epsilon"],
    "properties": {
        "model_type": {"const": "gpt2"},
        "activation_function": {"const": "gelu_new"},
        "add_cross_attention": {"const": False},
        "reorder_and_upcast_attn": {"const": False},
        "scale_attn_weights": {"const": True},
        "scale_attn_by_inverse_layer_idx": {"const": False},
        "tie_word_embeddings": {"const": True},
    },
})


def build_circuit(config, tokens):
    """Declare the graph and publisher tensor views (source, slice, transpose)."""
    if not CONFIG.is_valid(config):
        raise ValueError("expected tied GPT-2 with standard scaled attention and GELU-new")
    c, h, depth, v, p = (config[k] for k in ("n_embd", "n_head", "n_layer",
                                             "vocab_size", "n_positions"))
    t, i, eps = tokens, config.get("n_inner"), config["layer_norm_epsilon"]
    if i is None and type(c) is int:
        i = 4*c
    if (any(type(n) is not int or not 1 <= n < 2**31 for n in (t, i, c, h, depth, v, p))
            or t > p or c % h or type(eps) not in (int, float)
            or not math.isfinite(eps) or eps <= 0):
        raise ValueError("invalid decoder geometry or epsilon")
    g = Graph("gpt2_forward", t, c, h, i)
    rules = load_unique_json(Path(__file__).resolve().parents[1] /
                             "circuits/shared/gpt2_forward_contracts.json")
    rules["linear_rows_checked"] = linear_fp64_contract()
    g.circuit["required_numerical_contracts"] = rules
    g.buffers.clear()
    views = {}
    for name, table, count in (("word", "transformer.wte.weight", v),
                               ("position", "transformer.wpe.weight", p)):
        ids = name + "_ids"
        g.buffers[ids] = {"shape": [t]}
        g.op(name, "embedding_lookup_token_major_checked", "audio_text_embedding_token_major_f32",
             {"ids": "external:" + ids}, c,
             dict(id_elements=t, table_elements=count*c, vocabulary=count, channels=c,
                  table_stride=c, output_elements=t*c, tokens=t, output_stride=c),
             refs={"table": g.weight(table, count, c)}, T=t, V=count, C=c)
    g.buffers["ranges"] = {"shape": [t, 4]}
    g.add("embedded", "word", "position", c)
    x = "embedded"

    def conv1d(name, source, k, n, key, part=None):
        # Publisher Conv1D stores [in, out]. Split fused QKV along its output axis.
        local = key if part is None else key + "." + str(part)
        g.project(name, source, k, n, local)
        views[local + ".weight"] = (key + ".weight", part, True)
        views[local + ".bias"] = (key + ".bias", part, False)

    for layer in range(depth):
        stem, prefix = f"layer_{layer}_", f"transformer.h.{layer}."
        g.norm(stem + "norm1", x, c, prefix + "ln_1", epsilon=eps)
        qkv = {role: stem + role for role in ("query", "key", "value")}
        for part, name in enumerate(qkv.values()):
            conv1d(name, stem + "norm1", c, c, prefix + "attn.c_attn", part)
        g.op(stem + "context", "attention_ranges_checked", "attention_ranges_checked_f32",
             dict(qkv, ranges="external:ranges"), c,
             dict(query_elements=t*c, key_elements=t*c, value_elements=t*c,
                  output_elements=t*c, scratch_elements=t*c+t, range_elements=4*t,
                  query_tokens=t, memory_tokens=t, heads=h, kv_heads=h, head_dim=c//h),
             Q=t, S=t, H=h, G=h, D=c//h, X=t*c+t, scale=(c//h)**-0.5)
        conv1d(stem + "attn", stem + "context", c, c, prefix + "attn.c_proj")
        g.add(stem + "skip", x, stem + "attn", c)
        g.norm(stem + "norm2", stem + "skip", c, prefix + "ln_2", epsilon=eps)
        conv1d(stem + "up", stem + "norm2", c, i, prefix + "mlp.c_fc")
        g.op(stem + "gelu", "gelu", "gelu_rows_tanh_checked_f32", {"input": stem + "up"}, i,
             dict(gelu_input_elements=t*i, gelu_input_stride=i, gelu_output_elements=t*i,
                  gelu_output_stride=i, gelu_scratch_elements=t*i, gelu_rows=t, gelu_channels=i),
             M=t, C=i, Q=t*i)
        conv1d(stem + "down", stem + "gelu", i, c, prefix + "mlp.c_proj")
        x = stem + "output"
        g.add(x, stem + "skip", stem + "down", c)
    g.norm("hidden", x, c, "transformer.ln_f", epsilon=eps)
    head = linear("logits", "hidden", "logits", c, v, t, "transformer.wte")
    head.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
    del head["weight_refs"]["bias"], head["params"]["call_constants"]["linear_bias_elements"]
    g.buffers["logits"] = {"shape": [t, v]}
    g.ops.append(head)
    source = dict(model=g.circuit["name"], arch=g.circuit["name"], num_layers=1,
                  embed_dim=c, num_heads=h, num_kv_heads=h, head_dim=c//h, intermediate_size=i,
                  context_length=t, max_seq_len=t, vocab_size=v, epsilon=eps,
                  activation_buffer_dtypes=dict(word_ids="i32", position_ids="i32", ranges="i32"))
    return g.finish(), source, {k: views.get(k, (k, None, False)) for k in g.weights}


def compile_checkpoint(folder, checkpoint, tokens, **policy):
    """Stream SafeTensors into a checked graph and initialize fixed causal inputs.

    Fill the int32 word_ids port before invoking the native entry. The arena
    retains position_ids and ranges across runs of the same sequence length.
    """
    from version.v8.scripts.convert_safetensors_to_bump_v8 import dense_checkpoint_reader, is_causal_triangle
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    config = load_unique_json(checkpoint / "config.json")
    graph, source, views = build_circuit(config, tokens)
    names, read = dense_checkpoint_reader(checkpoint)
    # GPT2Model and GPT2LMHeadModel publish different roots. Select one
    # complete namespace before loading any tensor, never per-key fallbacks.
    roots = [root for root in ("", "transformer.") if root + "wte.weight" in names]
    if len(roots) != 1:
        raise ValueError("expected a single token embedding namespace")
    root = roots[0]
    views = {key: (root + name.removeprefix("transformer."), part, transpose)
             for key, (name, part, transpose) in views.items()}
    # Older exports persist a deterministic triangular attention buffer per block.
    expected = {name for name, _, _ in views.values()}
    masks = {f"{root}h.{j}.attn.bias" for j in range(config["n_layer"])}
    if set(names) == expected | masks:
        n = config["n_positions"]
        for key in masks:
            mask = read(key, "F32")
            if not is_causal_triangle(mask, n):
                raise ValueError(f"invalid causal mask in {key}")
    elif set(names) != expected:
        raise ValueError("expected a complete tied GPT-2 checkpoint with one transformer namespace")

    def load(key):
        name, part, transpose = views[key]
        shape, storage = graph.weights[key]
        value = read(name, storage)
        physical = shape[::-1] if transpose else list(shape)
        if part is not None:
            physical[-1] *= 3
        if list(value.shape) != physical:
            raise ValueError(f"unexpected tensor shape for {name}")
        if part is not None:
            value = value[..., part*shape[0]:(part+1)*shape[0]]
        yield value.T if transpose else value

    bundle = compile_checked_weight_graph(folder, graph.circuit, None, graph.weights,
                                          source_config=source, weight_loader=load, **policy)
    _, _, view, _ = bundle
    positions = view("position_ids", "int32")
    positions[:] = range(tokens)
    ranges = view("ranges", "int32")
    ranges[:, 0] = 0
    ranges[:, 1:] = positions[:, None] + 1
    return bundle
