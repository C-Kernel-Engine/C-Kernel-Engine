"""Checked, unpadded ModernBERT encoder with learned token lookup and mean readout.

The static graph owns layer scheduling, both rotary tables, packed QKV and GeGLU.
The caller supplies exactly one sequence via the int32 word_ids port.
"""
import math

from jsonschema import Draft202012Validator

from version.v8.scripts.attention_positions_v8 import visibility_ranges
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear, linear_fp64_contract
from version.v8.scripts.strict_json_v8 import load_unique_json


ENCODER_CONFIG = Draft202012Validator({
    "type": "object",
    "required": ["model_type", "hidden_activation"],
    "properties": {
        "model_type": {"const": "modernbert"},
        "hidden_activation": {"const": "gelu"},
        "attention_bias": {"const": False},
        "mlp_bias": {"const": False},
        "norm_bias": {"const": False},
        "is_decoder": {"const": False},
        "add_cross_attention": {"const": False},
    },
})


def _schedule(config, depth):
    # Legacy exports use a period. Newer configs declare each layer explicitly.
    kinds = ("full_attention", "sliding_attention")
    schedule = config.get("layer_types")
    if schedule is None:
        period = config.get("global_attn_every_n_layers", 3)
        if type(period) is not int or period <= 0:
            raise ValueError("invalid attention period")
        schedule = ["sliding_attention" if index % period else "full_attention" for index in range(depth)]
    if (not isinstance(schedule, list) or len(schedule) != depth
            or any(kind not in kinds for kind in schedule)):
        raise ValueError("invalid attention schedule")
    tables = config.get("rope_parameters", {})
    if (not isinstance(tables, dict) or set(tables) - set(kinds)
            or config.get("rope_scaling") is not None):
        raise ValueError("expected default local and global rotary tables")
    theta = {}
    for kind, key, default in zip(kinds, ("global_rope_theta", "local_rope_theta"), (160000., 10000.)):
        if kind not in schedule:
            continue
        options = tables.get(kind, {})
        if (not isinstance(options, dict) or set(options) - {"rope_type", "rope_theta"}
                or options.get("rope_type", "default") != "default"):
            raise ValueError("unsupported rotary scaling")
        base = options.get("rope_theta", config.get(key, default))
        if type(base) not in (int, float) or not math.isfinite(base) or base <= 0:
            raise ValueError("invalid rotary frequency base")
        theta[kind] = base
    return schedule, theta


def encoder(config, tokens, *, projection_dtype="BF16"):
    """Declare FP32 activations with BF16 or FP32 projection storage."""
    if not ENCODER_CONFIG.is_valid(config) or projection_dtype not in ("BF16", "F32"):
        raise ValueError("expected a bias-free ModernBERT GELU encoder and BF16 or F32 projections")
    t = tokens
    c, h, i, n, v, maximum, window = (config.get(k) for k in (
        "hidden_size", "num_attention_heads", "intermediate_size", "num_hidden_layers",
        "vocab_size", "max_position_embeddings", "local_attention"))
    eps = config.get("norm_eps", 1e-5)
    if (any(type(x) is not int or not 0 < x < 2**31 for x in (t, c, h, i, n, v, maximum, window))
            or t > maximum or c % (2*h) or window % 2
            or type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0):
        raise ValueError("invalid encoder geometry or layer norm epsilon")
    schedule, theta = _schedule(config, n)
    d = c // h
    half = d // 2
    g = Graph("modernbert_encoder", t, c, h, i)
    g.circuit["contract"]["runtime_invariants"].update(rotary_bases=theta, local_radius=window//2)
    if projection_dtype == "F32":
        g.circuit["required_numerical_contracts"] = {"linear_rows_checked": linear_fp64_contract()}
    g.buffers.clear()
    g.buffers["word_ids"] = {"shape": [t]}
    types = {"word_ids": "i32"}
    g.op("word", "embedding_lookup_token_major_checked", "audio_text_embedding_token_major_f32",
         {"ids": "external:word_ids"}, c, dict(id_elements=t, table_elements=v*c, vocabulary=v,
         channels=c, table_stride=c, output_elements=t*c, tokens=t, output_stride=c),
         refs={"table": g.weight("embeddings.tok_embeddings.weight", v, c)}, T=t, V=v, C=c)

    def norm(name, source, key):
        g.norm(name, source, c, key, epsilon=eps)
        del g.weights[key + ".bias"]
        g.ops[-1]["weight_refs"]["beta"] = g.weight(f"zeros_{c}", c)

    def project(name, source, k, width, key):
        weight = key + ".weight"
        g.weights[weight] = ([width, k], projection_dtype)
        refs = {"weight": weight, "bias": g.weight(f"zeros_{width}", width)}
        if projection_dtype == "F32":
            op = linear(name, source, name, k, width, t, key)
            op["weight_refs"] = refs
            g.ops.append(op)
            g.buffers[name] = {"shape": [t, width]}
        else:
            stage = (k+t)*width
            g.op(name, "linear_rows_checked", "linear_rows_bf16_weight_checked_f32",
                 {"input": source}, width, dict(linear_rows=t, linear_input_channels=k,
                 linear_output_channels=width, linear_input_elements=t*k, linear_weight_elements=k*width,
                 linear_bias_elements=width, linear_output_elements=t*width, stage_elements=stage),
                 refs=refs, M=t, K=k, N=width, X=stage)

    def split(source, width, names):
        packed = width*len(names)
        for j, name in enumerate(names):
            g.op(name, "column_slice_f32_checked", "column_slice_f32_checked", {"input": source}, width,
                 dict(input_elements=t*packed, output_elements=t*width, r=t, c=packed, n=width,
                      start=j*width), R=t, C=packed, N=width, START=j*width)

    norm("embedding", "word", "embeddings.norm")
    g.op("zeros", "tensor_constant", "tensor_constant_f32_checked", {}, i, {},
         refs={"data": g.weight("zeros_mlp", t, i)}, data_n=t*i, output_n=t*i)
    for kind in theta:
        g.buffers[kind+"_ranges"] = {"shape": [t, 4]}
        types[kind+"_ranges"] = "i32"
        g.op(kind+"_sin", "sinusoidal_constant_tables_checked", "sinusoidal_constant_tables_f32_checked",
             {}, half, dict(sinusoid_position_elements=t, sinusoid_frequency_elements=half,
                            sinusoid_sine_elements=t*half, sinusoid_cosine_elements=t*half,
                            sinusoid_rows=t, sinusoid_columns=half),
             refs={"positions": g.weight("positions", t),
                   "frequencies": g.weight(kind+"_frequencies", half)}, R=t, C=half, scale=1.)
        g.buffers[kind+"_cos"] = {"shape": [t, half]}
        g.ops[-1]["graph_slots"]["outputs"] = {"sine": kind+"_sin", "cosine": kind+"_cos"}

    x = "embedding"
    for layer, kind in enumerate(schedule):
        s, key = f"b{layer}_", f"layers.{layer}."
        source = x
        if layer:
            norm(s+"attn_norm", x, key+"attn_norm")
            source = s+"attn_norm"
        project(s+"qkv", source, c, 3*c, key+"attn.Wqkv")
        split(s+"qkv", c, [s+"q", s+"k", s+"v"])
        for role in ("q", "k"):
            g.op(s+role+"_rope", "rope_split_rows_checked", "rope_split_rows_f32_checked",
                 dict(input=s+role, cosine=kind+"_cos", sine=kind+"_sin"), c,
                 dict(rotation_input_elements=t*c, rotation_output_elements=t*c,
                      rotation_table_elements=t*half, rotation_tokens=t, rotation_heads=h,
                      rotation_head_dim=d), T=t, H=h, D=d)
        g.op(s+"context", "attention_ranges_checked", "attention_ranges_checked_f32",
             dict(query=s+"q_rope", key=s+"k_rope", value=s+"v", ranges="external:"+kind+"_ranges"), c,
             dict(query_elements=t*c, key_elements=t*c, value_elements=t*c, output_elements=t*c,
                  scratch_elements=t*c+t, range_elements=4*t, query_tokens=t, memory_tokens=t,
                  heads=h, kv_heads=h, head_dim=d), Q=t, S=t, H=h, G=h, D=d, X=t*c+t, scale=d**-0.5)
        project(s+"out", s+"context", c, c, key+"attn.Wo")
        g.add(s+"skip", x, s+"out", c)
        norm(s+"mlp_norm", s+"skip", key+"mlp_norm")
        project(s+"up", s+"mlp_norm", c, 2*i, key+"mlp.Wi")
        split(s+"up", i, [s+"input", s+"gate"])
        g.op(s+"gelu", "gelu", "gelu_rows_erf_checked_f32", {"input": s+"input"}, i,
             dict(gelu_input_elements=t*i, gelu_input_stride=i, gelu_output_elements=t*i,
                  gelu_output_stride=i, gelu_scratch_elements=t*i, gelu_rows=t, gelu_channels=i),
             M=t, C=i, Q=t*i)
        g.op(s+"gated", "multiply_add_rows_checked", "multiply_add_rows_checked_f32",
             dict(input=s+"gelu", factor=s+"gate", addend="zeros"), i,
             dict(input_elements=t*i, factor_elements=t*i, addend_elements=t*i, output_elements=t*i,
                  elements=t*i), N=t*i, factor_offset=0.)
        project(s+"down", s+"gated", i, c, key+"mlp.Wo")
        x = s+"output"
        g.add(x, s+"skip", s+"down", c)
    norm("hidden", x, "final_norm")
    g.op("pooled", "mean_rows_f32_checked", "mean_rows_f32_checked", {"input": "hidden"}, c,
         dict(input_elements=t*c, output_elements=c, r=t, c=c), R=t, C=c)
    g.buffers["pooled"]["shape"] = [c]
    source = dict(num_layers=1, embed_dim=c, num_heads=h, num_kv_heads=h, head_dim=d,
                  intermediate_size=i, context_length=t, max_seq_len=t, vocab_size=v,
                  activation_buffer_dtypes=types)
    return g.finish(), source


def compile_checkpoint(folder, checkpoint, tokens, *, projection_dtype="BF16", **policy):
    """Bind the encoder subtree, including a masked LM's model.* namespace."""
    from version.v8.scripts.convert_safetensors_to_bump_v8 import (
        dense_checkpoint_reader, fp32_table, zero_table,
    )
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    config = load_unique_json(checkpoint / "config.json")
    g, source = encoder(config, tokens, projection_dtype=projection_dtype)
    invariants = g.circuit["contract"]["runtime_invariants"]
    theta = invariants["rotary_bases"]
    names, read = dense_checkpoint_reader(checkpoint)
    roots = [root for root in ("", "model.") if root + "embeddings.tok_embeddings.weight" in names]
    if len(roots) != 1:
        raise ValueError("expected a single ModernBERT encoder namespace")
    root = roots[0]
    params = {root+k for k in g.weights if k.endswith(".weight")}
    if {k for k in names if k.startswith(root)} != params:
        raise ValueError("unexpected or missing encoder parameters")

    def load(name):
        shape, storage = g.weights[name]
        if name.startswith("zeros_"):
            yield zero_table(1, math.prod(shape)).reshape(shape)
        elif name == "positions":
            yield fp32_table(range(tokens))
        elif name.endswith("_frequencies"):
            base = theta[name.removesuffix("_frequencies")]
            yield fp32_table([base**(-j/shape[0]) for j in range(shape[0])])
        else:
            data = read(root + name, storage)
            if list(data.shape) != shape:
                raise ValueError(f"unexpected shape for {name}")
            yield data

    bundle = compile_checked_weight_graph(folder, g.circuit, None, g.weights,
                                          source_config=source, weight_loader=load, **policy)
    view = bundle[2]
    for kind in theta:
        ranges = view(kind + "_ranges", "int32")
        radius = invariants["local_radius"] if kind == "sliding_attention" else None
        ranges[:] = visibility_ranges(tokens, left=radius, right=radius)
    return bundle
