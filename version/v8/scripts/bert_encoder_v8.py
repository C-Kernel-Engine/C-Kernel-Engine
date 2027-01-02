"""Declare a BERT post-norm encoder with optional right-padded embedding batches."""
import math

from jsonschema import Draft202012Validator

from version.v8.scripts.checked_circuit_authoring_v8 import Graph


class EncoderGraph(Graph):
    def project_bf16_weight(self, name, source, k, n, key):
        """BF16 matrix, FP32 bias and activations, with explicit provider scratch."""
        t = self.rows
        stage = (k + t) * n
        self.weights[key + ".weight"] = ([n, k], "BF16")
        self.op(name, "linear_rows_checked", "linear_rows_bf16_weight_checked_f32",
                {"input": source}, n,
                dict(linear_rows=t, linear_input_channels=k, linear_output_channels=n,
                     linear_input_elements=t*k, linear_weight_elements=k*n,
                     linear_bias_elements=n, linear_output_elements=t*n, stage_elements=stage),
                refs={"weight": key + ".weight", "bias": self.weight(key + ".bias", n)},
                M=t, K=k, N=n, X=stage)


ENCODER_CONFIG = Draft202012Validator({
    "type": "object",
    "required": ["model_type", "hidden_act"],
    "properties": {
        "model_type": {"const": "bert"},
        "hidden_act": {"const": "gelu"},
        "position_embedding_type": {"const": "absolute"},
        "is_decoder": {"const": False},
        "add_cross_attention": {"const": False},
    },
})


def encoder(config, tokens, *, projection_dtype="BF16", batch=1, pooling=None):
    """Bind BertModel tensor names. BF16 stores projection matrices only."""
    if not ENCODER_CONFIG.is_valid(config):
        raise ValueError("expected bidirectional BERT with absolute positions and GELU")
    return _postnorm(config, tokens, projection_dtype, batch, pooling)


def _postnorm(config, tokens, projection_dtype, batch, pooling, *, relative=False):
    if projection_dtype not in ("BF16", "F32"):
        raise ValueError("unsupported projection storage")
    c, h, i, layers, v, p, y = (config[k] for k in (
        "hidden_size", "num_attention_heads", "intermediate_size", "num_hidden_layers",
        "vocab_size", "max_position_embeddings", "type_vocab_size"))
    eps = config["layer_norm_eps"]
    if (any(type(n) is not int or n <= 0 for n in (tokens, c, h, i, layers, v, p, y))
            or tokens > p or c % h or type(eps) not in (int, float)
            or not math.isfinite(eps) or eps <= 0):
        raise ValueError("invalid encoder geometry or normalization epsilon")
    if (type(batch) is not int or batch <= 0 or tokens * batch > 2**31 - 1
            or pooling not in (None, "mean", "cls") or (batch != 1 and pooling is None)):
        raise ValueError("invalid batch or pooling policy")
    t = tokens * batch
    if batch > 1:
        p = t  # Import the valid position prefix once per sequence.

    name = "relative_encoder" if relative else "bert_encoder"
    g = EncoderGraph(name, t, c, h, i)
    g.buffers.clear()
    ids = ("word_ids", "type_ids")
    for key in ids:
        g.buffers[key] = {"shape": [t]}
    if pooling:
        ids += ("mask", "ranges", "spans")
        g.buffers.update(mask={"shape": [batch, tokens]}, ranges={"shape": [t, 4]},
                         spans={"shape": [batch, 2]})
        g.ops.append(dict(
            id="sequence_ranges", op="prefix_mask_ranges_i32", kernel="prefix_mask_ranges_i32",
            returns_status=True, graph_slots=dict(inputs={"mask": "external:mask"},
                                                   outputs={"ranges": "ranges", "spans": "spans"}),
            params=dict(B=batch, T=tokens, call_constants=dict(
                batch=batch, capacity=tokens, mask_elements=t, range_elements=4*t,
                span_elements=2*batch, pool_first=int(pooling == "cls")))))
    g.circuit["runtime_constants"] = dict(
        id_elements=t, word_elements=v*c, vocab_size=v, position_elements=p*c,
        position_count=p, type_elements=y*c, type_count=y, norm_elements=c,
        output_elements=t*c, tokens=t, channels=c, weight_stride=c, output_stride=c)
    g.op("embeddings", "embedding_three_table_layer_norm", "embedding_three_table_layer_norm_f32",
         {k: "external:" + k for k in ("word_ids", "type_ids")}, c,
         {},
         refs=dict(word=g.weight("embeddings.word_embeddings.weight", v, c),
                   position=g.weight("embeddings.position_embeddings.weight", p, c),
                   token_type=g.weight("embeddings.token_type_embeddings.weight", y, c),
                   gamma=g.weight("embeddings.LayerNorm.weight", c),
                   beta=g.weight("embeddings.LayerNorm.bias", c)),
         T=t, C=c, V=v, P=p, Y=y, epsilon=eps)

    if relative:
        # Fixed sequence geometry lets the importer expand learned bucket weights once.
        g.op("position_bias", "tensor_constant", "tensor_constant_f32_checked", {}, t*h, {},
             refs={"data": g.weight("position_bias", t, t, h)}, data_n=t*t*h, output_n=t*t*h)
    project = g.project if projection_dtype == "F32" else g.project_bf16_weight
    x = "embeddings"
    for layer in range(layers):
        stem, prefix = f"layer_{layer}_", f"encoder.layer.{layer}."
        qkv = {role: stem + role for role in ("query", "key", "value")}
        for role, name in qkv.items():
            project(name, x, c, c, prefix + "attention.self." + role)
        if relative:
            g.op(stem + "context", "attention_additive_bias_f32_checked",
                 "attention_additive_bias_f32_checked", dict(qkv, bias="position_bias"), c,
                 dict(query_elements=t*c, key_elements=t*c, value_elements=t*c,
                      output_elements=t*c, bias_elements=t*t*h, r=t, h=h, d=c//h),
                 R=t, H=h, D=c//h)
        elif pooling:
            g.op(stem + "context", "attention_ranges_checked", "attention_ranges_checked_f32",
                 dict(qkv, ranges="ranges"), c,
                 dict(query_elements=t*c, key_elements=t*c, value_elements=t*c,
                      output_elements=t*c, scratch_elements=t*c+t, range_elements=4*t,
                      query_tokens=t, memory_tokens=t, heads=h, kv_heads=h, head_dim=c//h),
                 Q=t, S=t, H=h, G=h, D=c//h, X=t*c+t, scale=(c//h)**-0.5)
        else:
            g.op(stem + "context", "attention_full_token_major_checked",
                 "attention_full_token_major_f32_checked", qkv, c,
                 dict(attention_query_elements=t*c, attention_key_elements=t*c,
                      attention_value_elements=t*c, attention_output_elements=t*c,
                      attention_tokens=t, attention_heads=h, attention_head_dim=c//h), T=t, H=h, D=c//h)
        project(stem + "attn", stem + "context", c, c, prefix + "attention.output.dense")
        g.add(stem + "skip", x, stem + "attn", c)
        g.norm(stem + "norm", stem + "skip", c, prefix + "attention.output.LayerNorm", epsilon=eps)
        project(stem + "up", stem + "norm", c, i, prefix + "intermediate.dense")
        g.op(stem + "gelu", "gelu", "gelu_rows_erf_checked_f32", {"input": stem + "up"}, i,
             dict(gelu_input_elements=t*i, gelu_input_stride=i, gelu_output_elements=t*i,
                  gelu_output_stride=i, gelu_scratch_elements=t*i, gelu_rows=t, gelu_channels=i),
             M=t, C=i, Q=t*i)
        project(stem + "down", stem + "gelu", i, c, prefix + "output.dense")
        g.add(stem + "residual", stem + "norm", stem + "down", c)
        x = stem + "output"
        g.norm(x, stem + "residual", c, prefix + "output.LayerNorm", epsilon=eps)
    if pooling:
        g.op("pooled", "token_span_mean_checked", "token_span_mean_checked_f32",
             {"input": x, "spans": "spans"}, c,
             dict(input_elements=t*c, input_stride=c, token_capacity=t, valid_tokens=t,
                  channels=c, span_elements=batch*2, span_count=batch,
                  output_elements=batch*c, output_stride=c), T=t, S=batch, C=c)
        g.buffers["pooled"]["shape"] = [batch, c]
        g.op("vectors", "l2_normalize_rows_f32", "l2_normalize_rows_f32", {"input": "pooled"}, c,
             dict(rows=batch, channels=c, input_elements=batch*c, output_elements=batch*c),
             R=batch, C=c)
        g.buffers["vectors"]["shape"] = [batch, c]
    else:
        g.op("mean", "mean_rows_f32_checked", "mean_rows_f32_checked", {"input": x}, c,
             dict(input_elements=t*c, output_elements=c, r=t, c=c), R=t, C=c)
        g.buffers["mean"]["shape"] = [c]
        if relative:
            g.op("vectors", "l2_normalize_rows_f32", "l2_normalize_rows_f32", {"input": "mean"}, c,
                 dict(rows=1, channels=c, input_elements=c, output_elements=c), R=1, C=c)
            g.buffers["vectors"]["shape"] = [1, c]
    source = dict(model=g.circuit["name"], arch=g.circuit["name"], num_layers=1,
                  embed_dim=c, num_heads=h, num_kv_heads=h, head_dim=c//h, intermediate_size=i,
                  context_length=t, max_seq_len=t, vocab_size=v, epsilon=eps,
                  activation_buffer_dtypes={k: "i32" for k in ids})
    return g.finish(), source


def publisher_pooling(metadata, width):
    """Accept a single supported Sentence Transformers readout."""
    modes = {key: value for key, value in metadata.items() if key.startswith("pooling_mode_")}
    if (metadata.get("word_embedding_dimension") != width
            or any(type(value) is not bool for value in modes.values())
            or metadata.get("include_prompt", True) is not True):
        raise ValueError("incompatible pooling metadata")
    enabled = [key for key, value in modes.items() if value]
    if enabled == ["pooling_mode_mean_tokens"]:
        return "mean"
    if enabled == ["pooling_mode_cls_token"]:
        return "cls"
    raise ValueError("expected one mean or CLS pooling mode")


def compile_checkpoint(folder, checkpoint, tokens, *, projection_dtype="BF16",
                       batch=1, pooling=None, serving=None, **build_policy):
    """Compile a local single-file SafeTensors checkpoint. Torch is import-time only."""
    import json
    from version.v8.scripts.convert_safetensors_to_bump_v8 import dense_checkpoint_reader
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    config = json.loads((checkpoint / "config.json").read_text())
    if pooling == "auto" or (pooling is None and batch != 1):
        path = checkpoint / "1_Pooling" / "config.json"
        pooling = publisher_pooling(json.loads(path.read_text()), config["hidden_size"])
    graph, source = encoder(config, tokens, projection_dtype=projection_dtype,
                            batch=batch, pooling=pooling)
    if serving is not None:
        if not pooling:
            raise ValueError("embedding service requires pooling")
        from version.v8.scripts.checked_circuit_authoring_v8 import execution_port
        graph.circuit["contract"]["serving"] = serving
        graph.circuit["execution_exports"] = {
            "schema": "cke.checked.execution_exports.v1",
            "entries": {"encode": graph.circuit["native_entry"]["function"]},
            "ports": {k: execution_port(graph.circuit, k) for k in ("word_ids", "type_ids", "mask", "vectors")},
            "properties": {"pooling": pooling, "batch": batch, "capacity": tokens},
        }
    if (checkpoint / "model.safetensors.index.json").exists():
        raise ValueError("expected a single encoder checkpoint file")
    names, read = dense_checkpoint_reader(checkpoint)
    # Standard BertModel and BertForPreTraining state dictionaries.
    prefixes = [p for p in ("", "bert.") if p + "embeddings.word_embeddings.weight" in names]
    if len(prefixes) != 1:
        raise ValueError("expected a single encoder namespace")

    def load(key):
        name = prefixes[0] + key
        if name not in names and ".LayerNorm." in name:
            name = name.replace(".LayerNorm.weight", ".LayerNorm.gamma").replace(
                ".LayerNorm.bias", ".LayerNorm.beta")
        if name not in names:
            raise ValueError(f"missing encoder tensor {name}")
        value = read(name, graph.weights[key][1])
        if batch > 1 and key == "embeddings.position_embeddings.weight":
            if list(value.shape) != [config["max_position_embeddings"], config["hidden_size"]]:
                raise ValueError("invalid position table shape")
            for _ in range(batch):
                yield value[:tokens]
        else:
            yield value

    return compile_checked_weight_graph(folder, graph.circuit, None, graph.weights,
                                        source_config=source, weight_loader=load, **build_policy)
