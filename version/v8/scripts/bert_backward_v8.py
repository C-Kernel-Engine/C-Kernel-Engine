"""Author an unpadded FP32 BERT token-selection circuit for shared training."""
from version.v8.scripts.bert_encoder_v8 import encoder


def token_selection(config, tokens):
    """Score each position in one sequence, as in extractive answer-start training.

    Keep the publisher's parameter names. The training graph needs saved
    operands, so expose the three table gathers and the full attention ports
    separately. The ordinary training lowerer owns all gradient construction.
    """
    if type(tokens) is not int or tokens < 2:
        raise ValueError("token selection needs at least two positions")
    graph, _ = encoder(config, tokens, projection_dtype="F32")
    width, heads = config["hidden_size"], config["num_attention_heads"]
    embedding, *body, mean = graph.ops
    if (embedding["kernel"] != "embedding_three_table_layer_norm_f32"
            or mean["kernel"] != "mean_rows_f32_checked"):
        raise ValueError("expected the unpadded three-table encoder and mean readout")
    graph.ops.clear()
    del graph.buffers[mean["id"]]
    graph.buffers["position_ids"] = dict(shape=[tokens])
    tables = {"word": "word_ids", "position": "position_ids", "token_type": "type_ids"}
    for table, ids in tables.items():
        key = embedding["weight_refs"][table]
        rows = graph.weights[key][0][0]
        graph.op(table, "embedding_lookup_token_major_checked", "audio_text_embedding_token_major_f32",
                 {"ids": "external:" + ids}, width,
                 dict(tokens=tokens, vocabulary=rows, channels=width, id_elements=tokens,
                      table_elements=rows*width, table_stride=width,
                      output_elements=tokens*width, output_stride=width),
                 refs=dict(table=key), T=tokens, V=rows, C=width)
    graph.add("word_type", "word", "token_type", width)
    graph.add("sum", "word_type", "position", width)
    graph.norm("embeddings", "sum", width, "embeddings.LayerNorm", epsilon=config["layer_norm_eps"])
    for op in body:
        if op["kernel"] != "attention_full_token_major_f32_checked":
            graph.ops.append(op)
            continue
        elements = tokens * width
        graph.op(op["id"], "attention_cross_token_major_checked",
                 "attention_cross_token_major_checked_f32", op["graph_slots"]["inputs"],
                 width, dict(query_tokens=tokens, memory_tokens=tokens, heads=heads,
                             head_dim=width//heads, query_elements=elements, key_elements=elements,
                             value_elements=elements, output_elements=elements,
                             scratch_elements=elements+tokens),
                 Q=tokens, S=tokens, H=heads, D=width//heads, X=elements+tokens)
    graph.project("score", mean["graph_slots"]["inputs"]["input"], width, 1, "selection")
    inputs = {name: dict(shape=[tokens], dtype="i32") for name in tables.values()}
    inputs.update(counts=dict(shape=[1], dtype="i32"), labels=dict(shape=[1], dtype="i32"))
    loss = dict(
        kernel_id="grouped_cross_entropy_checked_f32",
        inputs=dict(logits="act.score", counts="input.counts", targets="input.labels"),
        params=dict(call_constants=dict(logits_elements=tokens, count_elements=1,
                    target_elements=1, gradient_elements=tokens, loss_elements=1,
                    scratch_elements=tokens+1, groups=1, options=tokens)),
        scratch=dict(scratch=tokens+1))
    # Constant shifts of all attention or token scores cancel in softmax.
    frozen = {name for name in graph.weights
              if name.endswith(".attention.self.key.bias") or name == "selection.bias"}
    frozen.add(f"encoder.layer.{config['num_hidden_layers']-1}.output.LayerNorm.bias")
    settings = dict(hidden_size=width, intermediate_size=config["intermediate_size"],
                    num_heads=heads, num_kv_heads=heads, head_dim=width//heads,
                    vocab_size=config["vocab_size"], train_tokens=tokens, train_batch_policy="fixed")
    circuit = {key: graph.circuit[key] for key in ("sequence", "block_types", "activation_buffers")}
    training = dict(inputs=inputs, bindings={n: "input." + n for n in inputs},
                    frozen=sorted(frozen), config=settings, loss=loss)
    return circuit, graph.weights, training
