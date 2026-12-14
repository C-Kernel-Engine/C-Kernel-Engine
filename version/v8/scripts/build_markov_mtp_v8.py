"""Reusable greedy MTP suffix for decoders with Markov draft heads."""


def build_markov_mtp(vocab, rank, steps=7):
    """Generated greedy verification and conditional proposals, independent of the backbone."""
    from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_weight_lookup
    from version.v8.scripts.checked_circuit_authoring_v8 import slice_bf16
    from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph

    if any(type(n) is not int or n < 1 for n in (vocab, rank, steps)):
        raise ValueError("invalid Markov geometry")
    rows = steps + 1
    graph = projection_graph(1, rank, vocab)
    graph["name"] = "markov_mtp"
    graph["native_entry"]["function"] = "ck_markov_mtp"
    buffers, dtypes = {}, {}
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops.clear()

    def buf(name, shape, dtype="bf16"):
        buffers[name] = {"shape": shape}
        dtypes[name] = dtype
        return name

    def emit(name, provider, inputs, outputs, constants, **symbols):
        ops.append(
            {
                "id": name,
                "op": provider,
                "kernel": provider,
                "returns_status": True,
                "graph_slots": {"inputs": inputs, "outputs": outputs},
                "weight_refs": {},
                "params": {**symbols, "call_constants": constants},
            }
        )

    buf("target", [rows, vocab])
    buf("packet", [rows], "i32")
    buf("canvas", [2 * rows, vocab])
    emit(
        "verify",
        "speculative_prefix_bf16_checked",
        {"logits": "external:target", "packet": "external:packet"},
        {
            "accepted": buf("accepted", [1], "i32"),
            "bonus": buf("bonus", [1], "i32"),
            "indices": buf("indices", [steps], "i32"),
        },
        dict(rows=rows, vocab=vocab, logit_elements=rows * vocab, packet_elements=rows, index_elements=steps, scalar_elements=1),
        R=rows,
        V=vocab,
        K=steps,
    )
    emit(
        "selected",
        "gather_rows_bf16_checked",
        {"input": "external:canvas", "indices": "indices"},
        {"output": buf("selected", [steps, vocab])},
        dict(
            input_elements=2 * rows * vocab,
            index_elements=steps,
            output_elements=steps * vocab,
            input_rows=2 * rows,
            output_rows=steps,
            width=vocab,
        ),
        R=2 * rows,
        S=steps,
        D=vocab,
    )
    previous = "bonus"
    for i in range(steps):
        base = buf(f"base_{i}", [vocab])
        embedding = buf(f"embedding_{i}", [1, rank])
        scores = buf(f"scores_{i}", [1, vocab])
        ops.append(slice_bf16(base, "selected", steps * vocab, i * vocab, vocab))
        ops.append(bf16_weight_lookup(embedding, previous, embedding, vocab, 1, rank, "w1"))
        emit(
            scores,
            "linear_rows_dynamic_bias_bf16_checked",
            {"input": embedding, "bias": base},
            {"output": scores},
            dict(
                input_elements=rank,
                weight_elements=vocab * rank,
                bias_elements=vocab,
                output_elements=vocab,
                staged_elements=vocab,
                rows=1,
                input_width=rank,
                output_width=vocab,
            ),
            M=1,
            K=rank,
            N=vocab,
        )
        ops[-1]["weight_refs"] = {"weight": "w2_transposed"}
        previous = buf(f"proposal_{i}", [1], "i32")
        emit(
            previous,
            "argmax_values_bf16_checked",
            {"values": scores},
            {"index": previous},
            dict(elements=vocab, index_elements=1),
            N=vocab,
        )
    graph["activation_buffers"] = buffers
    graph["activation_bindings"] = {key: key for key in buffers}
    config = dict(
        num_layers=1,
        embed_dim=rank,
        intermediate_size=rank,
        num_heads=1,
        num_kv_heads=1,
        head_dim=rank,
        context_length=rows,
        max_seq_len=rows,
        vocab_size=vocab,
        activation_buffer_dtypes=dtypes,
    )
    return graph, config, {name: ([vocab, rank], "BF16") for name in ("w1", "w2_transposed")}


def compile_markov_mtp(directory, w1, w2_transposed, steps=7):
    """Compile once and reuse across cache lengths. Inputs are BF16 uint16 arrays.

    Returned score rows are arena views valid until the next invocation.
    Each session owns its arena and requires serialized calls.
    """
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    vocab, rank = w1.shape
    graph, config, schema = build_markov_mtp(vocab, rank, steps)
    weights = {"w1": w1, "w2_transposed": w2_transposed}
    directory.mkdir(parents=True)
    run, arena, view, _ = compile_checked_weight_graph(directory, graph, weights, schema, source_config=config)

    def step(target, canvas, drafts):
        if len(drafts) not in (0, steps) or any(type(t) is not int or not 0 <= t < vocab for t in drafts):
            raise ValueError("invalid proposals")
        for name, value in (("target", target), ("canvas", canvas)):
            destination = view(name, "uint16")
            if value.shape != destination.shape or value.dtype != destination.dtype:
                raise ValueError(f"invalid BF16 {name} logits")
            destination[:] = value
        view("packet", "int32")[:] = [len(drafts), *(drafts or [0] * steps)]
        if run(arena, len(arena)):
            raise ValueError("invalid or nonfinite verification block")
        accepted = int(view("accepted", "int32")[0])
        committed = [*drafts[:accepted], int(view("bonus", "int32")[0])]
        proposals = [int(view(f"proposal_{i}", "int32")[0]) for i in range(steps)]
        scores = [view(f"scores_{i}", "uint16") for i in range(steps)]
        return committed, proposals, scores

    return step
