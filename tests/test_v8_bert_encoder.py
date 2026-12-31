"""Check generated BERT C with a small independent FP64 encoder."""
import math

import numpy as np
import pytest

from version.v8.scripts.bert_encoder_v8 import encoder
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


CONFIG = dict(model_type="bert", hidden_act="gelu", hidden_size=16, num_attention_heads=2,
              intermediate_size=32, num_hidden_layers=2, vocab_size=31, max_position_embeddings=9,
              type_vocab_size=2, layer_norm_eps=1e-12)


@pytest.mark.parametrize("invalid", [
    {"hidden_act": "relu"}, {"position_embedding_type": "relative_key"}, {"is_decoder": True},
    {"num_attention_heads": 3}, {"layer_norm_eps": math.nan}, {"max_position_embeddings": 4},
])
def test_unsupported_config(invalid):
    with pytest.raises(ValueError):
        encoder(dict(CONFIG, **invalid), 5)


def reference(weights, ids, types):
    def norm(x, key):
        centered = x - x.mean(axis=-1, keepdims=True)
        unit = centered / np.sqrt(x.var(axis=-1, keepdims=True) + CONFIG["layer_norm_eps"])
        return unit * weights[key + ".weight"] + weights[key + ".bias"]

    def project(x, key):
        return x @ weights[key + ".weight"].T + weights[key + ".bias"]

    x = norm(weights["embeddings.word_embeddings.weight"][ids]
             + weights["embeddings.position_embeddings.weight"][:len(ids)]
             + weights["embeddings.token_type_embeddings.weight"][types], "embeddings.LayerNorm")
    yield "embeddings", x
    for layer in range(2):
        prefix = f"encoder.layer.{layer}."
        q, k, v = (project(x, prefix + "attention.self." + role).reshape(len(ids), 2, 8)
                   .transpose(1, 0, 2) for role in ("query", "key", "value"))
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(8)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        context = (probs / probs.sum(axis=-1, keepdims=True) @ v).transpose(1, 0, 2).reshape(len(ids), 16)
        y = norm(x + project(context, prefix + "attention.output.dense"),
                 prefix + "attention.output.LayerNorm")
        hidden = project(y, prefix + "intermediate.dense")
        activated = hidden * .5 * (1 + np.vectorize(math.erf)(hidden / math.sqrt(2)))
        x = norm(y + project(activated, prefix + "output.dense"), prefix + "output.LayerNorm")
        yield f"layer_{layer}_output", x
    yield "mean", x.mean(axis=0)


@pytest.mark.parametrize("storage", ["F32", "BF16"])
def test_generated_encoder(tmp_path, storage):
    graph, source = encoder(CONFIG, 5, projection_dtype=storage)
    rng = np.random.default_rng(23)
    weights, oracle = {}, {}
    for name, (shape, dtype) in graph.weights.items():
        x = rng.normal(0, .15, shape).astype("f4")
        if name.endswith("LayerNorm.weight"):
            x += 1
        if dtype == "BF16":
            # Exactly representable weights let this test isolate provider error.
            bits = (x.view("u4") >> 16).astype("u2")
            weights[name] = bits
            x = (bits.astype("u4") << 16).view("f4")
        else:
            weights[name] = x
        oracle[name] = x.astype("d")
    assert sum(x.dtype == np.uint16 for x in weights.values()) == (12 if storage == "BF16" else 0)
    run, arena, view, library = compile_checked_weight_graph(
        tmp_path, graph.circuit, weights, graph.weights, source_config=source)
    assert library is not None
    ids, types = view("word_ids", np.int32), view("type_ids", np.int32)
    types[:] = [0, 0, 0, 1, 1]
    first = []
    for last in (6, 9):
        ids[:] = [2, 4, 8, 5, last]
        assert run(arena, len(arena)) == 0
        for key, expected in reference(oracle, ids, types):
            np.testing.assert_allclose(view(key), expected, atol=2e-5, rtol=2e-5)
        first.append(view("layer_1_output")[0].copy())
    assert not np.allclose(*first)  # Last token must reach the first token.
    ids[-1] = CONFIG["vocab_size"]
    assert run(arena, len(arena)) != 0
    ids[-1], types[-1] = 6, -1
    assert run(arena, len(arena)) != 0
