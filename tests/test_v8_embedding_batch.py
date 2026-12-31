"""Check batch isolation, right padding, readout choice and normalization in generated C."""
import numpy as np
import pytest

from tests.test_v8_bert_encoder import CONFIG, reference
from version.v8.scripts.bert_encoder_v8 import encoder
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_batch(tmp_path, pooling):
    graph, source = encoder(CONFIG, 5, projection_dtype="F32", batch=2, pooling=pooling)
    rng = np.random.default_rng(71)
    weights = {name: rng.normal(0, .2, shape).astype("f4")
               for name, (shape, _) in graph.weights.items()}
    for name in weights:
        if name.endswith("LayerNorm.weight"):
            weights[name] += 1
    # Same learned position prefix for each example.
    weights["embeddings.position_embeddings.weight"][5:] = weights["embeddings.position_embeddings.weight"][:5]
    run, arena, view, library = compile_checked_weight_graph(
        tmp_path, graph.circuit, weights, graph.weights, source_config=source)
    assert library is not None
    mask = view("mask", np.int32)
    ids = view("word_ids", np.int32).reshape(2, 5)
    types = view("type_ids", np.int32).reshape(2, 5)
    ids[:] = [[2, 4, 9, 0, 0], [3, 7, 6, 1, 5]]
    types[:] = [[0, 0, 1, 0, 0], [0, 0, 0, 1, 1]]
    oracle = {k: x.astype("d") for k, x in weights.items()}
    for lengths in ((3, 5), (5, 1)):
        for j, n in enumerate(lengths):
            mask[j] = np.arange(5) < n
        assert run(arena, len(arena)) == 0
        vectors = view("vectors").copy()
        for j, n in enumerate(lengths):
            state = dict(reference(oracle, ids[j, :n], types[j, :n]))
            pooled = state["mean"] if pooling == "mean" else state["layer_1_output"][0]
            np.testing.assert_allclose(vectors[j], pooled / np.linalg.norm(pooled), atol=3e-6)
        ids[mask == 0] += 1
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(view("vectors"), vectors)
    for bad in ([0]*5, [1, 0, 1, 0, 0], [1, 2, 0, 0, 0], [0, 1, 1, 1, 1]):
        mask[1] = bad
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("vectors"), vectors)


def test_normalization_extremes(tmp_path):
    from version.v8.scripts.checked_circuit_authoring_v8 import Graph

    g = Graph("normalize_test", 4, 2, 1, 2)
    g.op("vectors", "l2_normalize_rows_f32", "l2_normalize_rows_f32",
         {"input": "external:input"}, 2,
         dict(rows=4, channels=2, input_elements=8, output_elements=8), R=4, C=2)
    run, arena, view, library = compile_checked_weight_graph(tmp_path, g.finish().circuit, {}, {})
    assert library is not None
    x = view("input")
    x[:] = [[0, 0], [1e-15, 0], [3, -4], [3e38, -3e38]]
    assert run(arena, len(arena)) == 0
    expected = x / np.maximum(1e-12, np.linalg.norm(x.astype("d"), axis=1, keepdims=True))
    np.testing.assert_allclose(view("vectors"), expected, atol=1e-7)
    saved = view("vectors").copy()
    for bad in (np.nan, np.inf, -np.inf):
        x[-1, 1] = bad
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("vectors"), saved)


def test_publisher_pooling():
    from version.v8.scripts.bert_encoder_v8 import publisher_pooling

    spec = dict(word_embedding_dimension=384, pooling_mode_cls_token=False,
                pooling_mode_mean_tokens=True)
    assert publisher_pooling(spec, 384) == "mean"
    assert publisher_pooling(dict(spec, pooling_mode_mean_tokens=False,
                                  pooling_mode_cls_token=True), 384) == "cls"
    for bad in (dict(pooling_mode_cls_token=True), dict(pooling_mode_mean_tokens=False),
                dict(pooling_mode_max_tokens=True), dict(word_embedding_dimension=768),
                dict(pooling_mode_mean_tokens="true"), dict(include_prompt=False)):
        with pytest.raises(ValueError):
            publisher_pooling(dict(spec, **bad), 384)


def test_checkpoint_identity(tmp_path):
    import hashlib
    import json
    from version.v8.scripts.embedding_profiles_v8 import verify_checkpoint

    files = {"config.json": {"hidden_size": 16}, "model.safetensors": "fixture",
             "tokenizer.json": {}, "1_Pooling/config.json": {
                 "word_embedding_dimension": 16, "pooling_mode_cls_token": True}}
    hashes = {}
    for name, data in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(data))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    profile = dict(repo="fixture", pooling="cls", sha256=hashes)
    verify_checkpoint(profile, tmp_path)
    with pytest.raises(ValueError, match="pooling disagree"):
        verify_checkpoint(dict(profile, pooling="mean"), tmp_path)
    for name in files:
        wrong = {**hashes, name: "0" * 64}
        with pytest.raises(ValueError, match="checkpoint mismatch"):
            verify_checkpoint(dict(profile, sha256=wrong), tmp_path)
