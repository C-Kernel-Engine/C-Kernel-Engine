"""Optional local checkpoint gate. Python reference dependencies stay in tests."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.bert_encoder_v8 import compile_checkpoint


@pytest.mark.parametrize("storage", ["F32", "BF16"])
def test_checkpoint(tmp_path, storage):
    location = os.environ.get("CK_BERT_CHECKPOINT")
    if not location:
        pytest.skip("set CK_BERT_CHECKPOINT to a local BertModel checkpoint")
    import torch
    from tokenizers import Tokenizer
    from transformers import BertModel

    root = Path(location)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    sentences = ["a cat on the mat", "a dog in the park", "the sky is blue today"]
    ids = [tokenizer.encode(s).ids for s in sentences]
    assert len(set(map(len, ids))) == 1, "fixture requires equal unpadded lengths"
    model, info = BertModel.from_pretrained(
        root, local_files_only=True, use_safetensors=True, add_pooling_layer=False,
        output_loading_info=True)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    with torch.no_grad():
        reference = model.float().eval()(torch.tensor(ids), output_hidden_states=True).hidden_states
    run, arena, view, library = compile_checkpoint(tmp_path, root, len(ids[0]), projection_dtype=storage)
    assert library is not None
    results = []
    for row, token_ids in enumerate(ids):
        view("word_ids", np.int32)[:] = token_ids
        view("type_ids", np.int32)[:] = 0
        assert run(arena, len(arena)) == 0
        errors = []
        for layer, state in enumerate(reference):
            key = "embeddings" if not layer else f"layer_{layer - 1}_output"
            errors.append(float(np.max(np.abs(view(key) - state[row].numpy()))))
        assert np.isfinite(errors).all() and max(errors) < (3e-5 if storage == "F32" else .05)
        result = {"layer_max_abs": errors}
        for name, actual, expected in (
            ("mean", view("mean"), reference[-1][row].mean(0).numpy()),
            ("cls", view(key)[0], reference[-1][row, 0].numpy()),
        ):
            a, b = actual.astype("d"), expected.astype("d")
            cosine = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
            assert cosine >= (0.999999 if storage == "F32" else 0.9999)
            result[name] = {"cosine": cosine, "rmse": float(np.sqrt(np.mean((a-b)**2)))}
        results.append(result)
    print(json.dumps(dict(storage=storage, arena_bytes=len(arena), results=results)))


@pytest.mark.parametrize("storage", ["F32", "BF16"])
def test_embedding_batch(tmp_path, storage):
    location = os.environ.get("CK_BERT_CHECKPOINT")
    if not location:
        pytest.skip("set CK_BERT_CHECKPOINT to a local BertModel checkpoint")
    import torch
    from tokenizers import Tokenizer
    from transformers import BertModel

    root = Path(location)
    policy = root / "1_Pooling" / "config.json"
    pooling = os.environ.get("CK_BERT_POOLING")
    if pooling is None:
        pooling = "cls" if json.loads(policy.read_text())["pooling_mode_cls_token"] else "mean"
    assert pooling in ("cls", "mean")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    texts = ["query: clean energy", "passage: wind and solar power produce electricity",
             "passage: a cat on the mat", "énergie solaire"]
    sequences = [tokenizer.encode(s).ids for s in texts]
    batch, capacity = len(texts), max(map(len, sequences))
    model, info = BertModel.from_pretrained(
        root, local_files_only=True, use_safetensors=True, add_pooling_layer=False,
        output_loading_info=True)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    model.float().eval()
    # Independently encode unpadded requests, so cross-sequence leakage cannot
    # be hidden by using identical mask construction on the reference side.
    with torch.no_grad():
        ref = [model(torch.tensor([s])).last_hidden_state[0] for s in sequences]
        expected = torch.stack([x[0] if pooling == "cls" else x.mean(0) for x in ref])
        expected = torch.nn.functional.normalize(expected).numpy()
    profile = os.environ.get("CK_EMBEDDING_PROFILE")
    if profile:
        from version.v8.scripts.embedding_profiles_v8 import compile_profile
        run, arena, view, library = compile_profile(
            profile, tmp_path / profile, root, capacity, batch=batch, projection_dtype=storage)
    else:
        run, arena, view, library = compile_checkpoint(
            tmp_path, root, capacity, batch=batch, pooling="auto" if policy.exists() else pooling,
            projection_dtype=storage)
    assert library is not None
    mask = view("mask", np.int32)
    ids = view("word_ids", np.int32).reshape(batch, capacity)
    view("type_ids", np.int32)[:] = 0
    for j, seq in enumerate(sequences):
        ids[j, :len(seq)] = seq
        mask[j] = np.arange(capacity) < len(seq)
    ids[mask == 0] = 0
    assert run(arena, len(arena)) == 0
    vectors = view("vectors").copy()
    ids[mask == 0] = 1
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("vectors"), vectors)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-6)
    a, b = vectors.astype("d"), expected.astype("d")
    similarity = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    max_abs = float(np.max(np.abs(vectors - expected)))
    print(json.dumps(dict(storage=storage, pooling=pooling, capacity=capacity,
                          arena_bytes=len(arena), lengths=list(map(len, sequences)),
                          min_cosine=float(similarity.min()), max_abs=max_abs)))
    assert similarity.min() > (.999999 if storage == "F32" else .9999)
    assert max_abs < (3e-5 if storage == "F32" else .01)
