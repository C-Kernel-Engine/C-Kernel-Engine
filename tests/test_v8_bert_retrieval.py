"""Opt-in generated C retrieval and position-limit checks against unpadded HF.

Select CK_EMBEDDING_PROFILE=e5-small or bge-small and CK_BERT_CHECKPOINT
pointing at its pinned local files. The small hand-labelled corpus exercises
ranking regressions, not generalization to a public retrieval leaderboard.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.bert_encoder_v8 import encoder
from version.v8.scripts.embedding_profiles_v8 import compile_profile, PROFILES


DOCUMENTS = [
    "Use a transaction and roll back if either account update fails.",
    "Build a unique index to prevent duplicate customer email addresses.",
    "Replace the bicycle brake pads if the rims squeal when stopping.",
    "Flush DNS caches after changing the IP address of a web server.",
    "Save a local copy of the spreadsheet before editing its formulas.",
    "Run a restore drill on an isolated database to verify the nightly backups.",
    "Insulate the attic to reduce heat loss through the roof in winter.",
    "Repair a flat bicycle tire by patching the punctured inner tube.",
    "Choose a longer retention period to keep more historical backups.",
    "Install drip irrigation to water garden plants during a dry spell.",
]
QUERIES = [
    ("How do I check that my backups actually work?", 5),
    ("How can a bank transfer debit and credit both accounts or neither?", 0),
    ("My bike tire keeps losing air. How do I fix the leak?", 7),
    ("How can I stop my house from losing warmth through the ceiling?", 6),
    ("How can I stop two users signing up with the same email?", 1),
    ("How can I keep vegetables watered when it has not rained?", 9),
]
# Retrieval input conventions are fixture data, separate from the numerical graph.
PREFIXES = {
    "e5-small": ("query: ", "passage: "),
    "bge-small": ("Represent this sentence for searching relevant passages: ", ""),
}


def ranks(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    labels = np.array([answer for _, answer in QUERIES])
    return np.argmax(order == labels[:, None], axis=1) + 1


def test_retrieval_labels():
    scores = np.zeros((len(QUERIES), len(DOCUMENTS)))
    for i, (_, answer) in enumerate(QUERIES):
        scores[i, answer] = 1
    np.testing.assert_array_equal(ranks(scores), np.ones(len(QUERIES)))
    scores[0, :2] = 2
    assert ranks(scores)[0] == 3


def _fixture_hash():
    data = json.dumps([DOCUMENTS, QUERIES, PREFIXES], sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def test_recorded_retrieval_scope():
    path = Path(__file__).resolve().parents[1] / "version/v8/reports/bert_retrieval.json"
    report = json.loads(path.read_text())
    assert report["fixture_sha256"] == _fixture_hash()
    assert sorted((r["profile"], r["projection_dtype"]) for r in report["runs"]) == sorted(
        (p, t) for p in PREFIXES for t in ("F32", "BF16"))
    for run in report["runs"]:
        assert run["revision"] == PROFILES[run["profile"]]["revision"]
        assert run["position_limit"]["capacity"] == 512
        scores = run["retrieval"]
        assert scores["ranks"] == scores["hf_ranks"]
        positions = np.array(scores["ranks"])
        assert len(positions) == len(QUERIES)
        assert scores["recall_at_1"] == np.mean(positions == 1)
        assert scores["mrr"] == pytest.approx(np.mean(1 / positions))


def _generated(folder, profile, root, sequences, batch, dtype):
    capacity = max(map(len, sequences))
    run, arena, view, library = compile_profile(
        profile, folder, root, capacity, batch=batch, projection_dtype=dtype)
    assert library is not None and len(sequences) % batch == 0
    ids = view("word_ids", np.int32).reshape(batch, capacity)
    mask = view("mask", np.int32).reshape(batch, capacity)
    view("type_ids", np.int32)[:] = 0
    rows = []
    for start in range(0, len(sequences), batch):
        ids.fill(0)
        for i, seq in enumerate(sequences[start:start + batch]):
            ids[i, :len(seq)] = seq
            mask[i] = np.arange(capacity) < len(seq)
        assert run(arena, len(arena)) == 0
        rows.append(view("vectors").copy())
    vectors = np.concatenate(rows).astype("d")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-6)
    identity = json.loads((folder / "profile.json").read_text())
    return vectors, dict(arena_bytes=len(arena), circuit_sha256=identity["circuit_sha256"],
                         capacity=capacity, batch=batch)


@pytest.mark.parametrize("dtype", ["F32", "BF16"])
def test_retrieval_and_position_limit(tmp_path, dtype):
    profile = os.getenv("CK_EMBEDDING_PROFILE")
    if profile not in PREFIXES or not os.getenv("CK_BERT_CHECKPOINT"):
        pytest.skip("set CK_EMBEDDING_PROFILE=e5-small or bge-small and CK_BERT_CHECKPOINT")
    import torch
    from tokenizers import Tokenizer
    from transformers import BertModel

    root = Path(os.environ["CK_BERT_CHECKPOINT"])
    config = json.loads((root / "config.json").read_text())
    limit = config["max_position_embeddings"]
    with pytest.raises(ValueError, match="invalid encoder geometry"):
        encoder(config, limit + 1)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    query, passage = PREFIXES[profile]
    texts = [query + q for q, _ in QUERIES] + [passage + doc for doc in DOCUMENTS]
    corpus = [tokenizer.encode(text).ids for text in texts]
    # Two unrelated endings after a shared prefix. Preserve the boundary tokens.
    prefix = tokenizer.encode(passage + " ".join(DOCUMENTS * 6)).ids
    assert len(prefix) > limit
    endings = [tokenizer.encode(doc).ids[1:-1] for doc in (DOCUMENTS[5], DOCUMENTS[7])]
    length = min(map(len, endings))
    long_inputs = [prefix[:limit - length - 1] + tail[-length:] + [prefix[-1]]
                   for tail in endings]
    assert all(len(seq) == limit for seq in long_inputs)
    model, info = BertModel.from_pretrained(
        root, local_files_only=True, use_safetensors=True, add_pooling_layer=False,
        output_loading_info=True)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    model.float().eval()
    report = dict(profile=profile, revision=PROFILES[profile]["revision"], projection_dtype=dtype)
    for name, sequences, batch in (("retrieval", corpus, 4), ("position_limit", long_inputs, 1)):
        generated, result = _generated(tmp_path / name, profile, root, sequences, batch, dtype)
        with torch.inference_mode():
            states = [model(torch.tensor([s])).last_hidden_state[0] for s in sequences]
            # Independent readout for the two pinned checkpoints.
            pooled = [x[0] if profile == "bge-small" else x.mean(0) for x in states]
            reference = torch.nn.functional.normalize(torch.stack(pooled)).double().numpy()
        cosine = np.sum(reference * generated, axis=1) / (
            np.linalg.norm(reference, axis=1) * np.linalg.norm(generated, axis=1))
        result["min_cosine"] = float(cosine.min())
        assert result["min_cosine"] > (.999999 if dtype == "F32" else .9999)
        if name == "retrieval":
            n = len(QUERIES)
            actual = generated[:n] @ generated[n:].T
            expected = reference[:n] @ reference[n:].T
            positions = ranks(actual)
            result.update(ranks=positions.tolist(), hf_ranks=ranks(expected).tolist(),
                          recall_at_1=float(np.mean(positions == 1)),
                          mrr=float(np.mean(1 / positions)),
                          max_score_error=float(np.abs(actual - expected).max()))
            assert result["max_score_error"] < (3e-5 if dtype == "F32" else .01)
            np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
            assert result["ranks"] == result["hf_ranks"]
            assert result["recall_at_1"] >= 5 / 6
        else:
            delta = reference[0] - reference[1]
            assert np.linalg.norm(delta) > 1e-4
            result["relative_suffix_error"] = float(np.linalg.norm(
                generated[0] - generated[1] - delta) / np.linalg.norm(delta))
            assert result["relative_suffix_error"] < (.001 if dtype == "F32" else .1)
        report[name] = result
    print("BERT_RETRIEVAL " + json.dumps(report))
