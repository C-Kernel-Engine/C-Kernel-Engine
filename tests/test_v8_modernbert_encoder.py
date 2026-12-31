"""Compare generated hidden states and the unnormalized token mean to HF eager."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.modernbert_encoder_v8 import compile_checkpoint, encoder


CONFIG = dict(hidden_size=32, num_attention_heads=4, num_hidden_layers=4, intermediate_size=48,
              vocab_size=64, pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1,
              sep_token_id=2, local_attention=4, initializer_range=.09, hidden_activation="gelu")


@pytest.mark.parametrize("change", [
    {"model_type": "bert"}, {"norm_bias": True}, {"attention_bias": True}, {"mlp_bias": True},
    {"hidden_activation": "relu"}, {"num_attention_heads": 3}, {"max_position_embeddings": 8},
    {"local_attention": 3}, {"layer_types": ["full_attention"]}, {"global_attn_every_n_layers": 0},
    {"norm_eps": float("nan")}, {"rope_parameters": {"full_attention": {"rope_type": "linear"}}},
    {"rope_scaling": {"factor": 2}}, {"local_rope_theta": 0},
])
def test_reject_incompatible_encoder(change):
    cfg = dict(CONFIG, model_type="modernbert", max_position_embeddings=16)
    with pytest.raises(ValueError):
        encoder({**cfg, **change}, 9)


@pytest.mark.parametrize("mixed", [True, False])
def test_reject_mixed_or_incomplete_weights(tmp_path, mixed):
    pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.numpy")
    cfg = dict(CONFIG, model_type="modernbert", max_position_embeddings=16)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    table = "embeddings.tok_embeddings.weight"
    data = {table: np.zeros((64, 32), dtype=np.float32)}
    if mixed:
        data["model." + table] = data[table].copy()
    tensors.save_file(data, tmp_path / "model.safetensors")
    message = "single ModernBERT encoder namespace" if mixed else "missing encoder parameters"
    with pytest.raises(ValueError, match=message):
        compile_checkpoint(tmp_path, tmp_path, 9)


def _compare(folder, checkpoint, model, ids, storage, tolerance):
    import torch

    run, arena, view, library = compile_checkpoint(folder, checkpoint, len(ids), projection_dtype=storage)
    assert library is not None
    word_ids = view("word_ids", np.int32)
    word_ids[:] = ids
    assert run(arena, len(arena)) == 0
    with torch.inference_mode():
        full = model(torch.tensor([ids])).last_hidden_state[0].numpy()
        if storage == "BF16":
            # Compare like-for-like arithmetic independently of drift from FP32.
            for layer in model.layers:
                for module in (layer.attn.Wqkv, layer.attn.Wo, layer.mlp.Wi, layer.mlp.Wo):
                    module.weight.copy_(module.weight.bfloat16().float())
            expected = model(torch.tensor([ids])).last_hidden_state[0].numpy()
        else:
            expected = full
    np.testing.assert_allclose(view("hidden"), expected, atol=tolerance, rtol=0)
    pooled = view("pooled")
    np.testing.assert_allclose(pooled, expected.mean(0), atol=tolerance, rtol=0)
    reference = full.mean(0)
    cosine = np.dot(pooled, reference) / (np.linalg.norm(pooled) * np.linalg.norm(reference))
    assert cosine > .9999
    print(storage, "arena bytes", len(arena), "max hidden error", np.max(abs(view("hidden") - expected)),
          "mean cosine vs FP32", cosine)
    word_ids[0] = model.config.vocab_size
    assert run(arena, len(arena)) != 0
    return view


@pytest.mark.parametrize("storage", ["F32", "BF16"])
def test_mixed_attention_schedule(tmp_path, storage):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.ModernBertConfig(**CONFIG)
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = transformers.ModernBertModel(config).eval()
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    view = _compare(tmp_path, checkpoint, model, [1, 2, 3, 4, 5, 6, 7, 8, 9], storage, 2e-5)
    np.testing.assert_array_equal(view("sliding_attention_ranges", np.int32)[[0, 4, 8]],
                                  [[0, 3, 3, 3], [2, 7, 7, 7], [6, 9, 9, 9]])
    np.testing.assert_array_equal(view("full_attention_ranges", np.int32), [[0, 9, 9, 9]] * 9)


# answerdotai/ModernBERT-base @ 8949b909ec900327062f0ebf497f51aef5e6f0c8
# nomic-ai/modernbert-embed-base @ d556a88e332558790b210f7bdbe87da2fa94a8d8
@pytest.mark.parametrize("variable,config_digest,weight_digest,long_document", [
    ("CK_MODERNBERT_BASE", "1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f",
     "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9", False),
    ("CK_MODERNBERT_EMBED", "dea4708ed1a6df7306b483037750464a96e77ccb0c7e88f4f61a0116944a71dd",
     "69f22ccd1ee0971b6173678c4fcadd29a49a3f5b6b8a6927002418abe4bd5b9c", False),
    ("CK_MODERNBERT_EMBED", "dea4708ed1a6df7306b483037750464a96e77ccb0c7e88f4f61a0116944a71dd",
     "69f22ccd1ee0971b6173678c4fcadd29a49a3f5b6b8a6927002418abe4bd5b9c", True),
])
@pytest.mark.parametrize("storage", ["F32", "BF16"])
def test_publisher(tmp_path, storage, variable, config_digest, weight_digest, long_document):
    if not os.getenv(variable):
        pytest.skip(f"provide the pinned checkpoint in {variable}")
    from transformers import ModernBertModel

    checkpoint = Path(os.environ[variable])
    for name, digest in (("config.json", config_digest), ("model.safetensors", weight_digest)):
        with (checkpoint / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    model = ModernBertModel.from_pretrained(checkpoint, local_files_only=True,
                                            attn_implementation="eager").eval()
    # "search_query: how can I keep a backup before editing a spreadsheet?"
    ids = [50281, 8716, 64, 7267, 27, 849, 476, 309, 1978, 247, 17119, 1078, 14835, 247, 43032, 32, 50282]
    if long_document:
        from tokenizers import Tokenizer
        path = checkpoint / "tokenizer.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == (
            "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30")
        ids = Tokenizer.from_file(str(path)).encode(
            "search_document: Before you combine offline spreadsheet edits, save a backup. "
            "Compare both versions against the last known good backup. Locate each edited row by "
            "a stable identifier and review overlapping changes with their authors before publishing "
            "the combined report. If both editors changed the same price, flag the conflicting cells "
            "and keep the last approved price until the owner confirms the correct value. "
            "Use a separate copy for your review so you can undo accidental changes.").ids
        assert len(ids) == 90
    _compare(tmp_path, checkpoint, model, ids, storage, 2e-4)
