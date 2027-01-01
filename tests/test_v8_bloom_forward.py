"""Compare generated C BLOOM prefill with independent full-sequence Transformers."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.bloom_forward_v8 import build_circuit, compile_checkpoint


CONFIG = dict(model_type="bloom", hidden_size=24, n_layer=2, n_head=3,
              vocab_size=101, layer_norm_epsilon=1e-5)


@pytest.mark.parametrize("override", [
    {"model_type": "gpt2"}, {"n_embed": 25}, {"n_head": 7}, {"num_attention_heads": 6},
    {"n_inner": 49}, {"apply_residual_connection_post_layernorm": True},
    {"tie_word_embeddings": False}, {"layer_norm_epsilon": float("nan")}, {"pretraining_tp": 2},
])
def test_reject_incompatible_config(override):
    with pytest.raises(ValueError):
        build_circuit(dict(CONFIG, **override), 5)


def test_checkpoint_namespace(tmp_path):
    tensors = pytest.importorskip("safetensors.numpy")
    pytest.importorskip("torch")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    table = np.zeros((101, 24), dtype=np.float32)
    tensors.save_file({"word_embeddings.weight": table, "transformer.word_embeddings.weight": table.copy()},
                      tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="checkpoint namespace"):
        compile_checkpoint(tmp_path, tmp_path, 3)


def compare(folder, checkpoint, model, ids, tolerance):
    import torch
    run, arena, view, lib = compile_checkpoint(folder, checkpoint, len(ids))
    calls = json.loads((folder / "call.json").read_bytes())
    assert lib and not calls["errors"]
    for op in calls["operations"]:
        assert op["returns_status"] and not op["errors"]
        if op.get("required_contract"):
            assert op["resolved_contract"]["interface_call_abi"] == "validated"
            assert op["resolved_contract"]["resolved_contract_id"] == op["required_contract"]["contract_id"]
    tokens = view("word_ids", np.int32)
    tokens[:] = ids
    assert run(arena, len(arena)) == 0
    with torch.inference_mode():
        reference = model(torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
    logits = view("logits")
    np.testing.assert_allclose(logits, reference, atol=tolerance, rtol=0)
    np.testing.assert_array_equal(logits.argmax(1), reference.argmax(1))
    print(f"{checkpoint.name} logits={logits.size} max_abs={np.abs(logits-reference).max():.9g} "
          f"mean_abs={np.abs(logits-reference).mean():.9g} top_ids={logits.argmax(1).tolist()}")
    # A different suffix may not affect earlier predictions, even when the arena is reused.
    if len(ids) > 3:
        prefix = logits[:3].copy()
        tokens[3:] = 0
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(logits[:3], prefix)
    tokens[-1] = model.config.vocab_size
    assert run(arena, len(arena)) != 0
    tokens[:] = ids
    assert run(arena, len(arena)) == 0
    np.testing.assert_allclose(logits, reference, atol=tolerance, rtol=0)


def test_generated_prefill(tmp_path):
    """Three heads exercises the non-power-of-two ALiBi slope ordering."""
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    config = hf.BloomConfig(**CONFIG, initializer_range=.1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(25)
        model = hf.BloomForCausalLM(config).eval()
    checkpoint = tmp_path / "model"
    model.save_pretrained(checkpoint)
    compare(tmp_path, checkpoint, model, [4, 7, 34, 92, 11, 9, 23], 2e-5)


@pytest.mark.parametrize("env,config_hash,weight_hash", [
    # bigscience/bloom-560m at ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971
    ("CK_BLOOM_CHECKPOINT",
     "5a255f97efaea3c0dabef5e743d2dd969cf1f733a9c5fd6ef41a42c1aae822e9",
     "a8702498162c95d68d2724e7f333c83d7be08de81cfc091455c38730682116d3"),
    # bigscience/bloomz-560m at a2845d7e13dd12efae154a9f1c63fcc2e0cc4b05
    ("CK_BLOOMZ_CHECKPOINT",
     "ee4ce2e30325d9b0e2969748bc9945081be52e68a10f2aa66ce9bb33759c70bb",
     "365b2c5e9bd1057eb1e3f1a4fc3f89ae6584d20f24b682d2406bc7e90178ec13"),
    # bigscience/bloom-1b1 at eb3dd7399312f5f94fd13f41d2f318117d3eb1e4
    ("CK_BLOOM_1B1_CHECKPOINT",
     "710e8fc464d6736d3531a810b94c0a18a9d41285d62813f9e3fd1864d1cfa2db",
     "9758ab2f72cca8764473e05c02f74c11c0f8f9472d02138a5993c1a103c07bb9"),
], ids=["bloom-560m", "bloomz-560m", "bloom-1b1"])
def test_publisher_prefill(tmp_path, env, config_hash, weight_hash):
    if not os.getenv(env):
        pytest.skip(f"set {env} to the pinned local SafeTensors checkpoint")
    import torch
    from transformers import BloomForCausalLM

    checkpoint = Path(os.environ[env])
    for name, sha in (("config.json", config_hash), ("model.safetensors", weight_hash)):
        with (checkpoint / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    model = BloomForCausalLM.from_pretrained(checkpoint, local_files_only=True, dtype=torch.float32).eval()
    # Publisher token IDs of "Back up the file before editing it because".
    compare(tmp_path, checkpoint, model, [21815, 2256, 368, 4005, 6880, 65029, 718, 5908], 5e-4)
