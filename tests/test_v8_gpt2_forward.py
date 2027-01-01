"""Independent GPT-2 prefill oracle, including publisher Conv1D storage."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.gpt2_forward_v8 import build_circuit, compile_checkpoint


CONFIG = dict(model_type="gpt2", activation_function="gelu_new", n_layer=2, n_embd=32,
              n_head=4, n_inner=49, vocab_size=101, n_positions=16, layer_norm_epsilon=1e-5)
IDS = [1, 7, 42, 85, 16, 100, 72]


@pytest.mark.parametrize("change", [
    {"scale_attn_weights": False}, {"scale_attn_by_inverse_layer_idx": True},
    {"activation_function": "gelu"}, {"n_head": 3}, {"n_positions": 5},
    {"reorder_and_upcast_attn": True}, {"tie_word_embeddings": False},
    {"add_cross_attention": True}, {"n_inner": 0}, {"layer_norm_epsilon": float("nan")},
])
def test_unsupported_config(change):
    with pytest.raises(ValueError):
        build_circuit(dict(CONFIG, **change), len(IDS))


def test_duplicate_config(tmp_path):
    (tmp_path / "config.json").write_text('{"n_head": 4, "n_head": 8}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        compile_checkpoint(tmp_path, tmp_path, len(IDS))


@pytest.mark.parametrize("mode,message", [
    ("mixed", "single token embedding namespace"),
    ("partial", "complete tied GPT-2 checkpoint"),
    ("noncausal", "invalid causal mask"),
])
def test_reject_invalid_source(tmp_path, mode, message):
    tensors = pytest.importorskip("safetensors.numpy")
    pytest.importorskip("torch")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    _, _, views = build_circuit(CONFIG, len(IDS))
    # Fail during source preflight, before compiling any tensor arithmetic.
    weights = {key: np.zeros(1, dtype=np.float32) for key, _, _ in views.values()}
    if mode == "mixed":
        weights["wte.weight"] = np.zeros(1, dtype=np.float32)
    elif mode == "partial":
        del weights["transformer.ln_f.bias"]
    else:
        n = CONFIG["n_positions"]
        for layer in range(CONFIG["n_layer"]):
            weights[f"transformer.h.{layer}.attn.bias"] = np.ones((1, 1, n, n), dtype=np.float32)
    tensors.save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=message):
        compile_checkpoint(tmp_path, tmp_path, len(IDS))


def check_logits(folder, checkpoint, model, atol):
    import torch

    run, arena, view, library = compile_checkpoint(folder, checkpoint, len(IDS))
    assert library is not None
    ir = json.loads((folder / "call.json").read_text())
    assert not ir["errors"]
    for op in ir["operations"]:
        assert op["returns_status"] and not op["errors"]
        assert op["resolved_contract"]["interface_call_abi"] == "validated"
        assert op["resolved_contract"]["resolved_contract_id"] == op["required_contract"]["contract_id"]
    ids = view("word_ids", np.int32)
    for sequence in [IDS, IDS[:3] + [0]*4]:
        ids[:] = sequence
        assert run(arena, len(arena)) == 0
        logits = view("logits")
        with torch.inference_mode():
            expected = model(torch.tensor([sequence]), use_cache=False).logits[0].numpy()
        np.testing.assert_allclose(logits, expected, atol=atol, rtol=0)
        np.testing.assert_array_equal(logits.argmax(1), expected.argmax(1))
        if sequence == IDS:
            prefix = logits[:3].copy()
        else:
            np.testing.assert_array_equal(logits[:3], prefix)
    ids[-1] = model.config.vocab_size
    assert run(arena, len(arena)) != 0
    ids[-1] = 0
    assert run(arena, len(arena)) == 0


def test_generated_prefill(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.GPT2Config(**CONFIG, initializer_range=.08)
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = transformers.GPT2LMHeadModel(config).eval()
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    check_logits(tmp_path, checkpoint, model, 2e-5)


@pytest.mark.skipif(not os.getenv("CK_GPT2_CHECKPOINT"), reason="provide local GPT-2 SafeTensors")
def test_publisher_prefill(tmp_path):
    from transformers import GPT2LMHeadModel

    checkpoint = Path(os.environ["CK_GPT2_CHECKPOINT"])
    model = GPT2LMHeadModel.from_pretrained(checkpoint, local_files_only=True,
                                            attn_implementation="eager").eval()
    check_logits(tmp_path, checkpoint, model, 5e-4)


def check_cached(folder, checkpoint, model, atol):
    import torch

    capacity = len(IDS)
    run, arena, view, library = compile_checkpoint(folder, checkpoint, capacity, cached=True)
    assert library is not None
    ids = view("word_ids", np.int32)
    positions = view("position_ids", np.int32)
    # Start a second sequence with different inputs and position offsets on
    # the same arena. Its logits must be independent of the longer stale tail.
    for sequence, offset in ((IDS, 0), ([6, 11, 47], 2)):
        learned = list(range(offset, len(sequence) + offset))
        with torch.inference_mode():
            expected = model(torch.tensor([sequence]), position_ids=torch.tensor([learned]),
                             use_cache=False).logits[0].numpy()
        actual = np.empty_like(expected)
        for slot, token in enumerate(sequence):
            ids[0] = token
            positions[0] = learned[slot]
            assert run(arena, len(arena), slot) == 0
            actual[slot] = view("logits")[0]
        error = np.abs(actual - expected)
        print(f"cached GPT-2 {actual.size} logits, max abs={error.max():.8g}")
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
        np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))

    banks = [view(f"layer_{layer}_cache_{key}") for layer in range(model.config.n_layer)
             for key in ("k", "v")]
    before = [bank.copy() for bank in banks]
    for token, position, slot in [(0, 0, capacity), (0, model.config.n_positions, 0),
                                  (model.config.vocab_size, 0, 0), (0, -1, 0)]:
        ids[0], positions[0] = token, position
        assert run(arena, len(arena), slot) != 0
        for bank, saved in zip(banks, before):
            np.testing.assert_array_equal(bank, saved)


def test_generated_cached_logits(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.GPT2Config(**CONFIG, initializer_range=.08)
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = transformers.GPT2LMHeadModel(config).eval()
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    check_cached(tmp_path, checkpoint, model, 2e-5)


@pytest.mark.skipif(not os.getenv("CK_GPT2_CHECKPOINT"), reason="provide local GPT-2 SafeTensors")
def test_publisher_cached(tmp_path):
    from transformers import GPT2LMHeadModel

    checkpoint = Path(os.environ["CK_GPT2_CHECKPOINT"])
    model = GPT2LMHeadModel.from_pretrained(checkpoint, local_files_only=True,
                                            attn_implementation="eager").eval()
    check_cached(tmp_path, checkpoint, model, 5e-4)
