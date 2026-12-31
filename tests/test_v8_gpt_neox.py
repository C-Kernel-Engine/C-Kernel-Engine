"""Compare generated cached GPT-NeoX C to Transformers full-sequence eager logits."""
import numpy as np
import pytest

from version.v8.scripts.gpt_neox_v8 import compile_checkpoint, decoder


CONFIG = dict(model_type="gpt_neox", hidden_act="gelu", hidden_size=32, num_attention_heads=2,
              intermediate_size=64, num_hidden_layers=2, vocab_size=37, max_position_embeddings=8,
              use_parallel_residual=True, layer_norm_eps=1e-5, rotary_pct=0.25)


@pytest.mark.parametrize("change", [
    {"use_parallel_residual": False}, {"hidden_act": "silu"}, {"rotary_pct": .1875},
    {"rope_parameters": {"rope_type": "yarn"}}, {"max_position_embeddings": 4},
    {"attention_bias": False}, {"tie_word_embeddings": True}, {"num_attention_heads": 3},
])
def test_unsupported_config(change):
    with pytest.raises(ValueError):
        decoder(dict(CONFIG, **change), 5)


def test_generated_cached_logits(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.GPTNeoXConfig(**CONFIG, initializer_range=.12)
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        model = transformers.GPTNeoXForCausalLM(config).eval()
    checkpoint = tmp_path / "model"
    model.save_pretrained(checkpoint)
    run, arena, view, library = compile_checkpoint(tmp_path, checkpoint, 5)
    assert library is not None
    token = view("token", np.int32)
    for sequence in ([2, 4, 8, 5, 6], [7, 3, 1]):
        with torch.no_grad():
            expected = model(torch.tensor([sequence]), use_cache=False).logits[0].numpy()
        for position, idx in enumerate(sequence):
            token[0] = idx
            assert run(arena, len(arena), position) == 0
            np.testing.assert_allclose(view("logits")[0], expected[position], atol=2e-5, rtol=2e-5)
    assert run(arena, len(arena), 5) != 0
    token[0] = CONFIG["vocab_size"]
    assert run(arena, len(arena), 0) != 0


@pytest.mark.parametrize("size,config_hash,weights_hash", [
    ("70M", "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43",
     "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"),
    ("160M", "76eb275107220e450d31258f792a2efcbee109d8b62ae0088260057dec06362f",
     "29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270"),
])
def test_pythia_checkpoint(tmp_path, size, config_hash, weights_hash):
    """EleutherAI Pythia revisions a39f36b100fe (70M) and 50f5173d932e (160M)."""
    import hashlib
    import os
    from pathlib import Path

    variable = f"CK_PYTHIA_{size}_CHECKPOINT"
    folder = os.environ.get(variable)
    if not folder:
        pytest.skip(f"set {variable} to the pinned local SafeTensors checkpoint")
    checkpoint = Path(folder)
    for name, digest in {"config.json": config_hash, "model.safetensors": weights_hash}.items():
        with (checkpoint / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest

    import torch
    from transformers import GPTNeoXForCausalLM

    # Pinned tokenizer: "The capital of France is Paris. The capital of Spain is"
    sequence = [510, 5347, 273, 6181, 310, 7785, 15, 380, 5347, 273, 11268, 310]
    if size == "160M":
        # "Back up the file before editing it because"
        sequence = [8116, 598, 253, 1873, 1078, 14835, 352, 984]
    model = GPTNeoXForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True,
        attn_implementation="eager", dtype=torch.float32).eval()
    with torch.no_grad():
        expected = model(torch.tensor([sequence]), use_cache=False).logits[0].numpy()
    run, arena, view, library = compile_checkpoint(tmp_path, checkpoint, len(sequence))
    assert library is not None
    actual = np.empty_like(expected)
    for position, idx in enumerate(sequence):
        view("token", np.int32)[0] = idx
        assert run(arena, len(arena), position) == 0
        actual[position] = view("logits")[0]
    error = np.abs(actual - expected)
    print(f"Pythia-{size} {actual.size} logits: max abs={error.max():.8g} mean abs={error.mean():.8g}")
    np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-5)
    # Large row offsets can conceal discrepancies under a relative tolerance.
    np.testing.assert_allclose(actual - actual.max(axis=1, keepdims=True),
                               expected - expected.max(axis=1, keepdims=True),
                               atol=1e-2, rtol=0)
