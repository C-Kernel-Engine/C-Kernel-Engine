"""Compare generated recurrent C entries with Transformers' full-sequence CPU scan."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.mamba2_decoder_v8 import compile_checkpoint, decoder


CONFIG = dict(model_type="mamba2", hidden_size=64, vocab_size=53, num_hidden_layers=2,
              num_heads=8, head_dim=16, n_groups=1, state_size=8, conv_kernel=4, expand=2,
              hidden_act="silu", layer_norm_epsilon=1e-5, tie_word_embeddings=True,
              use_bias=False, use_conv_bias=True, rms_norm=True)
pytestmark = pytest.mark.filterwarnings("error:BRING-UP REDUCTION GAP:RuntimeWarning")


@pytest.mark.parametrize("change", [
    {"model_type": "mamba"}, {"hidden_act": "relu"}, {"rms_norm": False},
    {"use_conv_bias": False}, {"use_bias": True}, {"n_groups": 2}, {"expand": 1},
    {"tie_word_embeddings": False}, {"num_hidden_layers": True}, {"conv_kernel": 0},
    {"layer_norm_epsilon": float("nan")}, {"time_step_limit": [0., 0.1]},
    {"time_step_limit": [-1., float("inf")]},
])
def test_unsupported_config(change):
    with pytest.raises(ValueError):
        decoder(dict(CONFIG, **change))


def test_scan_geometry():
    graph, _ = decoder(dict(CONFIG, time_step_min=0.002, time_step_limit=[0.0, float("inf")]))
    block = graph.circuit["block_types"]["block"]
    scans = [node for node in block["body"]["ops"] if node["op"] == "mamba2_step_checked"]
    assert len(scans) == 2
    for i, scan in enumerate(scans):
        assert scan["params"]["dt_min"] == 0.0
        state = f"l{i}__mamba_state"
        assert graph.buffers[state] == dict(shape=[144*4 + 128*8], lifetime="sequence", mutable=True)
        for side in ("inputs", "outputs"):
            assert scan["graph_slots"][side]["state"] == "external:" + state
    assert block["header"][0]["weight_refs"]["table"] == block["footer"][-2]["weight_refs"]["weight"]


def _reference(model, ids):
    import torch

    with torch.inference_mode():
        ref = model(torch.tensor([ids]), use_cache=True)
    states = [np.concatenate((layer.conv_states.numpy().ravel(), layer.recurrent_states.numpy().ravel()))
              for layer in ref.cache_params.layers]
    assert len(states) == model.config.num_hidden_layers
    return ref.logits[0].numpy(), states


def _check(bundle, model, ids, *, extra=0, atol=2e-5):
    run, arena, view, library = bundle
    assert library is not None
    token = view("token", np.int32)
    selected = view("next_token", np.int32)
    states = [view(f"l{i}__mamba_state") for i in range(model.config.num_hidden_layers)]
    for state in states:
        state.fill(0)
    trajectory = list(ids)
    logits, choices = [], []
    for i in range(len(ids) + extra):
        token[0] = trajectory[i]
        assert run(arena, len(arena)) == 0
        logits.append(view("logits")[0].copy())
        choices.append(int(selected[0]))
        if i >= len(ids) - 1:
            trajectory.append(choices[-1])
    # Compare the entire vocabulary and each final convolution / SSM bank.
    # Token proposals came from the generated C argmax, never from the oracle.
    expected, banks = _reference(model, trajectory[:-1])
    logits = np.stack(logits)
    np.testing.assert_allclose(logits, expected, atol=atol, rtol=0)
    np.testing.assert_array_equal(choices, expected.argmax(axis=1))
    state_error = 0.
    for actual, bank in zip(states, banks, strict=True):
        np.testing.assert_allclose(actual, bank, atol=atol, rtol=0)
        state_error = max(state_error, float(np.max(np.abs(actual - bank))))
    print(f"Matched {len(choices)} decisions across {logits.size} logits. "
          f"Max absolute error for logits {np.max(np.abs(logits - expected)):.8g}, "
          f"state {state_error:.8g}.")
    return trajectory[len(ids):]


def test_generated_state_reset_and_restore(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    config = transformers.Mamba2Config(**CONFIG, chunk_size=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = transformers.Mamba2ForCausalLM(config).eval()
    cp = tmp_path / "publisher"
    model.save_pretrained(cp)
    bundle = compile_checkpoint(tmp_path, cp)
    run, arena, view, _ = bundle
    _check(bundle, model, [0, 1, 21, 5, 34, 11, 10, 38, 31])
    states = [view(f"l{i}__mamba_state") for i in range(config.num_hidden_layers)]
    banks = [s.copy() for s in states]
    token = view("token", np.int32)
    token[0] = 3
    assert run(arena, len(arena)) == 0
    resumed = view("logits").copy()
    _check(bundle, model, [17, 1, 11, 9, 2])
    for target, saved in zip(states, banks, strict=True):
        target[:] = saved
    token[0] = 3
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("logits"), resumed)
    token[0] = config.vocab_size
    assert run(arena, len(arena)) != 0


def test_duplicate_config_rejected(tmp_path):
    (tmp_path / "config.json").write_text('{"n_groups": 1, "n_groups": 2}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        compile_checkpoint(tmp_path, tmp_path)


def test_bad_projection_shape(tmp_path):
    tensors = pytest.importorskip("safetensors.numpy")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    graph, _ = decoder(CONFIG)
    weights = {k: np.zeros(shape, np.float32) for k, (shape, _) in graph.weights.items()
               if not k.endswith(".params")}
    for i in range(2):
        for suffix, dims in (("conv1d.weight", [144, 1, 4]), ("conv1d.bias", [144]),
                             ("dt_bias", [8]), ("A_log", [8]), ("D", [8]), ("norm.weight", [128])):
            weights[f"backbone.layers.{i}.mixer.{suffix}"] = np.zeros(dims, np.float32)
    key = "backbone.layers.0.mixer.in_proj.weight"
    weights[key] = weights[key].T.copy()
    tensors.save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="in_proj"):
        compile_checkpoint(tmp_path, tmp_path)


@pytest.mark.skipif(not os.getenv("CK_MAMBA2_130M_CHECKPOINT"), reason="set CK_MAMBA2_130M_CHECKPOINT")
def test_mamba2_130m_checkpoint(tmp_path):
    """vllm/mamba2-130m-hf at cf6f59471bcd28929be750c4e842f4ae0a6c9f3b."""
    from tokenizers import Tokenizer
    from transformers import Mamba2ForCausalLM

    cp = Path(os.environ["CK_MAMBA2_130M_CHECKPOINT"])
    for name, digest in {
        "config.json": "4259d0ffa0fc395a1ad2b8d00bd8ce367036af14ccdfd484caca0b0695e65e42",
        "model.safetensors": "bc188e3050316757031670438228283928cf721e4e6b0338da614b8d69c7b8b5",
        "tokenizer.json": "e9f8495abe17234420c02d6406a3fecb4241446c4554962654e38e7236db5d54",
    }.items():
        with (cp / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    model = Mamba2ForCausalLM.from_pretrained(cp, local_files_only=True).eval()
    bundle = compile_checkpoint(tmp_path, cp)
    tokenizer = Tokenizer.from_file(str(cp / "tokenizer.json"))
    prompt = "Before installing the new software, make sure you have a backup of"
    ids = tokenizer.encode(prompt).ids
    assert len(ids) == 13
    generated = _check(bundle, model, ids, extra=31, atol=5e-4)
    assert len(generated) == 32
    print(tokenizer.decode(generated))
