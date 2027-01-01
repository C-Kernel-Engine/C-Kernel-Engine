"""Opt-in full-vocabulary comparison for base-model continuation, without chat wrapping."""
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts import gpt2_forward_v8, gpt_neox_v8


@pytest.mark.parametrize("variable,builder,token_port,prompt", [
    # "Before you edit a file, it is a good idea to"
    ("CK_GPT2_CHECKPOINT", gpt2_forward_v8, "word_ids",
     [8421, 345, 4370, 257, 2393, 11, 340, 318, 257, 922, 2126, 284]),
    # "A backup is a copy of a file that can be used to"
    ("CK_GPT2_CHECKPOINT", gpt2_forward_v8, "word_ids",
     [32, 11559, 318, 257, 4866, 286, 257, 2393, 326, 460, 307, 973, 284]),
    ("CK_PYTHIA_70M_CHECKPOINT", gpt_neox_v8, "token",
     [8639, 368, 12921, 247, 1873, 13, 352, 310, 247, 1175, 2934, 281]),
    ("CK_PYTHIA_160M_CHECKPOINT", gpt_neox_v8, "token",
     [8639, 368, 12921, 247, 1873, 13, 352, 310, 247, 1175, 2934, 281]),
])
def test_cached_feedback(tmp_path, variable, builder, token_port, prompt):
    """Check greedy continuations for practical file editing prompts."""
    if not os.getenv(variable):
        pytest.skip(f"set {variable} to a local SafeTensors directory")
    import torch
    from transformers import AutoModelForCausalLM

    path = Path(os.environ[variable])
    count = len(prompt) + 24 - 1
    kwargs = {"cached": True} if builder is gpt2_forward_v8 else {}
    run, arena, view, library = builder.compile_checkpoint(tmp_path, path, count, **kwargs)
    assert library is not None
    token = view(token_port, np.int32)
    selected = view("next_token", np.int32)
    trajectory = list(prompt)
    logits = np.empty((count, view("logits").size), dtype=np.float32)
    choices = []
    for slot in range(count):
        token[0] = trajectory[slot]
        if builder is gpt2_forward_v8:
            view("position_ids", np.int32)[0] = slot
        assert run(arena, len(arena), slot) == 0
        logits[slot] = view("logits")[0]
        choices.append(int(selected[0]))
        if slot >= len(prompt) - 1:
            trajectory.append(choices[-1])

    # The reference sees the full trajectory only after C has made every choice.
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager").eval()
    with torch.inference_mode():
        ref = model(torch.tensor([trajectory[:-1]]), use_cache=False).logits[0].numpy()
    print(variable, "generated", trajectory[len(prompt):], "max abs", np.abs(ref-logits).max())
    np.testing.assert_array_equal(choices, logits.argmax(1))
    np.testing.assert_array_equal(choices, ref.argmax(1))
    if builder is gpt2_forward_v8:
        # A near-uniform offset can affect a full GPT-2 row (observed at
        # slot 30 of the backup prompt). Bound both absolute drift and
        # score differences relative to the winning token independently.
        np.testing.assert_allclose(logits, ref, atol=1e-3, rtol=0)
        np.testing.assert_allclose(logits-logits.max(1, keepdims=True),
                                   ref-ref.max(1, keepdims=True), atol=5e-4, rtol=0)
        probability = torch.from_numpy(logits).double().softmax(-1)
        expected = torch.from_numpy(ref).double().softmax(-1)
        torch.testing.assert_close(probability, expected, atol=2e-5, rtol=0)
    else:
        np.testing.assert_allclose(logits, ref, atol=2e-4, rtol=2e-5)
        np.testing.assert_allclose(logits-logits.max(1, keepdims=True),
                                   ref-ref.max(1, keepdims=True), atol=1e-2, rtol=0)
