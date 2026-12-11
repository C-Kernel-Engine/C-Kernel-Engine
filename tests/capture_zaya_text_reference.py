"""Capture a bounded, cached BF16 text trajectory from the ZAYA publisher model."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT = "The capital of France is"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt_ids = tokenizer(PROMPT, add_special_tokens=True, return_tensors="pt").input_ids
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
    ).eval()
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("this capture requires CPU inference")
    args.output.mkdir()

    first_hidden = []

    def capture_layer_input(_module, positional, kwargs):
        hidden = positional[0] if positional else kwargs["hidden_states"]
        first_hidden.append(hidden.detach().to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy().copy())

    hook = model.model.layers[0].register_forward_pre_hook(capture_layer_input, with_kwargs=True)
    tokens, logits, seconds = [], [], []
    cache = None
    with torch.inference_mode():
        current = prompt_ids
        for _ in range(4):
            started = perf_counter()
            result = model(input_ids=current, past_key_values=cache, use_cache=True, logits_to_keep=1)
            seconds.append(perf_counter() - started)
            cache = result.past_key_values
            row = result.logits[0, -1].float()
            if not torch.isfinite(row).all() or cache is None:
                raise RuntimeError("invalid publisher logits or missing continuation cache")
            logits.append(row.numpy().copy())
            token = int(row.argmax())
            tokens.append(token)
            current = torch.tensor([[token]], dtype=prompt_ids.dtype)
    hook.remove()
    np.savez(args.output / "reference.npz", prompt_ids=prompt_ids.numpy(),
             expected_ids=np.asarray(tokens, dtype=np.int32), logits=np.stack(logits),
             layer0_prefill_bf16=first_hidden[0], layer0_continuation_bf16=np.concatenate(first_hidden[1:], axis=1))
    report = {
        "prompt": PROMPT, "prompt_ids": prompt_ids[0].tolist(), "generated_ids": tokens,
        "generated_text": tokenizer.decode(tokens), "torch": torch.__version__,
        "transformers": transformers.__version__, "attention_implementation": "eager",
        "threads": args.threads, "seconds": seconds,
    }
    (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
