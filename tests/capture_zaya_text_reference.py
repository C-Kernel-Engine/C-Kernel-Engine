"""Capture a bounded, cached BF16 text trajectory from the ZAYA publisher model."""

import argparse
import json
from resource import RUSAGE_SELF, getrusage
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
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--chat", action="store_true", help="Render the prompt as a user chat turn")
    parser.add_argument("--trace-layers", action="store_true", help="Record every decoder layer output and router state")
    parser.add_argument("--benchmark-repeats", type=int, default=0, choices=range(11),
                        help="Measure repeated prefill on the same loaded model after one warm-up")
    parser.add_argument("--benchmark-decode-repeats", type=int, default=0, choices=range(11),
                        help="Time the first cached token repeatedly on an identical prefill history")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.chat:
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}], add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).input_ids
    else:
        prompt_ids = tokenizer(args.prompt, add_special_tokens=True, return_tensors="pt").input_ids
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
    ).eval()
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("this capture requires CPU inference")
    args.output.mkdir()

    warm_prefill = []
    if args.benchmark_repeats:
        first_output = None
        with torch.inference_mode():
            for _ in range(args.benchmark_repeats + 1):
                before = getrusage(RUSAGE_SELF)
                started = perf_counter()
                logits = model(input_ids=prompt_ids, use_cache=True, logits_to_keep=1).logits
                elapsed = perf_counter() - started
                after = getrusage(RUSAGE_SELF)
                if first_output is None:
                    first_output = logits
                else:
                    if not torch.equal(first_output, logits):
                        raise RuntimeError("repeated publisher prefill changed logits")
                    warm_prefill.append({"seconds": elapsed, "major_faults": after.ru_majflt - before.ru_majflt})

    warm_decode = []
    if args.benchmark_decode_repeats:
        with torch.inference_mode():
            expected = None
            for _ in range(args.benchmark_decode_repeats + 1):
                prefill = model(input_ids=prompt_ids, use_cache=True, logits_to_keep=1)
                token = prefill.logits[:, -1:].argmax(dim=-1)
                before = getrusage(RUSAGE_SELF)
                started = perf_counter()
                logits = model(input_ids=token, past_key_values=prefill.past_key_values,
                               use_cache=True, logits_to_keep=1).logits
                elapsed = perf_counter() - started
                after = getrusage(RUSAGE_SELF)
                if expected is None:
                    expected = logits
                else:
                    if not torch.equal(expected, logits):
                        raise RuntimeError("repeated publisher cached decode changed logits")
                    warm_decode.append({"seconds": elapsed, "major_faults": after.ru_majflt - before.ru_majflt})

    first_hidden = []

    def capture_layer_input(_module, positional, kwargs):
        hidden = positional[0] if positional else kwargs["hidden_states"]
        first_hidden.append(hidden.detach().to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy().copy())

    hook = model.model.layers[0].register_forward_pre_hook(capture_layer_input, with_kwargs=True)
    taps = {}
    trace_hooks = []

    def layer_hook(index):
        def capture(_module, _args, output):
            name = f"layer_{index}"
            for part, value in zip(("output", "router_state"), output, strict=True):
                taps.setdefault(f"{name}_{part}", []).append(value.detach().float().numpy().copy())
        return capture

    def router_hook(index):
        def capture(_module, _args, output):
            logits, probability, ids, _ = output
            for part, value in (("expert_ids", ids.int()),
                                ("router_logits", logits.float()), ("route_weights", probability.float())):
                taps.setdefault(f"layer_{index}_{part}", []).append(value.detach().unsqueeze(0).numpy().copy())
        return capture

    operands = {}

    def prefill_hook(name, item=None, *, convolution=False):
        def capture(_module, _args, output):
            if name in operands:
                return
            value = output if item is None else output[item]
            if convolution:
                value = value[0].T
            else:
                value = value.reshape(prompt_ids.shape[1], -1)
            operands[name] = value.detach().float().contiguous().numpy().copy()
        return capture

    if args.trace_layers:
        first = model.model.layers[0]
        for module, capture in (
            (first.self_attn.qkv_proj.conv_qk_depthwise, prefill_hook("qk_depthwise", convolution=True)),
            (first.self_attn.qkv_proj.conv_qk_grouped, prefill_hook("qk_mixed", convolution=True)),
            (first.post_attention_layernorm, prefill_hook("router_input")),
            (first.mlp.gate.down_proj, prefill_hook("router_state")),
            (first.mlp.gate, prefill_hook("expert", 2)),
            (first.mlp.gate, prefill_hook("moe_route", 1)),
            (first.mlp.experts, prefill_hook("expert_output")),
        ):
            trace_hooks.append(module.register_forward_hook(capture))
        for index, layer in enumerate(model.model.layers):
            trace_hooks.append(layer.register_forward_hook(layer_hook(index)))
            trace_hooks.append(layer.mlp.gate.register_forward_hook(router_hook(index)))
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
    for trace_hook in trace_hooks:
        trace_hook.remove()
    if args.trace_layers:
        np.savez(args.output / "layer0_operands.npz", **operands)
    traced = {f"{name}_step_{index}": value for name, steps in taps.items() for index, value in enumerate(steps)}
    np.savez(args.output / "reference.npz", prompt_ids=prompt_ids.numpy(),
             expected_ids=np.asarray(tokens, dtype=np.int32), logits=np.stack(logits),
             layer0_prefill_bf16=first_hidden[0], layer0_continuation_bf16=np.concatenate(first_hidden[1:], axis=1), **traced)
    report = {
        "prompt": args.prompt, "chat_template": args.chat, "prompt_ids": prompt_ids[0].tolist(), "generated_ids": tokens,
        "generated_text": tokenizer.decode(tokens), "torch": torch.__version__,
        "transformers": transformers.__version__, "attention_implementation": "eager",
        "threads": args.threads, "seconds": seconds, "warm_prefill": warm_prefill, "warm_decode": warm_decode,
    }
    (args.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
