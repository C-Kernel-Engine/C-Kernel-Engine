"""Capture published Strands pointer inputs from one pinned two-question request."""

import argparse
import json
from pathlib import Path

import numpy as np

from version.v8.decision.prepare_strands_bf16_backbone import ADAPTER_SHA256, digest
from version.v8.decision.run_strands_adapted_replay import HEAD_SHA256


def capture(release, base, output, *, merged=False, request=None):
    import torch
    from peft import PeftModel
    from strands_decider.infer import EngineConfig, SystemOneEngine
    from strands_decider.modeling import StrandsDeciderConfig, StrandsDeciderModel, load_head_state
    from strands_decider.schema import ChoiceQuestion, NoulQuestion, SystemOneRequest
    from transformers import AutoTokenizer

    if (digest(release / "head.safetensors") != HEAD_SHA256
            or digest(release / "lora" / "adapter_model.safetensors") != ADAPTER_SHA256):
        raise ValueError("expected pinned Strands head and adapter")
    torch.set_num_threads(4)
    config = StrandsDeciderConfig.from_json(str(release / "strands_decider_config.json"))
    config.base_model = str(base)
    config.base_revision = None
    tokenizer = AutoTokenizer.from_pretrained(release, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    torso = StrandsDeciderModel._load_torso(config, None, None)
    if not merged:
        torso = PeftModel.from_pretrained(torso, str(release / "lora"), is_trainable=False)
    model = StrandsDeciderModel(config, torso, tokenizer)
    model.head.load_state_dict(load_head_state(str(release)))
    engine = SystemOneEngine(model, EngineConfig(device="cpu", use_prefix_cache=False))
    state = "The store accepts returns within 30 days. This purchase was made 45 days ago."
    questions = {
        "eligible": NoulQuestion(instructions="Is this purchase still eligible for return?"),
        "action": ChoiceQuestion(instructions="How should support respond?", criteria={
            "refund": "Refund the purchase", "reject": "Decline the return", "escalate": "Ask a manager",
        }),
    }
    heads, inputs = [], []

    def keep_head(_module, args, output):
        heads.append({name: value.detach().float().numpy().copy() for name, value in
                      zip(("decide", "options", "scores"), (*args, output), strict=True)})

    def keep_inputs(_module, _args, kwargs):
        inputs.append({name: kwargs[name].detach().cpu().numpy().copy() for name in
                       ("input_ids", "attention_mask", "n_slots", "opt_idx")})

    hooks = model.head.register_forward_hook(keep_head), model.register_forward_pre_hook(keep_inputs, with_kwargs=True)
    try:
        with torch.inference_mode():
            result = (engine.ask(state, questions) if request is None
                      else engine.evaluate(SystemOneRequest.model_validate(request)))
    finally:
        for hook in hooks:
            hook.remove()
    if len(heads) != len(inputs) or len(heads) != 1:
        raise RuntimeError("expected one encoded request and head invocation")
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(result.model_dump_json(indent=2) + "\n")
    np.savez_compressed(output / "head-0.npz", **heads[0], **inputs[0])
    return digest(output / "head-0.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "base", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--merged", action="store_true")
    parser.add_argument("--request", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text()) if args.request is not None else None
    print(capture(args.release, args.base, args.output, merged=args.merged, request=request))
