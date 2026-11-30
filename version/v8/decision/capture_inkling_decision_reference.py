"""Capture the pinned publisher's full BF16 text decision and FP32 head boundaries."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import transformers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--question", choices=("eligible", "action"))
    parser.add_argument("--depth", type=int, choices=(1, 2))
    parser.add_argument("--layer-trace", action="store_true")
    parser.add_argument("--fresh-pair", action="store_true", help="capture eligible and action as separate requests")
    args = parser.parse_args()
    if args.fresh_pair and (args.question is not None or args.depth is not None):
        parser.error("--fresh-pair selects its own question and depth")
    if args.layer_trace and not args.fresh_pair and (args.question is None or args.depth is None):
        parser.error("trace capture requires one question and one depth")
    assets = {
        "modeling.py": "07750982af1c7bd139e9c5d6f02e1ea920568cbb8abd364bac79542c229e9063",
        "config.json": "3b186c6e3a0e0eb22b9610f0d05555518fb2d7053056caa909bd65cc25ee37f7",
        "heads.pt": "0e00c0a0a7d187b31a799ad006429997200fa77153f9f2ed9414b6589a15f86b",
        "scratchpad.pt": "68811e6d93fb62dd67ea49d0b7c7188b85b9c5ad7ffce03b4c3243eca3d1d586",
        "model.safetensors.index.json": "7966187b543fb1dfa25652be7388b21b5dcaf2474305dd633b94acc814210ac7",
    }
    for name, expected in assets.items():
        with (args.release / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("publisher artifact hash mismatch: " + name)
    if transformers.__version__ != "5.24.0":
        raise ValueError("the independent replay requires Transformers 5.24.0")
    model = ModuleType("inkling_publisher_decision")
    sys.modules[model.__name__] = model
    source = (args.release / "modeling.py").read_text()
    # Transformers exposes base_model even on the standalone model. The
    # published driver probes that attribute as if it implied a PEFT wrapper.
    if (args.release / "lora_adapter").exists():
        raise ValueError("capture requires the pinned standalone BF16 checkpoint")
    for original, replacement in (
        ('text_lm.base_model.model if hasattr(text_lm, "base_model") else text_lm', "text_lm"),
        ('self.lm.base_model.model if hasattr(self.lm, "base_model") else self.lm', "self.lm"),
    ):
        if source.count(original) != 1:
            raise ValueError("unexpected publisher wrapper code")
        source = source.replace(original, replacement)
    exec(compile(source, str(args.release / "modeling.py"), "exec"), model.__dict__)
    args.output.mkdir()
    torch.set_num_threads(8)
    engine = model.System15Engine.from_pretrained(str(args.release), device="cpu", dtype=torch.bfloat16)
    state = "Store policy allows returns within 30 days. This item was purchased 45 days ago."
    questions = {
        "eligible": {"type": "noul", "instructions": "Is the item eligible for a return?"},
        "action": {"type": "choice", "instructions": "How should the team respond?",
                   "criteria": {"refund": "Offer a refund", "escalate": "Escalate to a specialist",
                                "decline": "Decline the return"}},
    }
    requested = {args.question: questions[args.question]} if args.question else questions
    plans = [(1, {"eligible": questions["eligible"]}), (2, {"action": questions["action"]})] if args.fresh_pair else [
        (depth, requested) for depth in ((args.depth,) if args.depth else (1, 2))
    ]
    for depth, request in plans:
        checkpoint_tensors = {}
        layer_tensors = {}
        occurrences = {}
        first_layer_tensors = {}

        def capture(name):
            def save(_module, inputs, output):
                ordinal = len(checkpoint_tensors)
                for index, value in enumerate(inputs):
                    if isinstance(value, torch.Tensor):
                        checkpoint_tensors[f"{name}.{ordinal}.in{index}"] = value.detach().float().cpu().numpy().copy()
                checkpoint_tensors[f"{name}.{ordinal}.out"] = output.detach().float().cpu().numpy().copy()
            return save

        modules = {"gate": engine.core_gate, "joint": engine.joint_head}
        handles = [m.register_forward_hook(capture(name)) for name, m in modules.items()]
        if args.layer_trace:
            base = engine._base()
            start, end = base.config.loop_layer_index_start, base.config.loop_layer_index_end
            layers = len(base.layers)

            def capture_layer(index):
                def save(_module, _inputs, output):
                    repeat = occurrences.get(index, 0)
                    occurrences[index] = repeat + 1
                    if repeat:
                        slot = layers + (repeat - 1) * (end - start) + index - start
                        name = f"slot{slot}."
                    else:
                        name = f"layer{index}." if index else ""
                    layer_tensors[name + "first_layer_output"] = output[0].detach().float().cpu().numpy().copy()
                return save

            handles.extend(layer.register_forward_hook(capture_layer(i)) for i, layer in enumerate(base.layers))
            handles.append(base.embed_tokens.register_forward_hook(
                lambda _m, _i, out: layer_tensors.update(embedded=out[0].detach().float().cpu().numpy().copy())))
        if args.layer_trace:
            layer = base.layers[0]

            def capture_first(name, transform):
                def save(_module, _inputs, output):
                    first_layer_tensors[name] = transform(output.detach()[0]).float().cpu().numpy().copy()
                return save

            def identity(out):
                return out

            for name, module in (
                ("embedded", base.embed_tokens), ("normalized", layer.input_layernorm),
                ("q", layer.self_attn.q_proj.linear), ("q_clip", layer.self_attn.q_proj), ("k_ready", layer.self_attn.k_proj),
                ("v_ready", layer.self_attn.v_proj), ("attention_output", layer.self_attn.o_proj),
                ("attention_conv", layer.post_attention_convolution), ("expert_input", layer.post_attention_layernorm),
                ("expert_mixture", layer.mlp), ("mlp_conv", layer.post_mlp_convolution),
                ("first_layer_output", layer),
            ):
                transform = identity
                if name == "q_clip":
                    transform = lambda out: out.transpose(0, 1)
                elif name == "expert_input":
                    transform = lambda out: out.bfloat16()
                handles.append(module.register_forward_hook(capture_first(name, transform)))
        with torch.inference_mode():
            result = engine.decide(state, request, threshold=1.01, max_loops=depth, mode="full")
        for handle in handles:
            handle.remove()
        if any(item["loops_used"] != depth for item in result.values()):
            raise RuntimeError("publisher execution did not reach the requested fixed depth")
        identity = {"revision": "dc334283b9a69ef68622fae41317ba9c698ab7f6",
                    "pytorch": torch.__version__, "transformers": transformers.__version__,
                    "loader_compatibility": "standalone Inkling2LoopTextModel used directly",
                    "state": state, "questions": request, "result": result, "verified_assets": assets}
        (args.output / f"loop-{depth}.json").write_text(json.dumps(identity, indent=2) + "\n")
        np.savez(args.output / f"loop-{depth}.npz", **checkpoint_tensors)
        if args.layer_trace:
            expected = layers + (depth - 1) * (end - start)
            if sum(occurrences.values()) != expected:
                raise RuntimeError("publisher trace did not execute the complete fixed-depth schedule")
            np.savez(args.output / f"loop-{depth}-layers.npz", **layer_tensors)
            if len(first_layer_tensors) != 12:
                raise RuntimeError("publisher first-layer trace did not produce all checkpoints")
            np.savez(args.output / f"loop-{depth}-first-layer.npz", **first_layer_tensors)
        print(json.dumps({"loops": depth, "elapsed_results": result}), flush=True)


if __name__ == "__main__":
    main()
