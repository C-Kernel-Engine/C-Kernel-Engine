"""Capture FP32 Nemotron-H target states and greedy verification logits from local BF16 weights.

This is a test-only Transformers CPU reference. Load one block at a time and
read only the experts selected by the native Transformers router.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from version.v8.scripts.strict_json_v8 import load_unique_json


def checkpoint_reader(root):
    from safetensors import safe_open

    index = load_unique_json(root / "model.safetensors.index.json")["weight_map"]

    def read(key):
        path = index[key]
        if Path(path).name != path or not path.endswith(".safetensors"):
            raise ValueError("invalid target shard")
        with safe_open(root / path, framework="pt", device="cpu") as f:
            return f.get_tensor(key).float()

    return read


class SelectedExperts(torch.nn.Module):
    def __init__(self, read, prefix):
        super().__init__()
        self.read = read
        self.prefix = prefix

    def forward(self, x, indices, weights):
        out = torch.zeros_like(x)
        for expert in indices.unique().tolist():
            rows, slots = torch.where(indices == expert)
            base = f"{self.prefix}mixer.experts.{expert}."
            up = self.read(base + "up_proj.weight")
            down = self.read(base + "down_proj.weight")
            y = torch.relu(x[rows] @ up.T).square() @ down.T
            out[rows] += y * weights[rows, slots, None]
        return out


@torch.inference_mode()
def capture(config, read, ids, *, observe=None):
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHBlock

    if not ids or any(type(i) is not int or not 0 <= i < config.vocab_size for i in ids):
        raise ValueError("invalid prompt tokens")
    x = read("backbone.embeddings.weight")[ids].unsqueeze(0)
    mask = torch.full((1, 1, len(ids), len(ids)), float("-inf")).triu(1)
    for j, kind in enumerate(config.layers_block_type):
        prefix = f"backbone.layers.{j}."
        with torch.device("meta"):
            block = NemotronHBlock(config, j)
        if kind == "moe":
            block.mixer.experts = SelectedExperts(read, prefix)
        block.load_state_dict({key: read(prefix + key) for key in block.state_dict()}, assign=True)
        block.eval()
        x = block(x, attention_mask=mask if kind == "full_attention" else None)
        if observe is not None:
            observe(j, kind, x[0])
        del block
    x = torch.nn.functional.rms_norm(
        x, (config.hidden_size,), read("backbone.norm_f.weight"), config.layer_norm_epsilon
    )
    logits = x @ read("lm_head.weight").T
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite target logits")
    return x[0], logits[0]


if __name__ == "__main__":
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = NemotronHConfig.from_pretrained(args.checkpoint, local_files_only=True)
    config._attn_implementation = "eager"
    read = checkpoint_reader(args.checkpoint)
    states, logits = capture(config, read, args.prompt)
    anchor = int(logits[-1].argmax())
    if anchor == config.eos_token_id:
        parser.error("prompt already reached EOS")
    _, verified = capture(config, read, args.prompt + [anchor])
    if not torch.equal(verified[:-1].argmax(-1), logits.argmax(-1)):
        raise ValueError("target changed a prefix decision on continuation")
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(
        args.output / "target.npz",
        hidden=states.numpy(),
        ids=args.prompt[1:] + [anchor],
        target_logits=verified[1:].numpy(),
    )
