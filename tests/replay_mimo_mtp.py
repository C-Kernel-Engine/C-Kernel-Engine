"""Full-prefix MiMo reference over the original BF16 checkpoint, outside native execution."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import torch
from safetensors import safe_open
from torch.nn import functional as F

from tests.test_v8_mimo_mtp import check_entry


@torch.no_grad()
def reference(folder, tokens, *, packed=False, q8_activations=False):
    mapping = json.loads((folder/"model.safetensors.index.json").read_text())["weight_map"]
    c = json.loads((folder/"config.json").read_text())

    def get(name, rows=None, *, raw=False):
        with safe_open(folder/mapping[name], framework="pt") as shard:
            tensor = shard.get_tensor(name)
            result = (tensor if rows is None else tensor[rows]).float()
            if packed and not raw and result.ndim == 2 and name.removesuffix(".weight")+".bias" not in mapping:
                # Recompute quantization from checkpoint tensors without reading the packed arena.
                for chunk in result.split(1024):
                    blocks = chunk.view(-1, 32)
                    scale = (blocks.abs().amax(1, keepdim=True)/127).half().float().clamp_min_(2**-24)
                    blocks.div_(scale).round_().clamp_(-127, 127).mul_(scale)
            return result

    def norm(x, name):
        if ordered:
            import numpy as np
            mean = np.cumsum(x.numpy()**2, axis=-1)[:, -1:] / x.shape[-1]
            return x * torch.from_numpy(1 / np.sqrt(mean + c["rms_norm_eps"])) * get(name+".weight")
        return F.rms_norm(x, (x.shape[-1],), get(name+".weight"), c["rms_norm_eps"])

    def proj(x, name):
        bias = get(name+".bias") if name+".bias" in mapping else None
        if ordered:
            weight = get(name+".weight", raw=True)
            if bias is not None:
                return F.linear(x.double(), weight.double(), bias.double()).float()
            from tests.mtp_q8_oracle import projection
            return torch.from_numpy(projection(x.numpy(), weight.numpy()))
        if q8_activations and bias is None:
            blocks = x.reshape(-1, 32)
            peak = blocks.abs().amax(1, keepdim=True)
            scale = (peak/127).half().float()
            inv = torch.where(scale == 0, 0., 127/peak)
            x = ((blocks*inv).round().clamp(-127, 127)*scale).reshape_as(x)
        return F.linear(x, get(name+".weight"), bias)

    def layer(x, prefix):
        z = norm(x, prefix+"input_layernorm")
        d = c["head_dim"]
        q, k, v = [proj(z, prefix+"self_attn."+s+"_proj").reshape(len(x), -1, d).transpose(0, 1)
                   for s in "qkv"]
        frequencies = c["rope_theta"]**(-torch.arange(0, d, 2).float()/d)
        if ordered:
            frequencies = c["rope_theta"]**(-torch.arange(0, d, 2).double()/d)
        t = torch.outer(torch.arange(len(x), dtype=frequencies.dtype), frequencies).repeat(1, 2)

        def rope(a):
            left, right = a.chunk(2, -1)
            return a*t.cos().float() + torch.cat((-right, left), dim=-1)*t.sin().float()

        if ordered:
            repeat = q.shape[0] // k.shape[0]
            kt = rope(k).repeat_interleave(repeat, 0).transpose(1, 2)
            scores = ((rope(q).double() @ kt.double()) / d**.5).float()
            scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
            a = (scores.double().softmax(-1) @ v.repeat_interleave(repeat, 0).double()).float()
        else:
            a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True, enable_gqa=True)
        x = x + proj(a.transpose(0, 1).reshape(len(x), -1), prefix+"self_attn.o_proj")
        z = norm(x, prefix+"post_attention_layernorm")
        m = prefix+"mlp."
        return x + proj(F.silu(proj(z, m+"gate_proj"))*proj(z, m+"up_proj"), m+"down_proj")

    ordered = False
    table = get("model.embed_tokens.weight", tokens)
    x = table
    for i in range(c["num_hidden_layers"]):
        x = layer(x, f"model.layers.{i}.")
    hidden = norm(x, "model.norm")
    pred = proj(hidden, "lm_head").argmax(-1).tolist()
    ordered = q8_activations
    p = "model.mtp_layers.0."
    draft = proj(torch.cat([norm(hidden[:-1], p+"hidden_layernorm"),
                            norm(table[1:], p+"token_layernorm")], dim=-1), p+"input_proj")
    out = norm(layer(draft, p), p+"final_layernorm")
    return pred, hidden[:-1].numpy(), (out.numpy(), proj(out, "lm_head").numpy())


def replay(checkpoint, bundle, prompt, count, depth, *, packed=False, batch=False, trials=1,
           q8_activations=False):
    if q8_activations and not packed:
        raise ValueError("Q8 activations require packed weights")
    if trials <= 0 or depth <= 0 or count <= 0 or len(prompt) < 2:
        raise ValueError("need a prompt pair and positive depth and count")
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=bundle, check=True)

    modes = {"baseline": ["0"], "assisted": [str(depth)]}
    if batch:
        modes["batched"] = ["--batch", str(depth)]
    elapsed = {name: [] for name in modes}
    results = {}
    for trial in range(trials):
        # Rotate first position so repeated trials share cold-start costs.
        order = list(modes)
        start = trial % len(order)
        for name in order[start:] + order[:start]:
            before = time.perf_counter()
            result = json.loads(subprocess.check_output(
                ["./decode", *modes[name], str(count), *map(str, prompt)], cwd=bundle, env={}))
            elapsed[name].append(time.perf_counter() - before)
            if results.setdefault(name, result) != result:
                raise ValueError(f"nondeterministic {name} replay")
            print(name, elapsed[name][-1], result, flush=True)
    baseline, assisted = results["baseline"], results["assisted"]
    if batch and results["batched"] != assisted:
        raise ValueError(f"serial/batch disagreement: {results}")
    ids = baseline["tokens"]
    if (len(ids) != count or assisted["tokens"] != ids or not assisted["proposed"]
            or sum(assisted[k] for k in ("accepted", "corrections", "bonuses")) != count):
        raise ValueError(f"native disagreement: {baseline} vs {assisted}")
    # Each output is checked at its causal predecessor, including corrections.
    tokens = prompt + ids[:-1]
    pred, previous, expected = reference(checkpoint, tokens, packed=packed, q8_activations=q8_activations)
    if pred[len(prompt)-1:] != ids:
        raise ValueError(f"target differs from PyTorch: {pred[len(prompt)-1:]} vs {ids}")
    check_entry(bundle, "draft", tokens[1:], expected, previous)
    print(json.dumps(dict(**results, wall_seconds=elapsed, draft_ids=expected[1].argmax(1).tolist())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--prompt", nargs="+", type=int, default=[9707, 11, 1879])
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--q8-activations", action="store_true")
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    replay(args.checkpoint, args.bundle, args.prompt, args.count, args.depth, packed=args.packed,
           batch=args.batch, trials=args.trials, q8_activations=args.q8_activations)
