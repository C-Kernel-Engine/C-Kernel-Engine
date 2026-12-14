"""Compare streaming Granite C logits with a batched, uncached PyTorch oracle."""

import argparse
import ctypes as C
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from .runtime import Checkpoint, Decoder


def oracle(model, ids):
    weights = {}
    for (key, shape, _), w in zip(model.params, model.weights):
        buf = (C.c_uint16 * w.elements).from_address(w.data)
        weights[key] = torch.frombuffer(buf, dtype=torch.bfloat16).view(shape)
    t = len(ids)
    emb = weights["model.embed_tokens.weight"]
    x = emb[ids].double() * 12

    def norm(x, w):
        return F.rms_norm(x, (x.shape[-1],), w.double(), 1e-5)

    def mlp(x, w1, w2):
        a, b = F.linear(x, w1.double()).chunk(2, -1)
        return F.linear(F.silu(a) * b, w2.double())

    for layer, kind in enumerate(model.config.layers):

        def get(k):
            return weights[f"model.layers.{layer}." + k]

        def proj(k, x):
            return F.linear(x, get(k + ".weight").double())

        u = norm(x, get("input_layernorm.weight"))
        if kind == "attention":
            q, k, v = [
                proj("self_attn." + key + "_proj", u).view(t, -1, 128).transpose(0, 1)
                for key in "qkv"
            ]
            a = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(3, 0),
                v.repeat_interleave(3, 0),
                is_causal=True,
                scale=1 / 128,
            )
            branch = proj("self_attn.o_proj", a.transpose(0, 1).reshape(t, -1))
        else:
            z, raw, dt = proj("mamba.in_proj", u).split((3072, 3328, 48), -1)
            conv = F.conv1d(
                raw.T,
                get("mamba.conv1d.weight").double(),
                get("mamba.conv1d.bias").double(),
                padding=3,
                groups=3328,
            )
            h, b, c = F.silu(conv[:, :t].T).split((3072, 128, 128), -1)
            dt = F.softplus(dt + get("mamba.dt_bias").double())
            # Closed form causal scan using cumulative elapsed time.
            time = dt.cumsum(0)
            elapsed = (time[:, None] - time[None, :]).clamp_min(0)
            decay = (-elapsed * get("mamba.A_log").double().exp()).exp()
            kernel = (c @ b.T).tril().unsqueeze(-1) * decay * dt[None, :, :]
            h = h.reshape(t, 48, 64)
            y = (
                torch.einsum("ijh,jhd->ihd", kernel, h)
                + h * get("mamba.D").double()[:, None]
            )
            branch = proj(
                "mamba.out_proj",
                norm(y.flatten(1) * F.silu(z), get("mamba.norm.weight")),
            )
        x = x + 0.22 * branch
        u = norm(x, get("post_attention_layernorm.weight"))
        mix = mlp(
            u,
            get("shared_mlp.input_linear.weight"),
            get("shared_mlp.output_linear.weight"),
        )
        logits = proj("block_sparse_moe.router.layer", u)
        scores, top = logits.topk(6)
        probs = scores.softmax(-1)
        for e in top.unique().tolist():
            row, col = torch.where(top == e)
            result = mlp(
                u[row],
                get("block_sparse_moe.input_linear.weight")[e],
                get("block_sparse_moe.output_linear.weight")[e],
            )
            mix[row] += result * probs[row, col, None]
        x = x + 0.22 * mix
    return F.linear(norm(x, weights["model.norm.weight"]), emb.double()) / 6


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    tok = Tokenizer.from_file(str(args.root / "tokenizer.json"))
    ids = tok.encode("The capital of France is").ids
    model = Checkpoint(args.root)
    decoder = Decoder(model, args.out, len(ids))
    actual = torch.stack([torch.from_numpy(decoder.step(i)) for i in ids])
    ref = oracle(model, ids)
    torch.testing.assert_close(actual, ref, rtol=1e-9, atol=1e-9)
    report = dict(
        tokens=ids,
        count=ref.numel(),
        max_abs=(actual - ref).abs().max().item(),
        prediction=tok.decode([int(actual[-1].argmax())]),
    )
    print(report)
    (args.out / "granite.json").write_text(json.dumps(report, indent=2))
