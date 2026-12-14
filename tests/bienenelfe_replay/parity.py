"""Independent CPU autograd replay. No PyTorch calls in native model arithmetic."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .runtime import Checkpoint, Decoder, run


class Reference:
    def __init__(self, model, tokens, labels):
        self.model = model
        self.c = model.config
        self.tokens = tokens
        self.labels = torch.tensor(labels)
        self.sources = {
            name: safe_open(model.root / name, framework="pt", device="cpu")
            for name in model.files
        }
        self.report = {}
        self.pending = {}
        self.live = {}
        self.routes = {}
        self.expected = [
            (i, event)
            for i in range(len(self.c.layers))
            for event in ((-1, -2) if self.c.experts else (-1,))
        ]
        self.expected.append((len(self.c.layers), -4))
        self.expected.extend(
            (i, event)
            for i in reversed(range(len(self.c.layers)))
            for event in (-4, -3)
        )
        self.expected.append((0, -5))
        raw = self.tensor("model.embed_tokens.weight")
        self.states = [raw[tokens].double()]
        with torch.no_grad():
            for i in range(len(self.c.layers)):
                self.states.append(self.layer(i, self.states[-1]))
                self.live.clear()

    def tensor(self, name):
        return self.sources[self.model.index[name]].get_tensor(name)

    def weight(self, name):
        if name not in self.live:
            x = self.tensor(name)
            if x.dtype == torch.float8_e4m3fn:
                b = self.c.block
                scales = self.tensor(name + "_scale_inv").double()
                x = x.double().reshape(len(x) // b, b, -1, b) * scales[:, None, :, None]
                x = x.reshape(scales.shape[0] * b, -1)
            self.live[name] = x.double().requires_grad_(torch.is_grad_enabled())
        return self.live[name]

    def norm(self, x, name):
        return F.rms_norm(x, (x.shape[-1],), self.weight(name + ".weight"), self.c.eps)

    def layer(self, i, x):
        c, t = self.c, len(x)
        prefix = f"model.layers.{i}."
        u = self.norm(x, prefix + "input_layernorm")
        att = prefix + "self_attn."

        def project(key, heads):
            y = F.linear(u, self.weight(att + key + "_proj.weight")).view(t, heads, c.d)
            if key != "v":
                if c.experts:
                    y = self.norm(y, att + key + "_norm")
                if c.layers[i] or not c.experts or c.qwen_moe:
                    freq = c.theta ** (
                        -torch.arange(0, c.d, 2, dtype=torch.float64) / c.d
                    )
                    angles = torch.outer(torch.arange(t, dtype=torch.float64), freq)
                    z = torch.view_as_complex(torch.stack(y.chunk(2, dim=-1), dim=-1))
                    z = z * torch.polar(torch.ones_like(angles), angles)[:, None, :]
                    y = torch.cat([z.real, z.imag], dim=-1)
            return y.transpose(0, 1).repeat_interleave(c.h // heads, dim=0)

        q, k, v = project("q", c.h), project("k", c.kv), project("v", c.kv)
        dist = torch.arange(t)[:, None] - torch.arange(t)[None, :]
        mask = (dist >= 0) & (dist < (c.window if c.layers[i] else t))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = F.linear(
            y.transpose(0, 1).reshape(t, -1), self.weight(att + "o_proj.weight")
        )
        if c.experts and not c.qwen_moe:
            y = self.norm(y, prefix + "post_attn_norm")
        res = x + y
        ff = self.norm(res, prefix + "post_attention_layernorm")
        mlp = prefix + "mlp."

        def expert(a, name):
            def lin(b, key):
                return F.linear(b, self.weight(mlp + name + key + "_proj.weight"))

            return lin(F.silu(lin(a, "gate")) * lin(a, "up"), "down")

        if not c.experts:
            return res + expert(ff, "")
        scores = F.linear(ff, self.weight(mlp + "gate.weight"))
        bias = (
            0 if c.qwen_moe else self.tensor(prefix + "moe.router.expert_bias").double()
        )
        ids = torch.argsort(scores + bias, dim=-1, stable=True, descending=True)[
            :, : c.k
        ]
        self.routes[i] = ids
        weights = (
            scores.softmax(-1).gather(1, ids)
            if c.qwen_moe
            else torch.sigmoid(scores.gather(1, ids))
        )
        if c.qwen_moe:
            weights = weights / weights.sum(1, keepdim=True)
        y = torch.zeros_like(ff) if c.qwen_moe else expert(ff, "shared_experts.")
        for eid in ids.unique().tolist():
            rows, cols = torch.where(ids == eid)
            out = expert(ff[rows], f"experts.{eid}.")
            y = y.index_add(0, rows, out * weights[rows, cols, None])
        return res + (y if c.qwen_moe else self.norm(y, prefix + "post_ffn_norm"))

    def compare(self, group, name, actual, expected):
        x = np.asarray(actual).reshape(-1)
        y = expected.detach().numpy().reshape(-1)
        if len(x) != len(y):
            raise ValueError(f"size mismatch: {name}")
        row = self.report.setdefault(
            group, dict(tensors=0, elements=0, max_abs=0, worst=None)
        )
        row["tensors"] += 1
        row["elements"] += len(x)
        for a in range(0, len(x), 1 << 20):
            xx, yy = x[a : a + (1 << 20)], y[a : a + (1 << 20)]
            delta = np.abs(xx - yy)
            if not np.isfinite(delta).all() or np.any(delta > 1e-8 + 1e-7 * np.abs(yy)):
                raise ValueError(
                    f"{group} mismatch {name} at chunk {a}, max abs {delta.max()}"
                )
            if delta.max() > row["max_abs"]:
                row.update(max_abs=float(delta.max()), worst=name)

    def flush(self):
        for name, value in self.live.items():
            if name not in self.pending or value.grad is None:
                raise ValueError(f"missing gradient {name}")
            self.compare("parameters", name, self.pending.pop(name), value.grad)
        if self.pending:
            raise ValueError(f"unexpected gradient {next(iter(self.pending))}")
        self.live.clear()

    def event(self, layer, slot, buf):
        if slot < 0 and (not self.expected or self.expected.pop(0) != (layer, slot)):
            raise ValueError(f"unexpected execution event {layer} {slot}")
        if slot == -1:
            self.compare("hidden", str(layer), buf, self.states[layer + 1])
        elif slot == -2:
            np.testing.assert_array_equal(buf, self.routes[layer].numpy().reshape(-1))
        elif slot == -4:
            self.flush()
            x = self.states[layer].detach().requires_grad_()
            if layer == len(self.c.layers):
                pred = F.linear(
                    self.norm(x, "model.norm"), self.weight("lm_head.weight")
                )
                loss = F.cross_entropy(pred, self.labels)
                loss.backward()
                self.logits, self.loss = pred.detach(), loss.detach()
            else:
                self.layer(layer, x).backward(self.dx)
            self.dx = x.grad
        elif slot == -3:
            self.compare("hidden_gradients", str(layer), buf, self.dx)
        elif slot == -5:
            self.flush()
            self.compare("embedding_rows", "model.embed_tokens.weight", buf, self.dx)
        else:
            name = self.model.params[slot][0]
            if name == "lm_head.weight":
                self.compare("parameters", name, buf, self.live.pop(name).grad)
            elif name in self.pending:
                self.pending[name] += buf
            else:
                self.pending[name] = buf.copy()


def verify(model, ids, labels, output):
    ref = Reference(model, ids, labels)
    memory = {}
    logits, loss = run(model, ids, output, labels, ref.event, memory=memory)
    if ref.expected or ref.live or ref.pending:
        raise ValueError("incomplete forward or reverse schedule")
    ref.compare("logits", "all vocabulary rows", logits, ref.logits)
    ref.compare("loss", "cross_entropy", loss, ref.loss)
    decoder = Decoder(model, output, len(ids))
    for t, token in enumerate(ids):
        ref.compare("cached_logits", str(t), decoder.step(token), ref.logits[t])
    if not np.array_equal(logits.argmax(1), ref.logits.argmax(1).numpy()):
        raise ValueError("greedy tokens differ")
    return dict(
        status="PASS",
        precision="dequantized FP64 reference",
        tokens=ids,
        labels=labels,
        next_ids=logits.argmax(1).tolist(),
        loss=loss,
        layers=len(model.config.layers),
        routes=sum(v.numel() for v in ref.routes.values()),
        checks=ref.report,
        memory=memory,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--text", default="The capital of France is Paris")
    args = p.parse_args()
    tok = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    ids = tok.encode(args.text).ids
    report = verify(Checkpoint(args.checkpoint), ids[:-1], ids[1:], args.output)
    report["text"] = args.text
    report["next"] = tok.decode(report["next_ids"][-1:])
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "parity.json").write_text(result)
    print(result)
