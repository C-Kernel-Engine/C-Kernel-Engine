"""Layer-streaming research benchmark, one CPU sequence. Run in a private cache."""

import argparse
import ctypes as c
import json
import math
import mmap
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from ranges import Checkpoint as Ranges, fetch


class Checkpoint(Ranges):
    def load(self, requests):
        import torch

        result = {}
        for task, entries in requests:
            data = bytearray(task.result().read_bytes())
            for k, (a, n, t) in entries.items():
                dtype = {
                    "BF16": torch.bfloat16,
                    "F32": torch.float32,
                    "F8_E4M3": torch.float8_e4m3fn,
                }[t["dtype"]]
                result[k] = torch.frombuffer(
                    memoryview(data)[a : a + n], dtype=dtype
                ).view(t["shape"])
        return result


def norm(x, w):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w


def restore(data, prefix):
    result = {}
    for key, w in data.items():
        if not key.startswith(prefix) or key.endswith("_scale_inv"):
            continue
        if w.dtype == torch.float8_e4m3fn:
            n, k = w.shape
            scale = data[key + "_scale_inv"]
            if (
                list(scale.shape) != [math.ceil(n / 128), k // 128]
                or not (scale > 0).all()
            ):
                raise ValueError(key)
            w = w.float().reshape(n, k // 128, 128)
            w.mul_(scale.repeat_interleave(128, dim=0)[:n, :, None])
            w = w.view(n, k)
        result[key[len(prefix) :].removesuffix(".weight")] = w.float()
    return result


def kda(x, w, state):
    def projected(p):
        return (x @ w["attention." + p + "_proj"].T).view(-1, 64, 128)

    def conv(p):
        z = projected(p)
        history = state.get(p, x.new_zeros(3, 64, 128))
        z = torch.cat((history, z))
        state[p] = z[-3:].clone()
        return F.silu(
            (z.unfold(0, 4, 1) * w["attention." + p + "_conv1d"].view(64, 128, 4)).sum(
                -1
            )
        )

    q, k, v = map(conv, "qkv")
    q, k = [z * torch.rsqrt(z.square().sum(-1, keepdim=True) + 1e-6) for z in (q, k)]
    f = projected("f") + w["attention.dt_bias"].view(64, 128)
    decay = torch.exp(-5 * torch.sigmoid(f * w["attention.A_log"].exp()[:, None]))
    beta = torch.sigmoid(x @ w["attention.b_proj"].T)
    s = state.get("s", x.new_zeros(64, 128, 128))
    out = []
    for i in range(len(x)):
        s = s * decay[i, :, :, None]
        delta = (v[i] - (s * k[i, :, :, None]).sum(1)) * beta[i, :, None]
        s = s + k[i, :, :, None] * delta[:, None, :]
        out.append((s * q[i, :, :, None]).sum(1) / math.sqrt(128))
    state["s"] = s
    z = norm(torch.stack(out), w["attention.o_norm"]) * projected("g").sigmoid()
    return z.flatten(1) @ w["attention.o_proj"].T


def mla(x, w, state):
    def project(p, z):
        return z @ w["attention." + p].T

    q = project(
        "q_b_proj", norm(project("q_a_proj", x), w["attention.q_a_layernorm"])
    ).view(-1, 64, 192)
    latent, kr = project("kv_a_proj_with_mqa", x).split([512, 64], -1)
    k, v = (
        project("kv_b_proj", norm(latent, w["attention.kv_a_layernorm"]))
        .view(-1, 64, 256)
        .chunk(2, -1)
    )
    start = len(state.get("k", []))
    pos = torch.arange(start, start + len(x))
    theta = pos[:, None, None] * 6000000.0 ** (-torch.arange(32) / 32)

    def rope(z):
        a, b = z[..., ::2], z[..., 1::2]
        return torch.stack(
            (a * theta.cos() - b * theta.sin(), a * theta.sin() + b * theta.cos()), -1
        ).flatten(-2)

    q = torch.cat((q[..., :128], rope(q[..., 128:])), -1)
    k = torch.cat((k, rope(kr[:, None]).expand(-1, 64, -1)), -1)
    if start:
        k, v = torch.cat((state["k"], k)), torch.cat((state["v"], v))
    state.update(k=k, v=v)
    scores = torch.einsum("thd,shd->ths", q, k) / math.sqrt(192)
    scores.masked_fill_(torch.arange(len(k)) > pos[:, None, None], -torch.inf)
    z = torch.einsum("ths,shd->thd", scores.softmax(-1), v)
    return project("dense", (z * project("g_proj", x).sigmoid()[:, :, None]).flatten(1))


def ptr(x):
    if not x.is_contiguous():
        raise ValueError("non-contiguous tensor")
    return c.c_void_p(x.data_ptr())


def check(status):
    if status:
        raise RuntimeError(f"kernel returned {status}")


def route(lib, x, w):
    lib.grouped_sigmoid_router_checked_f32.argtypes = (
        [c.c_void_p, c.c_size_t] * 4
        + [c.c_size_t] * 3
        + [c.c_float, c.c_size_t, c.c_size_t]
    )
    logits = x @ w["mlp.gate"].T
    bias = w["mlp.gate.expert_bias"]
    if (
        logits.shape != (len(x), 512)
        or bias.shape != (512,)
        or logits.dtype != torch.float32
        or bias.dtype != torch.float32
    ):
        raise ValueError("invalid router inputs")
    ids = torch.empty(len(x), 8, dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=torch.float32)
    check(
        lib.grouped_sigmoid_router_checked_f32(
            ptr(logits),
            logits.numel(),
            ptr(bias),
            512,
            ptr(ids),
            ids.numel(),
            ptr(weights),
            weights.numel(),
            len(x),
            512,
            8,
            c.c_float(2.5),
            8,
            4,
        )
    )
    p = logits.sigmoid()
    scores = (p + bias).view(-1, 8, 64)
    selected = scores.topk(2).values.sum(-1).topk(4).indices
    mask = torch.zeros_like(scores[:, :, 0], dtype=torch.bool).scatter_(
        1, selected, True
    )
    ref = scores.masked_fill(~mask[:, :, None], -torch.inf).flatten(1).topk(8).indices
    torch.testing.assert_close(ids.long(), ref)
    r = p.gather(1, ref)
    torch.testing.assert_close(
        weights, 2.5 * r / r.sum(-1, keepdim=True), atol=1e-6, rtol=1e-5
    )
    return ids, weights


def ffn(x, w, prefix, limit, linear):
    def proj(p, z):
        return linear(z, w[prefix + p + "_proj"])

    g, u = proj("gate", x), proj("up", x)
    if limit:
        g, u = g.clamp_max(limit), u.clamp(-limit, limit)
    return proj("down", F.silu(g) * u)


def dense(x, w):
    return x @ w.T


def embed(cp, lib, tokens):
    """Stage only selected BF16 rows at their true offsets in a sparse virtual table."""
    [(file, start, end, entries)] = cp.groups["model.word_embeddings.weight"]
    offset, length, meta = entries["model.word_embeddings.weight"]
    vocab, width = meta["shape"]
    stride = 2 * width
    if (
        meta["dtype"] != "BF16"
        or offset
        or length != end - start
        or length != vocab * stride
        or (vocab, width) != (157184, 4096)
    ):
        raise ValueError("unexpected embedding table")
    if not 0 < len(tokens) <= 262144 or any(
        type(i) is not int or not 0 <= i < vocab for i in tokens
    ):
        raise ValueError("invalid embedding IDs")
    ids = (c.c_int32 * len(tokens))(*tokens)
    result = torch.empty((len(tokens), width), dtype=torch.float32)
    lookup = lib.embedding_forward_bf16_fp32
    lookup.argtypes = [
        c.POINTER(c.c_int32),
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_void_p,
        c.c_void_p,
    ] + [c.c_int] * 4
    lookup.restype = None
    with mmap.mmap(-1, length, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as table:
        for token in set(tokens):
            at = token * stride
            table[at : at + stride] = fetch(
                file, start + at, start + at + stride
            ).read_bytes()
        address = c.addressof(c.c_char.from_buffer(table))
        lookup(
            ids,
            len(tokens),
            vocab,
            address,
            None,
            result.data_ptr(),
            width,
            width,
            len(tokens),
            0,
        )
    return result


def step(cp, lib, cfg, states, tokens, linear, log):
    x = embed(cp, lib, tokens)
    for i in range(72):
        start = time.monotonic()
        prefix = f"model.layers.{i}."
        w = restore(cp.load(cp.prefetch([(i, None)])), prefix)
        attention = mla if i % 8 == 7 else kda
        x = x + attention(norm(x, w["input_layernorm"]), w, states[i])
        z = norm(x, w["post_attention_layernorm"])
        chosen = []
        if i < 4:
            y = ffn(z, w, "mlp.", 0, dense)
        else:
            ids, r = route(lib, z, w)
            chosen = ids.tolist()
            active = sorted(set(ids.flatten().tolist()))
            requests = [cp.prefetch([(i, j)]) for j in active]
            y = ffn(
                z,
                w,
                "mlp.shared_experts.",
                cfg["share_expert_swiglu_limit_list"][i],
                dense,
            )
            for j, req in zip(active, requests):
                rows, rank = torch.where(ids == j)
                bank = restore(cp.load(req), prefix + f"mlp.experts.{j}.")
                y[rows] += r[rows, rank, None] * ffn(
                    z[rows], bank, "", cfg["expert_swiglu_limit_list"][i], linear
                )
        x = x + y
        if not x.isfinite().all():
            raise ValueError(i)
        log(
            {
                "layer": i,
                "seconds": time.monotonic() - start,
                "rms": x.square().mean().sqrt().item(),
                "ids": chosen,
            }
        )
        del w
    head = cp.load(cp.prefetch(["model.norm.weight", "lm_head.weight"]))
    return (
        norm(x[-1], head["model.norm.weight"].float())
        @ head["lm_head.weight"].float().T
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="Hello")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument(
        "--format", default="fp8", choices=["fp8", "iq1_s", "iq2_xxs", "iq3_xxs"]
    )
    args = p.parse_args()
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0))))
    cp = Checkpoint()
    cfg = json.loads(Path("config.json").read_text())
    lib = c.CDLL("./providers.so")
    tokenizer = Tokenizer.from_file("tokenizer.json")
    tokens = tokenizer.encode(args.prompt).ids
    if (
        not tokens
        or args.steps < 1
        or len(tokens) + args.steps - 1 > cfg["max_position_embeddings"]
    ):
        p.error(
            "expected a nonempty prompt and positive steps within the configured context"
        )
    states = [{} for i in range(72)]
    linear = dense
    if args.format != "fp8":
        from packed import Packed

        linear = Packed(lib, args.format)
    for index in range(args.steps):
        print(
            json.dumps({"tokens": tokens, "step": index, "format": args.format}),
            flush=True,
        )
        logits = step(
            cp,
            lib,
            cfg,
            states,
            tokens,
            linear,
            lambda row: print(json.dumps(row), flush=True),
        )
        if not logits.isfinite().all():
            raise ValueError("logits")
        logits.numpy().tofile(f"{args.format}-{index}.f32")
        tokens = logits.topk(5).indices.tolist()
        print(
            json.dumps(
                {"top": tokens, "strings": [tokenizer.decode([t]) for t in tokens]}
            ),
            flush=True,
        )
        tokens = tokens[:1]
