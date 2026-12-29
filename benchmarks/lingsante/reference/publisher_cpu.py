"""Independent CPU comparison with pinned publisher components, without CKE.

The publisher's fused KDA depends on FLA. Use a PyTorch convolution and
batched matrix recurrence for this one component. This is not an unmodified
publisher runtime. The publisher MLP is used as written (no clamping).
"""

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from fp8_reference import Checkpoint, restore
from ranges import fetch

SOURCE = "c2509bf7ac580c262e2581d34d6403aa21682d2e10beb9ad85ad8820a7e33a40"


def components(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("unrecognized publisher module")
    names = {
        "BailingMoeV3RMSNorm",
        "BailingMoeV3Gate",
        "BailingMoeV3MLP",
        "BailingMoeV3SparseMoeBlock",
        "BailingMoeV3MultiLatentAttention",
        "rotate_half",
        "apply_rotary_pos_emb_interleave",
        "repeat_kv2",
        "eager_attention_forward",
    }
    tree = ast.parse(raw)
    tree.body = [
        x
        for x in tree.body
        if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names
    ]
    scope = dict(
        torch=torch,
        nn=nn,
        F=F,
        math=math,
        ACT2FN={"silu": F.silu},
        deprecate_kwarg=lambda *a, **k: lambda fn: fn,
    )
    import __future__

    exec(
        compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag),
        scope,
    )
    return SimpleNamespace(**scope)


def delta(x, w):
    def linear(p):
        return F.linear(x, w["attention." + p + "_proj"])

    def conv(p):
        data = linear(p).T[None]
        weight = w["attention." + p + "_conv1d"].reshape(8192, 1, 4)
        return F.silu(F.conv1d(F.pad(data, (3, 0)), weight, groups=8192)[0].T).reshape(
            -1, 64, 128
        )

    q, k, v = map(conv, "qkv")
    q, k = [t / torch.sqrt((t * t).sum(-1, keepdim=True) + 1e-6) for t in (q, k)]
    g = (linear("f") + w["attention.dt_bias"].reshape(1, -1)).view(-1, 64, 128)
    decay = torch.exp(-5 * torch.sigmoid(g * w["attention.A_log"].reshape(64, 1).exp()))
    beta = linear("b").sigmoid()
    state = x.new_zeros((64, 128, 128))
    result = []
    for i in range(len(x)):
        state.mul_(decay[i, :, None, :])
        error = v[i] - torch.bmm(state, k[i, :, :, None]).squeeze(-1)
        state.baddbmm_(error[:, :, None] * beta[i, :, None, None], k[i, :, None, :])
        result.append(torch.bmm(state, q[i, :, :, None]).squeeze(-1) / math.sqrt(128))
    out = F.rms_norm(torch.stack(result), (128,), w["attention.o_norm"], 1e-6)
    return F.linear(out.flatten(1) * linear("g").sigmoid(), w["attention.o_proj"])


def module(cls, args, w, prefix):
    with torch.device("meta"):
        m = cls(*args)
    m.load_state_dict(
        {k: w[(prefix + k).removesuffix(".weight")] for k in m.state_dict()},
        assign=True,
    )
    return m.eval()


def attention(api, cfg, i, x, w):
    if i % 8 != 7:
        return delta(x, w)
    m = module(api.BailingMoeV3MultiLatentAttention, (cfg, i), w, "attention.")
    theta = torch.outer(
        torch.arange(len(x)), cfg.rope_theta ** (-torch.arange(32) / 32)
    ).repeat(1, 2)[None]
    mask = torch.full((len(x), len(x)), float("-inf")).triu(1)[None, None]
    return m(x[None], (theta.cos(), theta.sin()), mask)[0][0]


@torch.inference_mode()
def replay(api, cfg, cp, tokens):
    [(file, start, _, _)] = cp.groups["model.word_embeddings.weight"]
    rows = [
        fetch(file, start + t * 8192, start + (t + 1) * 8192).read_bytes()
        for t in tokens
    ]
    x = (
        torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.bfloat16)
        .float()
        .view(-1, 4096)
    )
    for i in range(72):
        prefix = f"model.layers.{i}."
        w = restore(cp.load(cp.prefetch([(i, None)])), prefix)

        def norm(x, key):
            m = api.BailingMoeV3RMSNorm(4096, eps=1e-6)
            m.weight.copy_(w[key])
            return m(x)

        x = x + attention(api, cfg, i, norm(x, "input_layernorm"), w)
        z = norm(x, "post_attention_layernorm")
        ids = []
        if i < 4:
            y = module(api.BailingMoeV3MLP, (cfg, cfg.intermediate_size), w, "mlp.")(z)
        else:
            gate = module(api.BailingMoeV3Gate, (cfg,), w, "mlp.gate.")
            ids, r, _ = gate(z)
            y = module(api.BailingMoeV3MLP, (cfg, 1280), w, "mlp.shared_experts.")(z)

            class Experts:
                def __len__(self):
                    return 512

                def __getitem__(self, j):
                    weights = restore(
                        cp.load(cp.prefetch([(i, j)])), prefix + f"mlp.experts.{j}."
                    )
                    return module(api.BailingMoeV3MLP, (cfg, 1280), weights, "")

            y = y + api.BailingMoeV3SparseMoeBlock.moe_infer(
                SimpleNamespace(experts=Experts()), z, ids, r
            )
            ids = ids.tolist()
        x = x + y
        print(
            json.dumps(dict(layer=i, ids=ids, rms=x.square().mean().sqrt().item())),
            flush=True,
        )
        del w
    head = cp.load(cp.prefetch(["model.norm.weight", "lm_head.weight"]))
    return F.linear(
        F.rms_norm(x, (4096,), head["model.norm.weight"].float(), 1e-6),
        head["lm_head.weight"].float(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fetch-missing", action="store_true")
    p.add_argument("--tokens", type=int, nargs="+", default=[14455, 341])
    a = p.parse_args()
    os.environ["LING_OFFLINE"] = "0" if a.fetch_missing else "1"
    torch.set_num_threads(4)
    cp = Checkpoint()
    cfg = SimpleNamespace(**json.loads(Path("config.json").read_bytes()))
    cfg._attn_implementation = "eager"
    logits = replay(components(a.source), cfg, cp, a.tokens)
    if not logits.isfinite().all():
        raise ValueError("nonfinite output")
    logits.numpy().tofile(a.out)
    print(logits.argmax(-1).tolist())
