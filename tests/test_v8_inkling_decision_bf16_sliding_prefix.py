"""Independent replay of the generated pre-loop sliding layer composition."""

import hashlib
import json
import os
from contextlib import ExitStack
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_inkling_decision_bf16_ingress import released_request
from version.v8.decision.build_inkling_decision_bf16_ingress import WEIGHT_NAMES
from version.v8.decision.build_inkling_decision_bf16_sliding_prefix import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def causal_attention(torch, q, key, value, relative, sink, window):
    heads, rows, dim = q.shape
    distance = torch.arange(rows)[:, None] - torch.arange(key.shape[1])[None, :]
    bias = relative.gather(-1, distance.clamp(0, relative.shape[-1] - 1).expand(heads, -1, -1))
    bias = bias.masked_fill((distance < 0) | (distance >= relative.shape[-1]), 0)
    scores = (q @ key.transpose(-1, -2)) * (dim ** -0.5) + bias
    allow = (distance >= 0) & ((distance < window) if window else True)
    scores = scores.masked_fill(~allow, -torch.inf)
    attention = torch.softmax(torch.cat((scores, sink.T.unsqueeze(-1)), dim=-1).float(), dim=-1)
    return (attention[..., :-1].bfloat16() @ value).transpose(0, 1)


def pytorch_layer(torch, source, bank, weights, heads, kv_heads, dim, window, caps, top_k, *, first):
    import torch.nn.functional as F

    rows = source.shape[0]

    def norm(x, gamma=1):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * gamma

    def mix(x, query):
        states = norm(torch.stack((bank.float(), x.float()), dim=1))
        attention = torch.softmax((states @ query) / sqrt(x.shape[-1]), dim=1)
        return (states * attention[..., None]).sum(dim=1)

    def convolution(x, weight):
        x = x.float()
        taps = weight.shape[-1]
        left_padded = F.pad(x.T.unsqueeze(0), (taps - 1, 0))
        result = F.conv1d(left_padded, weight[:, None], groups=x.shape[-1])[0].T
        return ((x + result) / sqrt(taps + 1)).bfloat16()

    def clip(x, scale, cap):
        x = x.float() * scale
        factor = (cap / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
        return (x * factor).bfloat16()

    attention_mix = source if first else mix(source, weights["attn_res_query.weight"])
    normed = norm(attention_mix, weights["input_layernorm.weight"].float()).bfloat16()

    def project(name):
        return F.linear(normed, weights[name + "_proj.weight"])

    q = clip(project("q").reshape(rows, heads, dim), weights["q_clip.weight"], caps[0]).transpose(0, 1)
    relative = clip(project("relative").reshape(rows, heads, -1), weights["relative_clip.weight"], caps[1])
    relative = F.linear(relative, weights["relative_bank.weight"]).transpose(0, 1)
    key = convolution(project("k"), weights["k_conv.weight"]).reshape(rows, kv_heads, dim)
    key = clip(key, 1, caps[2]).transpose(0, 1)
    value = convolution(project("v"), weights["v_conv.weight"]).reshape(rows, kv_heads, dim)
    value = norm(value).bfloat16().transpose(0, 1)
    key = key.repeat_interleave(heads // kv_heads, dim=0)
    value = value.repeat_interleave(heads // kv_heads, dim=0)

    sink = project("sink")
    context = causal_attention(torch, q, key, value, relative, sink, window).reshape(rows, -1)
    gated = (context.float() * project("gate").float().sigmoid()).bfloat16()
    result = F.linear(gated, weights["out_proj.weight"])
    contribution = convolution(result, weights["attn_sconv.weight"]).float()

    residual = contribution if first else source.float() + contribution
    mlp_mix = mix(residual, weights["ffn_res_query.weight"])
    mlp_input = norm(mlp_mix, weights["ffn_norm.weight"]).bfloat16()
    scores = F.linear(mlp_input.float(), weights["router.weight"]).sigmoid()
    ids = (scores + weights["router.bias"]).topk(top_k, dim=-1).indices
    scores = scores.gather(-1, ids)
    scores = 8 * scores / scores.sum(dim=-1, keepdim=True)
    expert_sum = torch.zeros_like(residual)
    for expert in ids.unique(sorted=True).tolist():
        row, slot = torch.where(ids == expert)
        gate, up = F.linear(mlp_input[row], weights["experts.gate_up"][expert]).float().chunk(2, dim=-1)
        active = (4 * (gate / 4).tanh() * gate.sigmoid() * (25 * (up / 25).tanh())).bfloat16()
        out = F.linear(active, weights["experts.down"][expert]).float()
        expert_sum.index_add_(0, row, scores[row, slot, None] * out)
    mlp = convolution(expert_sum.bfloat16(), weights["mlp_sconv.weight"])
    return attention_mix.float(), residual, ids.sort(dim=-1).values, (residual + mlp.float()).bfloat16()


@pytest.mark.parametrize("layers", [2, 5])
def test_generated_sliding_prefix(tmp_path, layers):
    torch = pytest.importorskip("torch")
    caps = (2.0, 1.2, 2.0)
    graph, config, schema = build_circuit(
        4, layers=layers, vocabulary=17, width=12, heads=4, kv_heads=2, head_dim=6,
        relative_dim=3, band=2, window=3, experts=9, top_k=3, inner=7,
        query_clip=caps[0], relative_clip=caps[1], key_clip=caps[2],
    )
    generator = torch.Generator().manual_seed(8416)
    types = {"BF16": torch.bfloat16, "F32": torch.float32}
    weights = {name: (0.4 * torch.randn(shape, generator=generator)).to(types[dtype])
               for name, (shape, dtype) in schema.items()}
    check_prefix(tmp_path, graph, config, schema, weights, [2, 16, 0, 2], layers,
                 heads=4, kv_heads=2, dim=6, window=3, caps=caps, top_k=3)


def check_prefix(tmp_path, graph, config, schema, weights, token_ids, layers, *,
                 heads, kv_heads, dim, window, caps, top_k, released=False):
    import torch

    raw = {name: value.contiguous().view(torch.uint16).numpy() if value.dtype == torch.bfloat16
           else value.contiguous().numpy()
           for name, value in weights.items()}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)
    view("ids", np.int32)[:] = token_ids

    def reset_history():
        for name in graph["activation_buffers"]:
            if name.endswith("_history"):
                view(name).fill(0)

    reset_history()
    assert run(arena, len(arena)) == 0
    embedding = weights["embed.weight"][token_ids].float()
    bank = (embedding * torch.rsqrt(embedding.square().mean(-1, keepdim=True) + 1e-6)
            * weights["embed_norm.weight"].float()).bfloat16()
    state = bank
    prior_native = torch.from_numpy(view("embedded", np.uint16).copy()).view(torch.bfloat16)
    numerical_failures = []
    for layer in range(layers):
        prefix = f"layer{layer}." if layer else ""
        parameters = {name.removeprefix(prefix): value for name, value in weights.items() if name.startswith(prefix)}
        mix, residual, ids, state = pytorch_layer(
            torch, state, bank, parameters, heads, kv_heads, dim, window, caps, top_k, first=layer == 0,
        )
        observed_mix = torch.from_numpy(view(prefix + "attention_depth_mix")) if layer else prior_native.float()
        observed_residual = torch.from_numpy(view(prefix + "attention_residual"))
        expert_ids = torch.from_numpy(view(prefix + "expert_ids", np.int32)).long().sort(dim=-1).values
        actual = torch.from_numpy(view(prefix + "first_layer_output", np.uint16).copy()).view(torch.bfloat16)
        if released and layer:
            same_input = pytorch_layer(torch, prior_native, bank, parameters, heads, kv_heads, dim, window,
                                       caps, top_k, first=False)
            for name, observed, connected, isolated in (
                ("attention_depth_mix", observed_mix, mix, same_input[0]),
                ("attention_residual", observed_residual, residual, same_input[1]),
                ("output", actual.float(), state.float(), same_input[3].float()),
            ):
                for label, expected in (("connected", connected), ("same input", isolated)):
                    diff = (observed - expected).abs()
                    outside = (diff > 3e-3 + 1.6e-2 * expected.abs()).count_nonzero().item()
                    print(f"layer={layer} {name} {label} max_abs={diff.max().item():.8g} "
                          f"rms={diff.square().mean().sqrt().item():.8g} local_bound_exceeded={outside}/{diff.numel()}")
            def native(name):
                return torch.from_numpy(view(prefix + name, np.uint16).copy()).view(torch.bfloat16)

            repeated_heads = heads // kv_heads
            expected_context = causal_attention(
                torch, native("q_clip").transpose(0, 1),
                native("k_ready").repeat_interleave(repeated_heads, dim=0),
                native("v_ready").repeat_interleave(repeated_heads, dim=0),
                native("relative_logits").transpose(0, 1), native("sink"), window,
            )
            torch.testing.assert_close(native("attention_context"), expected_context, atol=0, rtol=0)
            torch.testing.assert_close(expert_ids, same_input[2])
            torch.testing.assert_close(expert_ids, ids)
            for label, comparisons in (
                ("same input", ((observed_mix, same_input[0]), (observed_residual, same_input[1]),
                                (actual.float(), same_input[3].float()))),
                ("connected", ((observed_mix, mix), (observed_residual, residual), (actual.float(), state.float()))),
            ):
                for name, (observed, expected) in zip(("depth mix", "residual", "output"), comparisons, strict=True):
                    wrong = (~((observed - expected).abs() <= 3e-3 + 1.6e-2 * expected.abs())).count_nonzero().item()
                    if wrong:
                        numerical_failures.append(f"layer {layer} {name} {label}: {wrong}/{expected.numel()} outside bounds")
        else:
            torch.testing.assert_close(observed_mix, mix, atol=3e-3, rtol=1.6e-2)
            torch.testing.assert_close(observed_residual, residual, atol=3e-3, rtol=1.6e-2)
            torch.testing.assert_close(expert_ids, ids)
            torch.testing.assert_close(actual.float(), state.float(), atol=3e-3, rtol=1.6e-2)
        prior_native = actual

    endpoint = f"layer{layers - 1}.first_layer_output"
    expected = view(endpoint, np.uint16).copy()
    view("ids", np.int32)[-1] = config["vocab_size"]
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view(endpoint, np.uint16), expected)
    if not released:
        reset_history()
        view("ids", np.int32)[:] = token_ids
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(view(endpoint, np.uint16), expected)
    assert not numerical_failures, "\n".join(numerical_failures)


def test_released_two_layer_prefix(tmp_path, released_request):
    import torch
    from safetensors import safe_open

    token_ids, _ = released_request
    root = Path(os.environ["CK_INKLING_DECISION_CHECKPOINT"])
    shards = {
        "model-00001-of-00013.safetensors": "584184a8a602689f934f93f1f7c8f3a5a13f10b41046b6b8de441321febaf7cc",
        "model-00002-of-00013.safetensors": "350990687a08657a4d457361f9794ddbbe18661f0881f89e281de36480006840",
    }
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    fields = WEIGHT_NAMES | {
        "q_clip.weight": "layers.0.attn.q_l2_clip.scale",
        "relative_clip.weight": "layers.0.attn.rel_l2_clip.scale",
        "relative_bank.weight": "layers.0.attn.rel_logits_proj.proj",
        "k_conv.weight": "layers.0.attn.k_sconv.weight",
        "v_conv.weight": "layers.0.attn.v_sconv.weight",
        "gate_proj.weight": "layers.0.attn.gate_attn.weight",
        "out_proj.weight": "layers.0.attn.wo_ud.weight",
        "attn_sconv.weight": "layers.0.attn_sconv.weight",
        "ffn_res_query.weight": "attn_res.mlp_queries.0",
        "ffn_norm.weight": "layers.0.mlp_norm.weight",
        "router.weight": "layers.0.mlp.gate.weight",
        "router.bias": "layers.0.mlp.gate.bias",
        "experts.gate_up": "layers.0.mlp.experts.w13_weight",
        "experts.down": "layers.0.mlp.experts.w2_weight",
        "mlp_sconv.weight": "layers.0.mlp_sconv.weight",
    }
    graph, config, schema = build_circuit(len(token_ids), layers=2)
    weights = {}
    with ExitStack() as stack:
        stores = {}
        for name, digest in shards.items():
            with (root / name).open("rb") as asset:
                assert hashlib.file_digest(asset, "sha256").hexdigest() == digest
            stores[name] = stack.enter_context(safe_open(root / name, framework="pt", device="cpu"))
        for name, (_, kind) in schema.items():
            if name == "layer1.attn_res_query.weight":
                source = "attn_res.attn_queries.1"
            elif name == "layer1.ffn_res_query.weight":
                source = "attn_res.mlp_queries.1"
            elif name.startswith("layer1."):
                source = fields[name.removeprefix("layer1.")].replace("layers.0.", "layers.1.")
            else:
                source = fields[name]
            value = stores[index[source]].get_tensor(source)
            if "sconv" in source:
                value = value.squeeze(1)
            if "rel_logits_proj" in source:
                value = value.T.contiguous()
            weights[name] = value.float() if kind == "F32" else value
    check_prefix(tmp_path, graph, config, schema, weights, token_ids.tolist(), 2, heads=24, kv_heads=8,
                 dim=128, window=1024, caps=(22.627416997969522, 8.0, 22.627416997969522),
                 top_k=8, released=True)
