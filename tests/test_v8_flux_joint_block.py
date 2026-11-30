"""Replay a five-stream BF16 joint block in generated C."""

import os
from pathlib import Path
import runpy
import subprocess

import numpy as np
import pytest

from version.v8.scripts.build_flux_joint_block_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def bits(torch, value):
    return value.contiguous().view(torch.uint16).numpy()


def check_native(folder, torch, lengths, weights, x, shift, scale, gates, cosine, sine, expected):
    rows, width = x.shape
    dim = cosine.shape[1] * 2
    inner = weights["mlp_in.gate_weight"].shape[0]
    graph, config, schema = build_circuit(rows, width, width // dim, len(lengths), inner)
    run, arena, view, _ = compile_checked_weight_graph(
        folder, graph, {k: bits(torch, w) if schema[k][1] == "BF16" else w.numpy()
                        for k, w in weights.items()}, schema, source_config=config,
    )
    for name, tensor in (("input", x), ("shifts", shift), ("scales", scale), ("gates", gates)):
        view(name, np.uint16)[:] = bits(torch, tensor)
    view("cosine")[:] = cosine.numpy()
    view("sine")[:] = sine.numpy()
    domains = view("stream_ids", np.int32)
    row_ids = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    domains[:] = row_ids
    ranges = view("ranges", np.int32)
    ranges[:] = [0, rows, rows, rows]
    assert run(arena, len(arena)) == 0
    metrics = {}
    for name, value in expected.items():
        raw = view(name, np.uint16)
        actual = (raw.astype(np.uint32) << 16).view(np.float32)
        reference = value.float().numpy()
        np.testing.assert_allclose(actual, reference, rtol=0.025, atol=0.004, err_msg=name)
        metrics[name] = (int(np.count_nonzero(actual != reference)), float(np.max(np.abs(actual - reference))))
    context = view("context", np.uint16)
    baseline = context.copy()
    final = view("output", np.uint16)
    final_baseline = final.copy()
    visual_start, visual_stop = lengths[0], lengths[0] + lengths[1]
    action_start = sum(lengths[:3])
    ranges[action_start] = [0, visual_start, visual_stop, rows]
    assert run(arena, len(arena)) == 0
    assert np.any(context[action_start] != baseline[action_start])
    assert np.any(final[action_start] != final_baseline[action_start])
    np.testing.assert_array_equal(context[:action_start], baseline[:action_start])
    ranges[:] = [0, rows, rows, rows]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(context, baseline)
    for invalid in (-1, len(lengths)):
        domains[-1] = invalid
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(context, baseline)
        np.testing.assert_array_equal(final, final_baseline)
    domains[:] = row_ids
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(context, baseline)
    np.testing.assert_array_equal(final, final_baseline)
    return metrics


def make_case(torch):
    lengths, width, heads = (2, 3, 1, 4, 2), 16, 2
    rows, dim = sum(lengths), width // heads
    rng = torch.Generator().manual_seed(976)

    def sample(shape, scale):
        return (torch.randn(shape, generator=rng) * scale).bfloat16()

    x = sample((rows, width), 0.4)
    shift, scale, gates = (sample((len(lengths), width), 0.28) for _ in range(3))
    phases = torch.randn((rows, dim // 2), generator=rng)
    weights = {
        "pre_norm.gamma": torch.ones(width),
        "pre_norm.beta": torch.zeros(width),
        "q_norm.scale": 1 + sample((dim,), 0.08),
        "k_norm.scale": 1 + sample((dim,), 0.08),
        "attn_out.weight": sample((width, width), 0.2),
        "mlp_in.gate_weight": sample((21, width), 0.2),
        "mlp_in.up_weight": sample((21, width), 0.2),
        "mlp_out.weight": sample((width, 21), 0.2),
        **{f"{role}_proj.weight": sample((width, width), 0.12) for role in ("q", "k", "v")},
    }
    return lengths, heads, weights, x, shift, scale, gates, phases.cos(), phases.sin()


def test_generated_cross_stream_attention(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F

    lengths, heads, weights, x, shift, scale, gates, cosine, sine = make_case(torch)
    rows, width = x.shape
    dim = width // heads
    norm = F.layer_norm(x, (width,), eps=1e-6)
    modulated = torch.cat(tuple(
        (1 + s) * segment + b for segment, s, b in zip(norm.split(lengths), scale, shift, strict=True)
    ))

    def project(role):
        return F.linear(modulated, weights[f"{role}_proj.weight"]).reshape(rows, heads, dim)

    def rotate(role):
        value = project(role).float()
        value = (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
        pairs = (value * weights[f"{role}_norm.scale"]).float().reshape(rows, heads, -1, 2)
        a, b = pairs.unbind(-1)
        c, s = cosine[:, None], sine[:, None]
        return torch.stack((a * c - b * s, b * c + a * s), dim=-1).reshape(rows, heads, dim).bfloat16()

    q, k, v = rotate("q"), rotate("k"), project("v")
    context = F.scaled_dot_product_attention(*(t.transpose(0, 1) for t in (q, k, v)))
    context = context.transpose(0, 1).reshape(rows, width)
    update = F.linear(context, weights["attn_out.weight"]) + F.linear(
        F.silu(F.linear(modulated, weights["mlp_in.gate_weight"])) * F.linear(modulated, weights["mlp_in.up_weight"]),
        weights["mlp_out.weight"],
    )
    gate_by_row = torch.repeat_interleave(gates, torch.tensor(lengths), dim=0)
    metrics = check_native(tmp_path, torch, lengths, weights, x, shift, scale, gates, cosine, sine, {
        "normalized": norm, "modulated": modulated, "q_ready": q.reshape(rows, -1),
        "k_ready": k.reshape(rows, -1), "context": context, "output": x + gate_by_row * update,
    })
    print(metrics, flush=True)


def test_public_flux_joint_block_attention(tmp_path):
    reference = os.environ.get("CK_FLUX_REFERENCE")
    if not reference:
        pytest.skip("pinned public FLUX source checkout is required")
    torch = pytest.importorskip("torch")
    source = Path(reference)
    assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == (
        "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
    )
    publisher = runpy.run_path(str(source / "src/flux_action/models/transformer_inf_bf16.py"))
    lengths, heads, weights, x, shift, scale, gates, cosine, sine = make_case(torch)
    rows, width = x.shape
    dims = publisher["Dims"](hidden_size=width, num_heads=heads, mlp_size=21, axes_dim=(2, 2, 2, 2))
    model = publisher["_JointBlock"](dims).bfloat16().eval()
    with torch.no_grad():
        for role in ("q", "k", "v"):
            getattr(model, f"{role}_proj").weight.copy_(weights[f"{role}_proj.weight"])
        model.norm.query_norm.scale.copy_(weights["q_norm.scale"])
        model.norm.key_norm.scale.copy_(weights["k_norm.scale"])
        model.attn_out.weight.copy_(weights["attn_out.weight"])
        model.mlp_out.weight.copy_(weights["mlp_out.weight"])
        model.mlp_in.weight.copy_(torch.cat((weights["mlp_in.gate_weight"], weights["mlp_in.up_weight"])))
    model.pack_input_projection()
    captured = {}

    def capture(_, args, result):
        q, k, _ = args
        captured["q_ready"] = q[0].transpose(0, 1).reshape(rows, width)
        captured["k_ready"] = k[0].transpose(0, 1).reshape(rows, width)
        captured["context"] = result[0]

    model.attention.register_forward_hook(capture)
    rope = torch.stack((cosine, -sine, sine, cosine), dim=-1).reshape(1, 1, rows, -1, 2, 2)
    modulations = tuple((b[None, None], s[None, None], g[None, None])
                        for b, s, g in zip(shift, scale, gates, strict=True))
    with torch.inference_mode():
        captured["output"] = model(x[None], rope, lengths, modulations)[0]
        metrics = check_native(tmp_path, torch, lengths, weights, x, shift, scale, gates, cosine, sine, captured)
    print(metrics, flush=True)
