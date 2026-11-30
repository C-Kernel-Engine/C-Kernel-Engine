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
from version.v8.decision.inkling_decision_checkpoint import prepare_tensor, source_binding
from version.v8.decision.build_inkling_decision_bf16_sliding_prefix import PrefillBackbone, build_circuit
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


def pytorch_layer(torch, source, bank, weights, heads, kv_heads, dim, window, caps, top_k, *, first, full=False, boundary=False, log_floor=8192, log_alpha=0.1, messages=None):
    import torch.nn.functional as F

    rows = source.shape[0]

    def norm(x, gamma=1):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * gamma

    def mix(x, query):
        states = norm(torch.cat((bank.float(), x.float().unsqueeze(1)), dim=1))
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

    branches = ("q", "k", "v") if full or messages else ("q",)
    attention_mixes, normed = {}, {}
    for branch in branches:
        suffix = "_" + branch if full else ""
        mixed = source if first else mix(source, weights["attn_res_query" + suffix + ".weight"])
        attention_mixes[branch] = mixed.float()
        if messages:
            mixed = messages(branch, mixed)
        normed[branch] = norm(mixed, weights["input_layernorm" + suffix + ".weight"].float()).bfloat16()

    def project(name, branch="q"):
        return F.linear(normed[branch], weights[name + "_proj.weight"])

    def prepare(branch):
        raw = project(branch, branch if branch in normed else "q")
        filters = weights[branch + "_conv.weight"]
        if not full:
            return convolution(raw, filters)
        defaults = filters.flip(-1)
        taps = filters.shape[-1]
        widths = raw.shape[-1] // kv_heads
        dynamic = F.linear(normed[branch], weights[branch + "_dynamic.weight"]).float()
        dynamic = dynamic.reshape(rows, kv_heads, 1, taps)
        filter_bank = defaults.reshape(1, kv_heads, widths, taps) + dynamic
        source = raw.float()
        padded = F.pad(source.T, (taps - 1, 0))
        lagged = padded.unfold(-1, taps, 1).flip(-1).transpose(0, 1)
        filtered = (lagged.reshape(rows, kv_heads, widths, taps) * filter_bank).sum(-1)
        return ((source + filtered.reshape_as(source)) / sqrt(2 * taps + 1)).bfloat16()

    q = clip(project("q").reshape(rows, heads, dim), weights["q_clip.weight"], caps[0])
    relative = clip(project("relative").reshape(rows, heads, -1), weights["relative_clip.weight"], caps[1])
    if full:
        scale = 1 + log_alpha * ((torch.arange(rows, dtype=torch.float32) + 1) / log_floor).clamp_min(1).log()
        q = (q.float() * scale[:, None, None]).bfloat16()
        relative = (relative.float() * scale[:, None, None]).bfloat16()
    q = q.transpose(0, 1)
    relative = F.linear(relative, weights["relative_bank.weight"]).transpose(0, 1)
    key = clip(prepare("k").reshape(rows, kv_heads, dim), 1, caps[2]).transpose(0, 1)
    value = prepare("v").reshape(rows, kv_heads, dim)
    value = norm(value).bfloat16().transpose(0, 1)
    key = key.repeat_interleave(heads // kv_heads, dim=0)
    value = value.repeat_interleave(heads // kv_heads, dim=0)

    sink = project("sink")
    context = causal_attention(torch, q, key, value, relative, sink, window).reshape(rows, -1)
    gated = (context.float() * project("gate").float().sigmoid()).bfloat16()
    result = F.linear(gated, weights["out_proj.weight"])
    contribution = convolution(result, weights["attn_sconv.weight"]).float()

    if boundary:
        bank = torch.cat((bank, source.unsqueeze(1)), dim=1)
    residual = contribution if first or boundary else source.float() + contribution
    mlp_mix = mix(residual, weights["ffn_res_query.weight"])
    if messages:
        mlp_mix = messages("ffn", mlp_mix)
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
    return attention_mixes["q"], residual, ids.sort(dim=-1).values, (residual + mlp.float()).bfloat16()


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
    bank = bank.unsqueeze(1)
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
            changed_routes = (expert_ids != ids).count_nonzero().item()
            if changed_routes:
                numerical_failures.append(f"layer {layer} connected routes: {changed_routes}/{ids.numel()} differ")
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
    graph, config, schema = build_circuit(len(token_ids), layers=2)
    weights = {}
    with ExitStack() as stack:
        stores = {}
        for name, digest in shards.items():
            with (root / name).open("rb") as asset:
                assert hashlib.file_digest(asset, "sha256").hexdigest() == digest
            stores[name] = stack.enter_context(safe_open(root / name, framework="pt", device="cpu"))
        for name, (_, kind) in schema.items():
            source, row, transform = source_binding(name, full_layers=())
            value = prepare_tensor(stores[index[source]].get_tensor(source), row=row, transform=transform)
            weights[name] = value.float() if kind == "F32" else value
    check_prefix(tmp_path, graph, config, schema, weights, token_ids.tolist(), 2, heads=24, kv_heads=8,
                 dim=128, window=1024, caps=(22.627416997969522, 8.0, 22.627416997969522),
                 top_k=8, released=True)


def test_generated_mixed_attention_and_depth_boundary(tmp_path):
    torch = pytest.importorskip("torch")
    caps = (2.0, 1.2, 2.0)
    engine = PrefillBackbone(
        4, vocabulary=17, width=12, heads=4, kv_heads=2, head_dim=6,
        relative_dim=3, band=5, window=2, experts=9, top_k=3, inner=7,
        query_clip=caps[0], relative_clip=caps[1], key_clip=caps[2],
    )
    engine.append(1, full=True, log_floor=2, log_alpha=0.35)
    engine.append(2, boundary=True)
    graph, config, schema = engine.finish("mixed_attention")
    generator = torch.Generator().manual_seed(1973)
    types = {"BF16": torch.bfloat16, "F32": torch.float32}
    weights = {name: (0.3 * torch.randn(shape, generator=generator)).to(types[dtype])
               for name, (shape, dtype) in schema.items()}
    raw = {name: value.view(torch.uint16).numpy() if value.dtype == torch.bfloat16 else value.numpy()
           for name, value in weights.items()}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)
    ids = [2, 16, 0, 2]
    view("ids", np.int32)[:] = ids
    assert run(arena, len(arena)) == 0
    source = weights["embed.weight"][ids].float()
    source = (source * torch.rsqrt(source.square().mean(-1, keepdim=True) + 1e-6)
              * weights["embed_norm.weight"].float()).bfloat16()
    bank = source.unsqueeze(1)
    for index, (full, boundary) in enumerate(((False, False), (True, False), (False, True))):
        prefix = f"layer{index}." if index else ""
        parameters = {name.removeprefix(prefix): value for name, value in weights.items() if name.startswith(prefix)}
        _, residual, expected_ids, result = pytorch_layer(
            torch, source, bank, parameters, 4, 2, 6, 0 if full else 2, caps, 3,
            first=index == 0, full=full, boundary=boundary, log_floor=2, log_alpha=0.35,
        )
        if boundary:
            bank = torch.cat((bank, source.unsqueeze(1)), dim=1)
            torch.testing.assert_close(torch.from_numpy(view(prefix + "depth_bank")), bank.float(),
                                       atol=0.003, rtol=0.016)
        actual_ids = torch.from_numpy(view(prefix + "expert_ids", np.int32)).long().sort(dim=-1).values
        torch.testing.assert_close(actual_ids, expected_ids)
        torch.testing.assert_close(torch.from_numpy(view(prefix + "attention_residual")), residual,
                                   atol=0.003, rtol=0.016)
        actual = torch.from_numpy(view(prefix + "first_layer_output", np.uint16)).view(torch.bfloat16)
        print(f"mixed layer {index} max_abs={(actual.float() - result.float()).abs().max().item()}")
        torch.testing.assert_close(actual.float(), result.float(), atol=0.003, rtol=0.016)
        source = result


@pytest.mark.parametrize(("passes", "scratchpad", "decision"), [
    (1, False, False), (2, False, False), (3, False, False), (2, True, False), (2, True, True),
])
def test_generated_fixed_depth_backbone(tmp_path, passes, scratchpad, decision):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from version.v8.decision.build_inkling_decision_bf16_backbone import build_circuit as backbone

    dim, heads, kv_heads, width, window = 6, 4, 2, 12, 3
    cfg = {
        "hidden_size": width, "head_dim": dim, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
        "swa_head_dim": dim, "swa_num_attention_heads": heads, "swa_num_key_value_heads": kv_heads,
        "num_hidden_layers": 4, "n_layers_per_attn_res_block": 1, "local_layer_ids": [0, 2],
        "loop_config": {"core_start": 1, "core_end": 3, "gate_rank": 3, "num_passes": 3, "is_varloop": False},
        "rel_extent": window, "sliding_window_size": window, "d_rel": 3, "vocab_size": 17,
        "n_routed_experts": 9, "num_experts_per_tok": 3, "moe_intermediate_size": 7, "conv_kernel_size": 4,
        "qk_l2_clip_threshold": 2.0, "rel_l2_clip_threshold": 1.2, "rms_norm_eps": 1e-6,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "log_scaling_n_floor": 2, "log_scaling_alpha": 0.35,
    }
    ids = [2, 16, 0, 2]
    if decision:
        from version.v8.decision.build_inkling_decision_bf16_request import build_circuit as request
        from version.v8.decision.run_inkling_decision_bf16_request import bind_request

        graph, config, schema = request(
            len(ids), 2, 3, cfg, passes=passes, scratchpad_inner=7, head_width=12, head_heads=3, evidence_width=6,
        )
    else:
        graph, config, schema = backbone(len(ids), cfg, passes=passes, scratchpad_inner=7 if scratchpad else None)
    generator = torch.Generator().manual_seed(117)
    weights = {name: (0.25 * torch.randn(shape, generator=generator)).to(
        torch.bfloat16 if dtype == "BF16" else torch.float32) for name, (shape, dtype) in schema.items()}
    raw = {name: t.view(torch.uint16).numpy() if t.dtype == torch.bfloat16 else t.numpy()
           for name, t in weights.items()}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)
    if decision:
        bind_request(view, ids, [3, 2, 1], [(0, 1), (1, 2), (2, 3)])
    else:
        view("ids", np.int32)[:] = ids
    assert run(arena, len(arena)) == 0

    def norm(x):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

    def read(bank, state, query):
        states = norm(torch.cat((bank, state.unsqueeze(1)), dim=1))
        attn = (states @ query / sqrt(width)).softmax(dim=1)
        return (states * attn[..., None]).sum(1)

    bank = (norm(weights["embed.weight"][ids]) * weights["embed_norm.weight"]).bfloat16().unsqueeze(1)
    state = bank[:, 0]
    loop_start = None
    messages = None
    for iteration, layer in ((0, 0), *((cycle, layer) for cycle in range(passes)
                                      for layer in (1, 2)), (0, 3)):
        if layer == 1:
            if iteration == 0:
                loop_start = (state, bank)
            else:
                prev_bank, prev_state = bank[:, 2:3], state
                state, bank = loop_start

                def messages(branch, current):
                    prefix = f"blk.{layer}."
                    message = read(prev_bank, prev_state, weights[prefix + f"loop_msg_query.{branch}"])
                    cat = torch.cat((norm(current), norm(message)), dim=-1).bfloat16()
                    ctrl = prefix + f"loop_{branch}_ctrl_"
                    low = F.linear(cat, weights[ctrl + "down.weight"]).float()
                    forget = F.linear(low, weights[ctrl + "forget.weight"]).tanh()
                    gain = F.linear(low, weights[ctrl + "gain.weight"]).tanh()
                    return (1 - forget) * current + gain * message
        prefix = f"layer{layer}." if layer else ""
        parameters = {name.removeprefix(prefix): t for name, t in weights.items() if name.startswith(prefix)}
        full = layer not in cfg["local_layer_ids"]
        _, _, _, new_state = pytorch_layer(
            torch, state, bank, parameters, heads, kv_heads, dim, 0 if full else window, (2.0, 1.2, 2.0), 3,
            first=layer == 0, full=full, boundary=layer != 0, log_floor=2, log_alpha=0.35,
            messages=messages if iteration else None,
        )
        if layer:
            bank = torch.cat((bank, state.unsqueeze(1)), dim=1)
        if scratchpad and layer in (1, 2):
            name = f"scratchpad.{layer - 1}."
            pass_name = name + f"pass{iteration}."
            normed = F.rms_norm(new_state, (width,), weights[name + "norm.weight"])
            adapted = normed * weights[pass_name + "scale"] + weights[pass_name + "shift"]
            gate = F.linear(adapted, weights[name + "gate_proj.weight"])
            up = F.linear(adapted, weights[name + "up_proj.weight"])
            down = F.linear(F.silu(gate) * up, weights[name + "down_proj.weight"])
            new_state = new_state + down * weights[pass_name + "gain"]
        state = new_state

    output = norm(read(bank, state, weights["final.query"])) * weights["final.norm"]
    if not scratchpad:
        output = output.bfloat16().float()
    result = graph["contract"]["runtime_invariants"]["hidden_output"]
    torch.testing.assert_close(torch.from_numpy(view(result)), output, atol=0.004, rtol=0.016)
    if decision:
        check_option_scores(torch, view, weights, output, result)
        expected_scores = view("joint.scores").copy()
        view("ids", np.int32)[-1] = cfg["vocab_size"]
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("joint.scores"), expected_scores)
        for name in graph["activation_buffers"]:
            if name.endswith("_history"):
                view(name).fill(0)
        bind_request(view, ids, [3, 1, 2], [(0, 1), (1, 2), (2, 3)])
        assert run(arena, len(arena)) == 0
        np.testing.assert_allclose(view("joint.scores"), expected_scores[::-1], atol=5e-6, rtol=0)
    if passes > 1:
        assert "slot4.k_history" in graph["activation_buffers"]
        assert "slot4.experts.gate_up" not in schema


def test_checkpoint_uses_shifted_attention_queries_and_deinterleaving():
    torch = pytest.importorskip("torch")
    assert source_binding("layer1.attn_res_query.weight", full_layers={5}) == ("attn_res.attn_queries.0", None, None)
    assert source_binding("layer5.attn_res_query_v.weight", full_layers={5}) == ("attn_res.attn_queries.4", 2, None)
    assert source_binding("blk.6.loop_msg_query.ffn", full_layers={5}) == ("middle_cycle_cross_pass_queries", 1, None)
    assert source_binding("blk.7.loop_msg_query.v", full_layers={5}) == ("middle_cycle_cross_pass_kv_queries", 3, None)
    packed = torch.tensor([[[1], [10], [2], [20], [3], [30]]])
    assert prepare_tensor(packed, transform="deinterleave").flatten().tolist() == [1, 2, 3, 10, 20, 30]


def check_option_scores(torch, view, weights, output, hidden_port):
    import torch.nn.functional as F

    def expected(hidden):
        def linear(name, x):
            return F.linear(x, weights[name + ".weight"], weights.get(name + ".bias"))

        def layer_norm(name, x):
            return F.rms_norm(x, (x.shape[-1],), weights[name + ".weight"])

        def attention(name, x, memory):
            heads = 3
            q = linear(name + ".q_proj", x).reshape(len(x), heads, 4).transpose(0, 1)
            k = linear(name + ".k_proj", memory).reshape(len(memory), heads, 4).transpose(0, 1)
            v = linear(name + ".v_proj", memory).reshape(len(memory), heads, 4).transpose(0, 1)
            return linear(name + ".out_proj", ((q @ k.transpose(-1, -2) / 2).softmax(-1) @ v)
                          .transpose(0, 1).reshape(len(x), 12))

        source = hidden[:3]
        pooled = source + linear("evidence.linear_down", F.silu(
            linear("evidence.linear_up", layer_norm("evidence.norm", source))))
        x = linear("joint.proj_q", hidden[[3, 2, 1]]) + weights["joint.type_emb.weight"][[0, 1, 1]]
        kv = layer_norm("joint.norm1_kv", linear("joint.proj_ctx", pooled))
        x = x + attention("joint.cross_attn", layer_norm("joint.norm1_q", x), kv)
        y = layer_norm("joint.norm2", x)
        x = x + attention("joint.self_attn", y, y)
        x = layer_norm("joint.norm_out", x + linear(
            "joint.ffn_down", F.silu(linear("joint.ffn_up", layer_norm("joint.norm3", x)))))
        return (linear("joint.ptr_k", x[1:]) @ linear("joint.ptr_q", x[0]) / sqrt(12)
                + linear("joint.opt_bias", x[1:]).ravel())

    scores = torch.from_numpy(view("joint.scores").ravel())
    torch.testing.assert_close(scores, expected(torch.from_numpy(view(hidden_port))), atol=5e-6, rtol=0)
    torch.testing.assert_close(scores, expected(output), atol=0.004, rtol=0.016)


def test_request_encoding_preserves_choice_order_and_rejects_overflow():
    from types import SimpleNamespace

    from version.v8.decision.run_inkling_decision_bf16_request import _MARKERS, encode

    class Tokenizer:
        def token_to_id(self, marker):
            return _MARKERS.index(marker)

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return SimpleNamespace(ids=[ord(char) + 5 for char in text])

    tokenizer = Tokenizer()
    question = {"type": "choice", "instructions": "Go?", "criteria": {"z": None, "a": "B"}}
    tokens, selected, spans, keys = encode(tokenizer, "C", question)
    assert keys == ["z", "a"]
    assert tokens[selected[0]] == 4 and tokens[selected[1]] == 3 and tokens[selected[2]] == 3
    assert tokens[selected[1] - 1] == ord("z") + 5
    assert tokens[selected[2] - 1] == ord("B") + 5
    assert spans[0][0] == 0 and spans[-1][1] == selected[1]
    assert all(lo < hi and (index == 0 or lo == spans[index - 1][1])
               for index, (lo, hi) in enumerate(spans))
    with pytest.raises(ValueError, match="128-token"):
        encode(tokenizer, "C" * 128, question)
