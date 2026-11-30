"""Exercise generated BF16 token lookup and layer-zero projection parity."""

import ctypes as C
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.decision.build_inkling_decision_bf16_ingress import WEIGHT_NAMES, build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags


def reference_norm(torch, value, gamma):
    wide = value.float()
    return (wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + 1e-6) * gamma.float()).bfloat16()


def check_ingress(tmp_path, graph, config, schema, weights, token_ids, *, target_isa="portable", exact_norm=False):
    torch = pytest.importorskip("torch")

    def bits(value):
        return value.contiguous().view(torch.uint16).numpy()

    def unpack(value):
        return (value.astype(np.uint32) << 16).view(np.float32)

    expected = {}
    expected["input"] = weights["embed.weight"][token_ids.tolist()]
    expected["embedded"] = reference_norm(torch, expected["input"], weights["embed_norm.weight"])
    expected["normalized"] = reference_norm(torch, expected["embedded"], weights["input_layernorm.weight"])
    for port in ("q", "k", "v", "relative", "sink"):
        expected[port] = torch.nn.functional.linear(expected["normalized"], weights[f"{port}_proj.weight"])

    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {name: bits(value) for name, value in weights.items()}, schema, source_config=config, target_isa=target_isa,
    )
    ids = view("ids", np.int32)
    ids[:] = token_ids
    assert run(arena, len(arena)) == 0
    results = {}
    projection_ports = ("q", "k", "v", "relative", "sink")
    native_normalized = torch.from_numpy(view("normalized", np.uint16).copy()).view(torch.bfloat16)
    close_failures = {}

    def agrees(actual, reference):
        return np.isclose(actual, reference, rtol=8e-3, atol=2e-4)

    for port, tensor in expected.items():
        actual = view(port, np.uint16)
        reference = bits(tensor)
        actual_fp32, reference_fp32 = unpack(actual), unpack(reference)
        delta = np.abs(actual_fp32 - reference_fp32)
        violations = int(np.count_nonzero(~agrees(actual_fp32, reference_fp32)))
        print(f"{target_isa} {port} exact={int((actual == reference).sum())}/{actual.size} "
              f"max_abs={delta.max():.8g} connected_violations={violations}")
        if port == "input":
            np.testing.assert_array_equal(actual, reference)
        elif port in projection_ports:
            same_input = torch.nn.functional.linear(native_normalized, weights[f"{port}_proj.weight"])
            np.testing.assert_allclose(actual_fp32, same_input.float().numpy(), atol=2e-4, rtol=8e-3)
        elif exact_norm:
            np.testing.assert_array_equal(actual, reference)
        else:
            np.testing.assert_allclose(actual_fp32, reference_fp32, atol=2e-4, rtol=8e-3)
        if violations:
            close_failures[port] = violations
        results[port] = actual.copy()
    ids[-1] = config["vocab_size"]
    assert run(arena, len(arena)) != 0
    for port, prior in results.items():
        np.testing.assert_array_equal(view(port, np.uint16), prior)
    ids[:] = token_ids[::-1]
    assert run(arena, len(arena)) == 0
    for port, prior in results.items():
        np.testing.assert_array_equal(view(port, np.uint16), prior[::-1])
    return close_failures


def test_synthetic_bf16_tokens_and_projection(tmp_path):
    torch = pytest.importorskip("torch")
    graph, config, schema = build_circuit(
        4, vocabulary=17, width=11, q_width=13, kv_width=5, relative_width=3, heads=2,
    )
    rng = torch.Generator().manual_seed(292)
    weights = {name: torch.randn(shape, generator=rng).bfloat16() for name, (shape, _) in schema.items()}
    assert not check_ingress(tmp_path, graph, config, schema, weights, np.array([2, 16, 0, 2], np.int32))


@pytest.fixture(scope="module")
def released_request():
    location = os.environ.get("CK_INKLING_DECISION_CHECKPOINT")
    if not location:
        pytest.skip("set CK_INKLING_DECISION_CHECKPOINT to the pinned BF16 release")
    torch = pytest.importorskip("torch")
    if torch.backends.cpu.get_cpu_capability() != "AVX2":
        pytest.skip("the pinned oracle uses ATEN_CPU_CAPABILITY=avx2")
    from safetensors import safe_open
    from tokenizers import Tokenizer

    root = Path(location)
    expected = {
        "model.safetensors.index.json": "7966187b543fb1dfa25652be7388b21b5dcaf2474305dd633b94acc814210ac7",
        "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    }
    for filename, digest in expected.items():
        with (root / filename).open("rb") as asset:
            assert hashlib.file_digest(asset, "sha256").hexdigest() == digest
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    marker = tokenizer.token_to_id("<|content_xml|>")
    assert marker is not None
    text = "Store policy allows returns within 30 days. This item was purchased 45 days ago."
    token_ids = np.array([marker, *tokenizer.encode(text, add_special_tokens=False).ids], dtype=np.int32)
    shards = {index[key] for key in WEIGHT_NAMES.values()}
    assert shards == {"model-00001-of-00013.safetensors"}
    digests = {
        "embed.weight": "86afe04b91893883cf823392f1c954bbf0881988e0b6c5f34ed7b2f938fe0a30",
        "embed_norm.weight": "cbac7d9feac7babe1119547afef2037193793d36fa7ac06cffd6f0a50741e4a9",
        "input_layernorm.weight": "2890b856c793e662770c73e99efc2334a0fb704c1d9549a014c4b154619d98d4",
        "q_proj.weight": "42f12efc32643daf2811aec627b9dfc796d498eafe3946d2c31e47cc41ddd144",
        "k_proj.weight": "89736018fe5f85b29cfa4c87fec74d8aafb597e1979da6869dc467d54ba6758d",
        "v_proj.weight": "d2580bfb4c1a83d0a472821c55860826ea2f5c35060419c3875b5f9e02e12fde",
        "relative_proj.weight": "045ca8a488127a282aaec4b1d92213a8d3e2b2f9a9699896c39dfb453fc4622e",
        "sink_proj.weight": "57f796b1a9158a18e7f791993e15da0cf84dc5497c82cfdd357715b8e8e6170b",
    }
    with safe_open(root / "model-00001-of-00013.safetensors", framework="pt", device="cpu") as store:
        weights = {name: store.get_tensor(key) for name, key in WEIGHT_NAMES.items()}
        for name, tensor in weights.items():
            assert tensor.dtype == torch.bfloat16
            payload = tensor.view(torch.uint16).numpy()
            assert hashlib.sha256(memoryview(payload).cast("B")).hexdigest() == digests[name], name
        yield token_ids, weights


@pytest.mark.parametrize("target_isa", ["portable", "avx2"])
def test_released_bf16_tokens_and_projection(tmp_path, released_request, target_isa):
    try:
        checked_target_flags(target_isa)
    except ValueError as error:
        pytest.skip(str(error))
    token_ids, weights = released_request
    graph, config, schema = build_circuit(len(token_ids))
    assert not check_ingress(
        tmp_path, graph, config, schema, weights, token_ids, target_isa=target_isa, exact_norm=True,
    )


def test_portable_and_avx2_keep_the_same_reduction_order(tmp_path):
    torch = pytest.importorskip("torch")
    try:
        checked_target_flags("avx2")
    except ValueError as error:
        pytest.skip(str(error))
    graph, config, schema = build_circuit(
        3, vocabulary=7, width=517, q_width=9, kv_width=5, relative_width=3, heads=2,
    )
    rng = torch.Generator().manual_seed(463)
    weights = {name: torch.randn(shape, generator=rng).bfloat16().view(torch.uint16).numpy()
               for name, (shape, _) in schema.items()}
    outputs = {}
    for isa in ("portable", "avx2"):
        directory = tmp_path / isa
        directory.mkdir()
        run, arena, view, _ = compile_checked_weight_graph(
            directory, graph, weights, schema, source_config=config, target_isa=isa,
        )
        view("ids", np.int32)[:] = [1, 4, 6]
        assert run(arena, len(arena)) == 0
        outputs[isa] = {name: view(name, np.uint16).copy() for name in ("embedded", "normalized", "q")}
    for name, expected in outputs["avx2"].items():
        np.testing.assert_array_equal(outputs["portable"][name], expected)


def check_relative(tmp_path, graph, config, schema, weights, token_ids, *, query_clip, relative_clip):
    torch = pytest.importorskip("torch")
    dtype = {"BF16": torch.uint16, "F32": torch.float32}
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {name: value.contiguous().view(dtype[schema[name][1]]).numpy()
                          for name, value in weights.items()}, schema, source_config=config,
    )
    ids = view("ids", np.int32)
    ids[:] = token_ids
    assert run(arena, len(arena)) == 0

    def clip(raw, scale, limit):
        wide = raw.float().reshape(len(ids), *scale.shape) * scale
        factor = (limit / (torch.linalg.vector_norm(wide, dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
        return (wide * factor).bfloat16()

    def values(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    def compare(name, oracle, case):
        observed = values(name).float().numpy().ravel()
        expected = oracle.float().numpy().ravel()
        print(f"{name} {case} max_abs={np.abs(observed - expected).max():.8g}")
        np.testing.assert_allclose(observed, expected, atol=2e-4, rtol=8e-3)

    first = weights["embed.weight"][ids.tolist()]
    embedded = reference_norm(torch, first, weights["embed_norm.weight"])
    normalized = reference_norm(torch, embedded, weights["input_layernorm.weight"])
    for port, limit in (("q", query_clip), ("relative", relative_clip)):
        scale = weights[f"{port}_clip.weight"]
        name = f"{port}_clip"
        expected = clip(torch.nn.functional.linear(normalized, weights[f"{port}_proj.weight"]), scale, limit)
        compare(name, clip(values(port), scale, limit), "same input")
        compare(name, expected, "connected")
        if port == "relative":
            compare("relative_logits", torch.nn.functional.linear(values(name), weights["relative_bank.weight"]),
                    "same input")
            compare("relative_logits", torch.nn.functional.linear(expected, weights["relative_bank.weight"]),
                    "connected")
    saved = view("relative_logits", np.uint16).copy()
    ids[-1] = config["vocab_size"]
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("relative_logits", np.uint16), saved)
    ids[:] = token_ids
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("relative_logits", np.uint16), saved)


def test_generated_query_clip_and_relative_bank(tmp_path):
    torch = pytest.importorskip("torch")
    from version.v8.decision.build_inkling_decision_bf16_relative import build_circuit

    graph, config, schema = build_circuit(
        4, vocabulary=17, width=12, heads=4, kv_heads=2, head_dim=6, relative_dim=3,
        band=7, query_clip=2.0, relative_clip=1.2,
    )
    rng = torch.Generator().manual_seed(1655)
    weights = {name: torch.randn(shape, generator=rng).to(torch.bfloat16 if kind == "BF16" else torch.float32)
               for name, (shape, kind) in schema.items()}
    check_relative(tmp_path, graph, config, schema, weights, np.array([2, 16, 0, 2], np.int32),
                   query_clip=2.0, relative_clip=1.2)


@pytest.fixture(scope="module")
def released_attention(released_request):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open
    token_ids, ingress_weights = released_request
    weights = dict(ingress_weights)
    fields = {
        "q_clip.weight": ("q_l2_clip.scale", "dd123357018376428e40a7c2c2732db55db99daf468862e2629ac7cd1f819612"),
        "relative_clip.weight": ("rel_l2_clip.scale", "d47af9d07422077c5e104ff6681f69fcf3175b661c487ca1b956f59024f84cb9"),
        "relative_bank.weight": ("rel_logits_proj.proj", "297369582519f73a7afb6e405b43f73b49345ccf8534464f76076b625ee0191b"),
    }
    root = Path(os.environ["CK_INKLING_DECISION_CHECKPOINT"])
    with safe_open(root / "model-00001-of-00013.safetensors", framework="pt", device="cpu") as store:
        for name, (field, digest) in fields.items():
            value = store.get_tensor("layers.0.attn." + field)
            assert value.dtype == torch.bfloat16
            assert hashlib.sha256(value.view(torch.uint16).numpy().tobytes()).hexdigest() == digest
            weights[name] = value.T.contiguous() if name == "relative_bank.weight" else value.float()
    return token_ids, weights


def test_released_query_clip_and_relative_bank(tmp_path, released_attention):
    from version.v8.decision.build_inkling_decision_bf16_relative import build_circuit

    token_ids, weights = released_attention
    graph, config, schema = build_circuit(len(token_ids))
    check_relative(tmp_path, graph, config, schema, weights, token_ids,
                   query_clip=22.627416997969522, relative_clip=8.0)


def check_kv(tmp_path, graph, config, schema, weights, token_ids, *, key_clip):
    from math import sqrt
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    dtype = {"BF16": torch.uint16, "F32": torch.float32}
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {name: value.contiguous().view(dtype[schema[name][1]]).numpy()
                          for name, value in weights.items()}, schema, source_config=config,
    )
    ids = view("ids", np.int32)
    rows = len(token_ids)
    heads, _, dim = view("k_ready", np.uint16).shape
    channels, taps = weights["k_conv.weight"].shape
    observed_history = {port: np.zeros((taps - 1, channels), np.float32) for port in ("k", "v")}
    for port in observed_history:
        view(port + "_history").fill(0)

    def convolution(port, history, raw):
        weight = weights[port + "_conv.weight"][:, None, :]
        packed = torch.cat((history, raw.float())).T[None].contiguous()
        return ((F.conv1d(packed, weight, groups=channels)[0].T + raw.float()) / sqrt(taps + 1)).bfloat16()

    def normalize(port, convolved):
        head_rows = convolved.float().reshape(rows, heads, dim)
        if port == "k":
            bound = key_clip / (torch.linalg.vector_norm(head_rows, dim=-1, keepdim=True) + 1e-6)
            normalized = head_rows * bound.clamp(max=1)
        else:
            normalized = head_rows * torch.rsqrt(head_rows.square().mean(-1, keepdim=True) + 1e-6)
        return normalized.bfloat16().transpose(0, 1).contiguous()

    def bf16(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    def compare(actual, expected, label):
        delta = (actual.float() - expected.float()).abs().max().item()
        print(f"{label} max_abs={delta:.8g}")
        torch.testing.assert_close(actual.float(), expected.float(), atol=2e-4, rtol=8e-3)

    reference_history = {port: torch.zeros(taps - 1, channels) for port in observed_history}
    for index, chunk in enumerate((token_ids, token_ids[::-1].copy())):
        ids[:] = chunk
        assert run(arena, len(arena)) == 0
        normalized = reference_norm(torch, weights["embed.weight"][chunk.tolist()], weights["embed_norm.weight"])
        normalized = reference_norm(torch, normalized, weights["input_layernorm.weight"])
        for port in observed_history:
            native_raw = bf16(port)
            reference_raw = F.linear(normalized, weights[f"{port}_proj.weight"])
            native_history = torch.from_numpy(observed_history[port])
            expected_conv = convolution(port, reference_history[port], reference_raw)
            compare(bf16(port + "_conv"), convolution(port, native_history, native_raw),
                    f"chunk {index} {port} same-input convolution")
            compare(bf16(port + "_ready"), normalize(port, bf16(port + "_conv")),
                    f"chunk {index} {port} same-input normalization")
            compare(bf16(port + "_ready"), normalize(port, expected_conv), f"chunk {index} {port} connected")
            observed_history[port] = torch.cat((native_history, native_raw.float()))[-(taps - 1):].numpy()
            reference_history[port] = torch.cat((reference_history[port], reference_raw.float()))[-(taps - 1):]
            np.testing.assert_array_equal(view(port + "_history"), observed_history[port])
        saved = {port: view(port + "_ready", np.uint16).copy() for port in observed_history}
        ids[-1] = config["vocab_size"]
        assert run(arena, len(arena)) != 0
        for port in observed_history:
            np.testing.assert_array_equal(view(port + "_history"), observed_history[port])
            np.testing.assert_array_equal(view(port + "_ready", np.uint16), saved[port])


def test_generated_bf16_kv_two_chunks(tmp_path):
    torch = pytest.importorskip("torch")
    from version.v8.decision.build_inkling_decision_bf16_kv import build_circuit

    graph, config, schema = build_circuit(
        2, vocabulary=17, width=12, heads=4, kv_heads=2, head_dim=6, relative_dim=3,
        band=7, taps=4, key_clip=2.0,
    )
    rng = torch.Generator().manual_seed(1683)
    weights = {name: torch.randn(shape, generator=rng).to(torch.bfloat16 if kind == "BF16" else torch.float32)
               for name, (shape, kind) in schema.items()}
    check_kv(tmp_path, graph, config, schema, weights, np.array([2, 16], np.int32), key_clip=2.0)


@pytest.fixture(scope="module")
def released_kv(released_attention):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    token_ids, attention_weights = released_attention
    weights = dict(attention_weights)
    fields = {
        "k": "ac8c00652efb2e9b241ff66a7ca93b9e01c1ef1cff896f10b4a15e23629a3093",
        "v": "0452354aa4d094f37a2a43a5d27cb40ee94371d5123fcd209b7ffd6f6f3987f0",
    }
    root = Path(os.environ["CK_INKLING_DECISION_CHECKPOINT"])
    with safe_open(root / "model-00001-of-00013.safetensors", framework="pt", device="cpu") as store:
        for port, digest in fields.items():
            value = store.get_tensor(f"layers.0.attn.{port}_sconv.weight")
            assert value.dtype == torch.float32
            assert hashlib.sha256(value.numpy().tobytes()).hexdigest() == digest
            weights[f"{port}_conv.weight"] = value.squeeze(1)
    return token_ids, weights

def test_released_bf16_kv_two_chunks(tmp_path, released_kv):
    from version.v8.decision.build_inkling_decision_bf16_kv import build_circuit

    token_ids, weights = released_kv
    graph, config, schema = build_circuit(len(token_ids))
    check_kv(tmp_path, graph, config, schema, weights, token_ids, key_clip=22.627416997969522)



def check_attention(tmp_path, graph, config, schema, weights, token_ids, *, window, caps, check_provider=False):
    from math import sqrt
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    dtype = {"BF16": torch.uint16, "F32": torch.float32}
    layer = "first_layer_output" in graph["activation_buffers"]
    exports = ("ck_gqa_relative_sink_checked_bf16",) if check_provider else ()
    if check_provider and layer:
        exports += ("ck_routed_softcapped_experts_checked_bf16",)
    run, arena, view, library = compile_checked_weight_graph(
        tmp_path, graph, {name: value.contiguous().view(dtype[schema[name][1]]).numpy()
                          for name, value in weights.items()}, schema, source_config=config,
        extra_exports=exports,
    )
    view("ids", np.int32)[:] = token_ids
    for port in ("k", "v"):
        view(port + "_history").fill(0)
    expert_ingress = "expert_input" in graph["activation_buffers"]
    if expert_ingress:
        view("attention_history").fill(0)
    if layer:
        view("mlp_history").fill(0)
    assert run(arena, len(arena)) == 0

    def bf16(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    def clipped(value, cap):
        factor = (cap / (torch.linalg.vector_norm(value, dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
        return (value * factor).bfloat16()

    rows, heads, dim = bf16("q_clip").shape
    kv_heads = bf16("k_ready").shape[0]
    distances = torch.arange(rows)[:, None] - torch.arange(rows)[None, :]

    def reference_attention(query, keys, values, bank, sink):
        bank = bank.transpose(0, 1)
        qk = query.transpose(0, 1) @ keys.repeat_interleave(heads // kv_heads, dim=0).transpose(-1, -2)
        scale = dim ** -0.5
        relative = bank.gather(-1, distances.clamp(0, bank.shape[-1] - 1).expand(heads, -1, -1))
        relative = relative.masked_fill((distances < 0) | (distances >= bank.shape[-1]), 0)
        scores = qk * scale + relative
        mask = distances >= 0
        if window:
            mask &= distances < window
        scores = scores.masked_fill(~mask, -torch.inf)
        probs = torch.softmax(torch.cat((scores, sink.T.unsqueeze(-1)), dim=-1).float(), dim=-1)
        return (probs[..., :-1].bfloat16() @ values.repeat_interleave(heads // kv_heads, dim=0)).transpose(0, 1)

    def compare(name, reference, label):
        actual = bf16(name).float()
        print(f"{name} {label} max_abs={(actual - reference.float()).abs().max().item():.8g}")
        torch.testing.assert_close(actual, reference.float(), atol=2e-3, rtol=1.6e-2)

    def gated(context, gate):
        return (context.reshape(rows, heads * dim).float() * torch.sigmoid(gate.float())).bfloat16()

    compare("attention_context", reference_attention(*(bf16(name) for name in
            ("q_clip", "k_ready", "v_ready", "relative_logits", "sink"))), "same input")
    compare("gated_context", gated(bf16("attention_context"), bf16("attention_gate")), "same input")
    compare("attention_output", F.linear(bf16("gated_context"), weights["out_proj.weight"]), "same input")
    x = reference_norm(torch, weights["embed.weight"][token_ids.tolist()], weights["embed_norm.weight"])
    x = reference_norm(torch, x, weights["input_layernorm.weight"])
    projected = {name: F.linear(x, weights[name + "_proj.weight"]) for name in ("q", "k", "v", "relative", "sink")}
    q = clipped(projected["q"].float().reshape(rows, heads, dim) * weights["q_clip.weight"], caps[0])
    rel = projected["relative"].float().reshape(rows, *weights["relative_clip.weight"].shape)
    rel = F.linear(clipped(rel * weights["relative_clip.weight"], caps[1]), weights["relative_bank.weight"])

    kv = {}
    for port in ("k", "v"):
        filters = weights[port + "_conv.weight"]
        raw = projected[port].float()
        prepared = F.conv1d(F.pad(raw.T[None].contiguous(), (filters.shape[1] - 1, 0)),
                            filters[:, None, :], groups=filters.shape[0])[0].T
        value = ((raw + prepared) / sqrt(filters.shape[1] + 1)).bfloat16().float().reshape(rows, kv_heads, dim)
        if port == "k":
            value = clipped(value, caps[2])
        else:
            value = (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
        kv[port] = value.transpose(0, 1)
    context = reference_attention(q, kv["k"], kv["v"], rel, projected["sink"])
    gate = F.linear(x, weights["gate_proj.weight"])
    compare("attention_context", context, "connected")
    expected_attention = F.linear(gated(context, gate), weights["out_proj.weight"])
    compare("attention_output", expected_attention, "connected")
    if expert_ingress:
        def conv(source, field="attn_sconv.weight"):
            filters = weights[field]
            wide = source.float()
            padded = F.pad(wide.T[None].contiguous(), (filters.shape[1] - 1, 0))
            value = F.conv1d(padded, filters[:, None, :], groups=filters.shape[0])[0].T
            return ((value + wide) / sqrt(filters.shape[1] + 1)).bfloat16()

        def mix(state, residual):
            bank = torch.stack((state.float(), residual.float()), dim=1)
            bank = bank * torch.rsqrt(bank.square().mean(-1, keepdim=True) + 1e-6)
            logits = (bank @ weights["ffn_res_query.weight"]) / sqrt(bank.shape[-1])
            return (torch.softmax(logits, dim=1).unsqueeze(-1) * bank).sum(dim=1)

        compare("attention_conv", conv(bf16("attention_output")), "same input")
        torch.testing.assert_close(
            torch.from_numpy(view("expert_depth_mix").copy()), mix(bf16("embedded"), bf16("attention_conv")),
            atol=2e-6, rtol=1e-5,
        )
        same_input = reference_norm(torch, torch.from_numpy(view("expert_depth_mix").copy()), weights["ffn_norm.weight"])
        compare("expert_input", same_input, "same input")
        expected_embedding = reference_norm(
            torch, weights["embed.weight"][token_ids.tolist()], weights["embed_norm.weight"],
        )
        expected_mix = mix(expected_embedding, conv(expected_attention))
        expected_expert_input = reference_norm(torch, expected_mix, weights["ffn_norm.weight"])
        compare("expert_input", expected_expert_input, "connected")
        if "expert_ids" in graph["activation_buffers"]:
            ids = torch.from_numpy(view("expert_ids", np.int32).copy()).long()
            route_weights = torch.from_numpy(view("route_weights").copy())
            logits = torch.from_numpy(view("router_logits").copy())
            router_weight = weights["router.weight"]
            same_input_logits = F.linear(bf16("expert_input").float(), router_weight)
            connected_logits = F.linear(expected_expert_input.float(), router_weight)
            print(f"router logits connected max_abs={(logits - connected_logits).abs().max().item():.8g}")
            torch.testing.assert_close(logits, same_input_logits, atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(logits, connected_logits, atol=1e-2, rtol=1e-2)
            order = ids.argsort(dim=-1)
            actual_ids = ids.gather(-1, order)
            actual_weights = route_weights.gather(-1, order)
            for label, reference in (("same input", same_input_logits), ("connected", connected_logits)):
                unbiased = reference.sigmoid()
                expected_ids = (unbiased + weights["router.bias"]).topk(ids.shape[-1]).indices.sort(dim=-1).values
                torch.testing.assert_close(actual_ids, expected_ids)
                expected_weights = unbiased.gather(-1, expected_ids)
                expected_weights = 8.0 * expected_weights / expected_weights.sum(dim=-1, keepdim=True)
                print(f"route weights {label} max_abs={(actual_weights - expected_weights).abs().max().item():.8g}")
                atol, rtol = (2e-6, 1e-5) if label == "same input" else (3e-3, 1e-2)
                torch.testing.assert_close(actual_weights, expected_weights, atol=atol, rtol=rtol)
        if layer:
            def experts(source, indices, scores):
                output = torch.zeros_like(source, dtype=torch.float32)
                route_outputs = torch.empty((*indices.shape, source.shape[-1]), dtype=source.dtype)
                for expert_id in indices.unique(sorted=True).tolist():
                    row, slot = torch.where(indices == expert_id)
                    gate, up = F.linear(source[row], weights["experts.gate_up"][expert_id]).float().chunk(2, dim=-1)
                    active = (4.0 * (gate / 4.0).tanh() * gate.sigmoid() * (25.0 * (up / 25.0).tanh())).bfloat16()
                    down = F.linear(active, weights["experts.down"][expert_id])
                    route_outputs[row, slot] = down
                    output.index_add_(0, row, down.float() * scores[row, slot, None])
                return route_outputs, output.bfloat16()

            native_routes, native_mixture = experts(bf16("expert_input"), ids, route_weights)
            compare("expert_output", native_routes, "same input")
            compare("expert_mixture", native_mixture, "same input")
            compare("mlp_conv", conv(bf16("expert_mixture"), "mlp_sconv.weight"), "same input")
            compare("first_layer_output", (bf16("attention_conv").float() + bf16("mlp_conv").float()).bfloat16(), "same input")
            _, connected_mixture = experts(expected_expert_input, expected_ids, expected_weights)
            connected_attention = conv(expected_attention)
            connected_mlp = conv(connected_mixture, "mlp_sconv.weight")
            for name, reference, max_abs, max_rms in (
                ("expert_mixture", connected_mixture, 0.008, 0.0006),
                ("first_layer_output", (connected_attention.float() + connected_mlp.float()).bfloat16(), 0.016, 0.00035),
            ):
                # Distinctly report differences propagated through prior BF16
                # stores. The identical-input checks above retain their bounds.
                actual, expected = bf16(name).float(), reference.float()
                error = (actual - expected).abs()
                local_bound_exceeded = (error > 2e-3 + 1.6e-2 * expected.abs()).count_nonzero().item()
                rms = error.square().mean().sqrt().item()
                print(f"{name} connected max_abs={error.max().item():.8g} rms={rms:.8g} "
                      f"local_bound_exceeded={local_bound_exceeded}/{error.numel()}")
                assert error.max().item() <= max_abs and rms <= max_rms
                if name == "first_layer_output":
                    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1.6e-2)
            if check_provider:
                check_expert_rejection(library, bf16, ids, route_weights, weights)

        history = view("attention_history").copy()
        output = view("expert_input", np.uint16).copy()
        if layer:
            mlp_history = view("mlp_history").copy()
            layer_output = view("first_layer_output", np.uint16).copy()
        ids = view("ids", np.int32)
        ids[-1] = config["vocab_size"]
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("attention_history"), history)
        np.testing.assert_array_equal(view("expert_input", np.uint16), output)
        if layer:
            np.testing.assert_array_equal(view("mlp_history"), mlp_history)
            np.testing.assert_array_equal(view("first_layer_output", np.uint16), layer_output)

    if check_provider:
        provider = library.ck_gqa_relative_sink_checked_bf16
        provider.argtypes = [C.c_void_p, C.c_size_t] * 8 + [C.c_size_t] * 8
        provider.restype = C.c_int
        inputs = [view(name, np.uint16).copy() for name in ("q_clip", "k_ready", "v_ready", "relative_logits", "sink")]
        output = np.full((rows, heads, dim), 0x3f80, np.uint16)
        scores = np.empty(rows, np.float32)
        staged = np.empty_like(output)
        band = inputs[3].shape[-1]

        def native(*, result=output, workspace=scores, position=0):
            arguments = [item for array in (*inputs, result, workspace, staged)
                         for item in (array.ctypes.data, array.size)]
            return provider(*arguments, rows, heads, kv_heads, dim, rows, position, band, window)

        assert native() == 0
        np.testing.assert_array_equal(output, view("attention_context", np.uint16))
        snapshot = output.copy()
        inputs[2][:, -1, :] = 0x4040
        assert native() == 0
        np.testing.assert_array_equal(output[:-1], snapshot[:-1])
        assert np.any(output[-1] != snapshot[-1])
        snapshot = output.copy()
        assert native(workspace=scores[:1]) == -2
        assert native(position=rows) == -2
        assert native(result=inputs[0]) == -2
        inputs[0][-1, -1, -1] = 0x7fc0
        assert native() == -3
        np.testing.assert_array_equal(output, snapshot)


def check_expert_rejection(library, bf16, ids, route_weights, weights):
    import torch

    expert = library.ck_routed_softcapped_experts_checked_bf16
    expert.argtypes = [C.c_void_p] * 8 + [C.c_size_t] * 6 + [C.c_float] * 2 + [C.c_size_t] * 5
    expert.restype = C.c_int
    hidden = bf16("expert_input").view(torch.uint16).numpy()
    selected = ids.int().numpy().copy()
    scores = route_weights.numpy().copy()
    gate, down = (weights[name].view(torch.uint16).numpy().copy()
                  for name in ("experts.gate_up", "experts.down"))
    rows, width = hidden.shape
    expert_count, _, inner = down.shape
    top_k = selected.shape[-1]
    output = np.full((rows, width), 0x3f80, dtype=np.uint16)
    routes = np.full((rows, top_k, width), 0x4000, dtype=np.uint16)
    work = np.zeros(4 * rows * width + 2 * (4 * rows * width + 5 * rows * inner + routes.size), dtype=np.uint8)

    def run_experts(*, capacity=work.size, destination=output):
        pointers = [arr.ctypes.data for arr in (hidden, selected, scores, gate, down, destination, routes, work)]
        return expert(*pointers, capacity, rows, width, inner, expert_count, top_k, 4.0, 25.0,
                      hidden.size, selected.size, routes.size, gate.size, down.size)

    assert run_experts(capacity=work.size - 1) == -2
    assert run_experts(destination=hidden) == -2
    saved = selected[-1, -1].item()
    selected[-1, -1] = expert_count
    assert run_experts() == -3
    selected[-1, -1] = selected[-1, 0]
    assert run_experts() == -3
    selected[-1, -1] = saved
    expert_id = int(selected.max())
    saved = gate[expert_id, -1, -1].item()
    gate[expert_id, -1, -1] = 0x7fc0
    assert run_experts() != 0
    gate[expert_id, -1, -1] = saved
    np.testing.assert_array_equal(output, 0x3f80)
    np.testing.assert_array_equal(routes, 0x4000)
    assert run_experts() == 0
    np.testing.assert_array_equal(output, bf16("expert_mixture").view(torch.uint16).numpy())
    np.testing.assert_array_equal(routes, bf16("expert_output").view(torch.uint16).numpy())


@pytest.mark.parametrize("stage", ["attention", "expert_ingress", "router", "layer"])
def test_generated_bf16_relative_context(tmp_path, stage):
    torch = pytest.importorskip("torch")
    from version.v8.decision.build_inkling_decision_bf16_attention import build_circuit as attention
    from version.v8.decision.build_inkling_decision_bf16_expert_ingress import build_circuit as expert
    from version.v8.decision.build_inkling_decision_bf16_expert_router import build_circuit as router
    from version.v8.decision.build_inkling_decision_bf16_first_layer import build_circuit as layer

    build_circuit = {"attention": attention, "expert_ingress": expert, "router": router, "layer": layer}[stage]
    caps = (2.0, 1.2, 2.0)
    router_geometry = {"experts": 9, "top_k": 3} if stage in {"router", "layer"} else {}
    if stage == "layer":
        router_geometry["inner"] = 7
    graph, config, schema = build_circuit(
        4, vocabulary=17, width=12, heads=4, kv_heads=2, head_dim=6, relative_dim=3, band=2, window=3,
        query_clip=caps[0], relative_clip=caps[1], key_clip=caps[2], **router_geometry,
    )
    rng = torch.Generator().manual_seed(1731)
    weights = {name: torch.randn(shape, generator=rng).to(torch.bfloat16 if kind == "BF16" else torch.float32)
               for name, (shape, kind) in schema.items()}
    check_attention(tmp_path, graph, config, schema, weights, np.array([2, 16, 0, 2], np.int32), window=3, caps=caps, check_provider=True)


@pytest.fixture(scope="module")
def released_projected_attention(released_kv):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    token_ids, kv_weights = released_kv
    weights = dict(kv_weights)
    fields = {
        "gate_proj.weight": ("gate_attn.weight", "8598a89a1d5f8b104eb067e4f9792d8142e5fe3648b5245d3804d86b5b68297b"),
        "out_proj.weight": ("wo_ud.weight", "61f06d28dfd126e05303f2725ca3d840b2e9a557b65519e942d1e87659cf572a"),
    }
    root = Path(os.environ["CK_INKLING_DECISION_CHECKPOINT"])
    with safe_open(root / "model-00001-of-00013.safetensors", framework="pt", device="cpu") as store:
        for name, (field, digest) in fields.items():
            value = store.get_tensor("layers.0.attn." + field)
            assert value.dtype == torch.bfloat16
            assert hashlib.sha256(value.view(torch.uint16).numpy().tobytes()).hexdigest() == digest
            weights[name] = value
    return token_ids, weights


@pytest.mark.parametrize("stage", ["attention", "expert_ingress", "router", "layer"])
def test_released_bf16_relative_context(tmp_path, released_projected_attention, stage):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open
    from version.v8.decision.inkling_decision_checkpoint import prepare_tensor
    from version.v8.decision.build_inkling_decision_bf16_attention import build_circuit as attention
    from version.v8.decision.build_inkling_decision_bf16_expert_ingress import build_circuit as expert
    from version.v8.decision.build_inkling_decision_bf16_expert_router import build_circuit as router
    from version.v8.decision.build_inkling_decision_bf16_first_layer import build_circuit as layer

    token_ids, supplied = released_projected_attention
    weights = dict(supplied)
    if stage != "attention":
        fields = {
            "attn_sconv.weight": ("layers.0.attn_sconv.weight",
                                  "513161b1ddd2282b5ba8967c77fe1c82b4ec773f4527f4066170f40fcf2f743b"),
            "ffn_res_query.weight": ("attn_res.mlp_queries.0",
                                     "7f4392eb141f29ae6b65d7cdb109f7ffae9e002573e8a284724fab71c5374797"),
            "ffn_norm.weight": ("layers.0.mlp_norm.weight",
                                "261d28e3e735c955534083e820d3eb4d070ad1dd053f29379d82a626bbd88fbd"),
        }
        if stage in {"router", "layer"}:
            fields.update({
                "router.weight": ("layers.0.mlp.gate.weight",
                                  "d3c4ce70b00a651a2f662629b3e952b7e6dfb1f5962960ea07e119d8cbcacc5c"),
                "router.bias": ("layers.0.mlp.gate.bias",
                                "e9ca3f3938ca131425d7ee0c03c681a640aedd41d2f16f533f746c15ba250814"),
            })
        if stage == "layer":
            fields.update({
                "experts.gate_up": ("layers.0.mlp.experts.w13_weight",
                                    "bfb2061feb1a0390da69ecb0a3449e41812b8adf1f5820ed626c0122dcf13886"),
                "experts.down": ("layers.0.mlp.experts.w2_weight",
                                 "9e964b188f44fa3650bd38a1bdf664517b9d943f6a69f4f01c6a2b9fc0d35147"),
                "mlp_sconv.weight": ("layers.0.mlp_sconv.weight",
                                     "edf8118fd3f4ca387e4ca43b2fdcc4fecdb551427b732acef3bd42b0ddb5c646"),
            })
        root = Path(os.environ["CK_INKLING_DECISION_CHECKPOINT"])
        with safe_open(root / "model-00001-of-00013.safetensors", framework="pt", device="cpu") as store:
            for name, (field, digest) in fields.items():
                value = store.get_tensor(field)
                stored = value.view(torch.uint16) if value.dtype == torch.bfloat16 else value
                assert hashlib.sha256(stored.numpy()).hexdigest() == digest
                if name.endswith("sconv.weight"):
                    value = value.squeeze(1)
                elif name == "ffn_norm.weight":
                    value = value.float()
                elif name == "experts.gate_up":
                    value = prepare_tensor(value, transform="deinterleave")
                weights[name] = value
    build_circuit = {"attention": attention, "expert_ingress": expert, "router": router, "layer": layer}[stage]
    graph, config, schema = build_circuit(len(token_ids))
    check_attention(tmp_path, graph, config, schema, weights, token_ids, window=1024,
                    caps=(22.627416997969522, 8.0, 22.627416997969522))
