"""Exercise a generated GLM MoE block against an independent causal reference."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_intellect3_routed_mlp import q8_0_blocks, reference_mlp
from tests.test_v8_q3_k_projection import ggml_decode, packed_blocks, q5_1_blocks
from version.v8.scripts.build_intellect3_decoder_block_v8 import build_circuit, decoder_block
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def q5_k_blocks(rng, count):
    scales = rng.integers(0, 64, (count, 8), dtype=np.uint8)
    mins = rng.integers(0, 64, (count, 8), dtype=np.uint8)
    codes = rng.integers(0, 32, (count, 8, 32), dtype=np.uint8)
    d = np.full(count, 2**-14, dtype="<f2")
    m = np.full(count, 2**-12, dtype="<f2")
    raw = np.empty((count, 176), dtype=np.uint8)
    raw[:, :2], raw[:, 2:4] = d.view(np.uint8).reshape(count, 2), m.view(np.uint8).reshape(count, 2)
    raw[:, 4:8] = scales[:, :4] | ((scales[:, 4:] >> 4) << 6)
    raw[:, 8:12] = mins[:, :4] | ((mins[:, 4:] >> 4) << 6)
    raw[:, 12:16] = (scales[:, 4:] & 15) | ((mins[:, 4:] & 15) << 4)
    raw[:, 16:48] = ((codes >> 4) << np.arange(8, dtype=np.uint8)[None, :, None]).sum(axis=1)
    raw[:, 48:] = ((codes[:, ::2] & 15) | ((codes[:, 1::2] & 15) << 4)).reshape(count, 128)
    return raw.ravel(), ((d[:, None] * scales)[:, :, None] * codes
                         - (m[:, None] * mins)[:, :, None]).astype(np.float32)


def reference_attention(x, position, keys, values, matrices, *, heads, kv_heads, dim, rotary):
    def norm(tensor, key):
        tensor = tensor.astype(np.float64)
        return (tensor / np.sqrt(np.mean(tensor * tensor) + 1e-5) * matrices(key + ".weight")).astype(np.float32)

    def linear(tensor, key, bias=False):
        result = (matrices(key + ".weight").astype(np.float64) @ tensor.astype(np.float64)).astype(np.float32)
        return result + matrices(key + ".bias") if bias else result

    def rotate(tensor):
        tensor = tensor.reshape(-1, dim).copy()
        half = rotary // 2
        theta = position * np.power(1000000.0, -np.arange(half) / half)
        z = (tensor[:, :half].astype(np.float64) + 1j * tensor[:, half:rotary]) * np.exp(1j * theta)
        tensor[:, :half], tensor[:, half:rotary] = z.real, z.imag
        return tensor

    normalized = norm(x, "attn_norm")
    q = rotate(linear(normalized, "attn_q", True))
    keys.append(rotate(linear(normalized, "attn_k", True)))
    values.append(linear(normalized, "attn_v", True).reshape(kv_heads, dim))
    owner = np.arange(heads) // (heads // kv_heads)
    k_all = np.stack(keys, axis=1).astype(np.float64)[owner]
    v_all = np.stack(values, axis=1).astype(np.float64)[owner]
    score = np.einsum("htd,hd->ht", k_all, q.astype(np.float64)) / np.sqrt(dim)
    p = np.exp(score - score.max(axis=1, keepdims=True))
    attention = np.einsum("ht,htd->hd", p / p.sum(axis=1, keepdims=True), v_all).astype(np.float32)
    residual = x + linear(attention.ravel(), "attn_output")
    return q, attention, residual, norm(residual, "post_attention_norm")


def reference_routed_ffn(ffn, matrices):
    logits = matrices("ffn_gate_inp.weight").astype(np.float64) @ ffn.astype(np.float64)
    scores = 1 / (1 + np.exp(-logits))
    ids = np.argsort(-(scores + matrices("exp_probs_b.bias")))[:8]
    routed = np.zeros_like(ffn)
    for eid in sorted(ids):
        mats = [matrices(f"ffn_{role}_exps.weight", eid) for role in ("gate", "up", "down")]
        routed += np.float32(scores[eid] / scores[ids].sum()) * reference_mlp(ffn, *mats)
    shared = reference_mlp(ffn, *(matrices(f"ffn_{role}_shexp.weight") for role in ("gate", "up", "down")))
    return ids, routed + shared


def test_intellect3_block_uses_checkpoint_geometry():
    graph, _, weights = build_circuit(5)
    assert weights["blk.1.attn_q.weight"] == ([12288, 4096], "Q3_K")
    assert weights["blk.1.attn_k.weight"] == ([1024, 4096], "Q8_0")
    assert weights["blk.1.attn_v.bias"][0] == [1024]
    assert weights["blk.1.attn_v.weight"] == ([1024, 4096], "Q5_K")
    assert weights["blk.1.attn_output.weight"] == ([4096, 12288], "Q3_K")
    assert graph["activation_buffers"]["cache_k"]["shape"] == [8, 5, 128]
    rotary = [op["params"]["RD"] for op in graph["block_types"]["block"]["body"]["ops"]
              if op["op"] == "rope_split_partial_position_checked"]
    assert rotary == [64, 64]


@pytest.mark.parametrize("fixture", ["synthetic-f32", "synthetic-packed", "checkpoint"])
def test_generated_decoder_block_cached_continuation(tmp_path, request, fixture):
    released = fixture == "checkpoint"
    capacity, width, heads, kv_heads, dim, rotary, experts = 5, 256, 12, 3, 24, 12, 10
    if released:
        directory = os.environ.get("CK_INTELLECT3_BLOCK_SLICES")
        if not directory:
            pytest.skip("released INTELLECT-3 block tensor slices are required")
        decode = request.getfixturevalue("ggml_decode")
        path = Path(__file__).resolve().parents[1] / "version/v8/reports/intellect3-block1-20261204.json"
        evidence = json.loads(path.read_text())
        slot_order = evidence["retained_expert_ids"]
        width, heads, kv_heads, dim, rotary, experts = 4096, 96, 8, 128, 64, 128
        graph, config, schema = build_circuit(capacity, slots=len(slot_order))
    else:
        if fixture == "synthetic-packed":
            heads, kv_heads, dim, rotary = 12, 3, 64, 32
        slot_order = list(range(experts))
        graph, config, schema = decoder_block(capacity, width=width, heads=heads, kv_heads=kv_heads,
                                              dim=dim, rotary=rotary, experts=experts, inner=256, slots=experts,
                                              packed_attention=fixture == "synthetic-packed")
    rng = np.random.default_rng(450)
    packed, dense = {}, {}
    for name, (shape, dtype) in schema.items():
        if released:
            asset = evidence["tensors"][name]
            raw = (Path(directory) / name).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == asset["sha256"]
            if dtype == "F32":
                dense[name] = packed[name] = np.frombuffer(raw, dtype="<f4").reshape(shape)
            else:
                packed[name] = np.frombuffer(raw, "u1")
                if ".attn_" in name:
                    dense[name] = decode(packed[name], shape, asset["storage"])
        elif dtype == "F32":
            packed[name] = dense[name] = rng.normal(
                1 if name.endswith("norm.weight") else 0, 0.035, shape).astype(np.float32)
        else:
            pack, block = {"Q3_K": (packed_blocks, 256), "Q5_1": (q5_1_blocks, 32), "Q5_K": (q5_k_blocks, 256),
                           "Q8_0": (q8_0_blocks, 32)}[dtype]
            packed[name], values = pack(rng, int(np.prod(shape)) // block)
            if fixture == "synthetic-packed" and dtype == "Q5_1":
                # Keep this synthetic expert's residual scale comparable to its input.
                packed[name].reshape(-1, 24)[:, :4].view("<f2")[:] /= 8
                values /= 8
            dense[name] = values.reshape(shape)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, packed, schema, source_config=config)
    slots = view("expert_slots", np.int32)
    slots.fill(-1)
    slots[slot_order] = np.arange(len(slot_order), dtype=np.int32)
    cache = {name: view("cache_" + name) for name in ("k", "v")}
    tolerance = {"atol": 1e-5, "rtol": 5e-6}
    inputs = rng.normal(0, 0.3, (2 if released else 3, width)).astype(np.float32)

    def expert_matrix(name, expert=None):
        if name in dense:
            return dense[name] if expert is None else dense[name][expert]
        shape, dtype = schema[name]
        raw = packed[name]
        if expert is not None:
            slot = slots[expert]
            assert slot >= 0, f"oracle selected unretained expert {expert}"
            length = len(raw) // len(slot_order)
            raw = raw[slot * length:(slot + 1) * length]
        return decode(raw, shape[-2:], {"Q3_K": "q3_K", "Q5_1": "q5_1", "Q8_0": "q8_0"}[dtype])

    def oracle(x, position, keys, values):
        q, attention, residual, ffn = reference_attention(
            x, position, keys, values, lambda key: dense["blk.1." + key],
            heads=heads, kv_heads=kv_heads, dim=dim, rotary=rotary)
        ids, update = reference_routed_ffn(ffn, lambda key, eid=None: expert_matrix("blk.1." + key, eid))
        return q, attention, ids, residual + update

    def execute(sequence):
        for state in cache.values():
            state.fill(np.nan)
        keys, values = [], []
        results = []
        for position, x in enumerate(sequence):
            q, attention, ids, expected = oracle(x, position, keys, values)
            view("hidden")[0] = x
            assert run(arena, len(arena), position) == 0
            for role in ("q", "k"):
                before = view(role).reshape(-1, dim)
                after = view(role + "_positioned")
                np.testing.assert_array_equal(after[:, rotary:], before[:, rotary:])
                if position:
                    assert np.max(np.abs(after[:, :rotary] - before[:, :rotary])) > 0.01
            np.testing.assert_allclose(view("q_positioned"), q, **tolerance)
            np.testing.assert_allclose(view("attention_out").reshape(heads, dim), attention, **tolerance)
            np.testing.assert_array_equal(view("indices", np.int32)[0], ids)
            np.testing.assert_allclose(view("block_output")[0], expected, **tolerance)
            if released:
                assert ids.tolist() == evidence["routed_ids"][position]
                print(f"position={position}, output_max_abs={np.max(np.abs(view('block_output')[0] - expected)):.9g}")
            for role, history in (("k", keys), ("v", values)):
                np.testing.assert_allclose(cache[role][:, :position + 1], np.stack(history, axis=1), **tolerance)
                assert np.isnan(cache[role][:, position + 1:]).all()
            results.append(view("block_output")[0].copy())
        return np.asarray(results)

    before = execute(inputs)
    old_cache = {role: value.tobytes() for role, value in cache.items()}
    assert run(arena, len(arena), capacity) != 0
    assert {role: value.tobytes() for role, value in cache.items()} == old_cache
    np.testing.assert_array_equal(view("block_output")[0], before[-1])
    if not released:
        changed = inputs.copy()
        changed[0] *= -1
        assert np.max(np.abs(execute(changed)[1] - before[1])) > 0.01
    np.testing.assert_array_equal(execute(inputs), before)
    if released:
        expanded = tmp_path / "expanded"
        expanded.mkdir()
        baseline, baseline_config, baseline_schema = build_circuit(
            capacity, slots=len(slot_order), packed_attention=False)
        expanded_weights = {name: dense[name] if ".attn_" in name else data for name, data in packed.items()}
        baseline_run, baseline_arena, baseline_view, _ = compile_checked_weight_graph(
            expanded, baseline, expanded_weights, baseline_schema, source_config=baseline_config)
        baseline_view("expert_slots", np.int32)[:] = slots
        for position, x in enumerate(inputs):
            baseline_view("hidden")[0] = x
            assert baseline_run(baseline_arena, len(baseline_arena), position) == 0
            np.testing.assert_array_equal(baseline_view("block_output")[0], before[position])
        for role in ("k", "v"):
            np.testing.assert_array_equal(baseline_view("cache_" + role)[:, :len(inputs)],
                                          cache[role][:, :len(inputs)])
