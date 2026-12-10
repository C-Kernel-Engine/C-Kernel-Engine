"""Verify a connected dense/routed decoder pair on synthetic and pinned weights."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_intellect3_decoder_block import q5_k_blocks, reference_attention, reference_routed_ffn
from tests.test_v8_intellect3_routed_mlp import q8_0_blocks, reference_mlp
from tests.test_v8_q3_k_projection import ggml_decode, packed_blocks, q5_1_blocks
from version.v8.scripts.build_intellect3_decoder_block_v8 import build_pair, decoder_pair
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.parametrize("released", [False, True], ids=["synthetic", "checkpoint"])
def test_dense_then_routed_with_independent_caches(tmp_path, request, released):
    capacity = 4
    rng = np.random.default_rng(672)
    if released:
        directory = os.environ.get("CK_INTELLECT3_PAIR_SLICES")
        if not directory:
            pytest.skip("released INTELLECT-3 dense and routed block slices are required")
        decode = request.getfixturevalue("ggml_decode")
        reports = Path(__file__).resolve().parents[1] / "version/v8/reports"
        assets = json.loads((reports / "intellect3-block1-20261204.json").read_text())["tensors"]
        evidence = json.loads((reports / "intellect3-two-block-20261204.json").read_text())
        assets.update(evidence["tensor_overrides"])
        slot_order = evidence["retained_expert_ids"]
        width, heads, kv, dim, rotary, experts = 4096, 96, 8, 128, 64, 128
        graph, config, schema = build_pair(capacity, slots=len(slot_order))
    else:
        width, heads, kv, dim, rotary, experts = 256, 8, 2, 32, 16, 10
        slot_order = list(range(experts))
        graph, config, schema = decoder_pair(capacity, dense_inner=288, width=width, heads=heads,
                                             kv_heads=kv, dim=dim, rotary=rotary, experts=experts,
                                             inner=256, slots=experts)
    packed, dense = {}, {}
    for name, (shape, dtype) in schema.items():
        if released:
            raw = (Path(directory) / name).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == assets[name]["sha256"], name
            packed[name] = (np.frombuffer(raw, "<f4").reshape(shape) if dtype == "F32"
                            else np.frombuffer(raw, "u1"))
            if dtype == "F32":
                dense[name] = packed[name]
            elif "_exps." not in name:
                dense[name] = decode(packed[name], shape, assets[name]["storage"])
        elif dtype == "F32":
            packed[name] = dense[name] = rng.normal(
                1 if name.endswith("norm.weight") else 0, 0.035, shape).astype(np.float32)
        else:
            pack, block = {"Q3_K": (packed_blocks, 256), "Q5_1": (q5_1_blocks, 32),
                           "Q5_K": (q5_k_blocks, 256), "Q8_0": (q8_0_blocks, 32)}[dtype]
            packed[name], values = pack(rng, int(np.prod(shape)) // block)
            if dtype == "Q5_1":
                packed[name].reshape(-1, 24)[:, :4].view("<f2")[:] /= 16
                values /= 16
            dense[name] = values.reshape(shape)

    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, packed, schema, source_config=config)
    slots = view("layer1_expert_slots", np.int32)
    slots.fill(-1)
    slots[slot_order] = np.arange(len(slot_order), dtype=np.int32)
    prefixes = ("", "layer1_")
    cache = [{kind: view(prefix + "cache_" + kind) for kind in ("k", "v")} for prefix in prefixes]
    for kind in ("k", "v"):
        assert not np.shares_memory(cache[0][kind], cache[1][kind])

    def matrix(layer, role, eid=None):
        name = f"blk.{layer}.{role}"
        if eid is None:
            return dense[name]
        slot = slots[eid]
        assert slot >= 0, f"oracle selected unretained expert {eid}"
        if not released:
            return dense[name][slot]
        span = len(packed[name]) // len(slot_order)
        return decode(packed[name][slot * span:(slot + 1) * span], schema[name][0][-2:], assets[name]["storage"])

    inputs = np.random.default_rng(450).normal(0, 0.3, (2 if released else 3, width)).astype(np.float32)

    def execute():
        keys, values = [[], []], [[], []]
        output = []
        for pair in cache:
            for target in pair.values():
                target.fill(np.nan)
        for pos, x in enumerate(inputs):
            view("hidden")[0] = x
            assert run(arena, len(arena), pos) == 0
            for layer, prefix in enumerate(prefixes):
                get = lambda role, eid=None: matrix(layer, role, eid)
                _, _, residual, ffn = reference_attention(
                    x, pos, keys[layer], values[layer], get,
                    heads=heads, kv_heads=kv, dim=dim, rotary=rotary)
                if layer == 0:
                    update = reference_mlp(ffn, *(get(f"ffn_{r}.weight") for r in ("gate", "up", "down")))
                else:
                    ids, update = reference_routed_ffn(ffn, get)
                    np.testing.assert_array_equal(view("layer1_indices", np.int32)[0], ids)
                    if released:
                        assert ids.tolist() == evidence["routed_ids"][pos]
                x = residual + update
                result = view(prefix + "block_output")[0]
                np.testing.assert_allclose(result, x, rtol=5e-6, atol=1e-5)
                for kind, histories in (("k", keys), ("v", values)):
                    target = cache[layer][kind]
                    np.testing.assert_allclose(target[:, :pos+1], np.stack(histories[layer], axis=1),
                                               rtol=5e-6, atol=1e-5)
                    assert np.isnan(target[:, pos+1:]).all()
                if released:
                    print(f"position={pos}, layer={layer}, max_abs={np.max(np.abs(result - x)):.9g}")
            output.append(result.copy())
        return np.asarray(output)

    before = execute()
    old = [target.tobytes() for pair in cache for target in pair.values()]
    assert run(arena, len(arena), capacity) != 0
    assert [target.tobytes() for pair in cache for target in pair.values()] == old
    np.testing.assert_array_equal(view("layer1_block_output")[0], before[-1])
    if not released:
        view("hidden")[0] = inputs[1]
        cache[1]["v"][:, 0] += 1
        assert run(arena, len(arena), 1) == 0
        assert np.max(np.abs(view("layer1_block_output")[0] - before[1])) > 0.01
    np.testing.assert_array_equal(execute(), before)
