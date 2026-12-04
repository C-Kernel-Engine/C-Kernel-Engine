"""Packed source import and complete generated token-to-logit execution."""

import ctypes
import hashlib
import io
import mmap
import os
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest

from tests.test_v8_intellect3_decoder_block import q5_k_blocks, reference_attention, reference_routed_ffn
from tests.test_v8_intellect3_routed_mlp import q8_0_blocks, reference_mlp
from tests.test_v8_q3_k_projection import packed_blocks, q5_1_blocks
from version.v8.scripts.build_intellect3_text_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import GGUFError, TensorInfo
from version.v8.scripts.intellect3_gguf_v8 import bind_entries, build_plan, materialize, read_sources, token_logits


def iq4_nl_blocks(rng, count):
    codebook = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                         1, 13, 25, 38, 53, 69, 89, 113], np.float32)
    codes = rng.integers(0, 16, (count, 32), dtype=np.uint8)
    d = np.full(count, 2**-13, dtype="<f2")
    packed = np.empty((count, 18), np.uint8)
    packed[:, :2] = d.view(np.uint8).reshape(count, 2)
    packed[:, 2:] = codes[:, :16] | (codes[:, 16:] << 4)
    return packed.ravel(), d[:, None] * codebook[codes]


def packed_fixture(schema):
    rng = np.random.default_rng(702)
    shards = [io.BytesIO(), io.BytesIO()]
    types = {
        "Q3_K": (11, 256, packed_blocks, slice(-2, None)),
        "Q5_K": (13, 256, q5_k_blocks, slice(0, 4)),
        "Q5_1": (7, 32, q5_1_blocks, slice(0, 4)),
        "Q8_0": (8, 32, q8_0_blocks, slice(0, 2)),
        "IQ4_NL": (20, 32, iq4_nl_blocks, slice(0, 2)),
    }
    tensors, sources, dense = {}, {}, {}
    for index, (name, (shape, dtype)) in enumerate(schema.items()):
        source = index % 2
        offset = shards[source].tell()
        if dtype == "F32":
            ggml = 0
            values = rng.normal(1 if "norm.weight" in name else 0, 0.05, shape).astype("<f4")
            raw = values
        else:
            ggml, block, pack, scale_bytes = types[dtype]
            count = int(np.prod(shape)) // block
            raw, values = pack(rng, count)
            # Keep 46 random residual updates well conditioned without zeroing any branch.
            if dtype != "Q8_0":
                raw.reshape(count, -1)[:, scale_bytes].view("<f2")[:] /= 8
                values /= 8
        shards[source].write(raw.tobytes())
        tensors[name] = TensorInfo(name, tuple(reversed(shape)), ggml, offset)
        sources[name] = (source, offset)
        dense[name] = values.reshape(shape)
    return shards, tensors, sources, dense


def test_released_shard_directories_compile_all_layers(tmp_path):
    directory = os.environ.get("CK_INTELLECT3_GGUF_HEADERS")
    if not directory:
        pytest.skip("pinned GGUF directory prefixes are required")
    sizes = (39937505568, 14853442304)
    heads = [(Path(directory) / f"shard{i}.header").read_bytes() for i in (1, 2)]
    assert [hashlib.sha256(head).hexdigest() for head in heads] == [
        "22e98003476a5579cfa95feb37baea6339cde1570b9f9f8f2ebc1b851fedea56",
        "995cf20d51e77295aaffe6c8a28f173eb0d7fa70e3ea04587d4c0bb84a7da556",
    ]
    tensors, _ = read_sources([io.BytesIO(head) for head in heads], sizes)
    source, formats = build_plan(tensors, 4)
    assert formats.count(("IQ4_NL", ("Q5_K", "Q5_K", "Q5_1"))) == 23
    assert formats.count(("Q5_1", ("Q8_0", "Q8_0", "Q8_0"))) == 22
    assert len(source["entries"]) == 780
    assert sum(entry["size"] for entry in source["entries"]) == 54781585920
    with pytest.raises(GGUFError, match="split order"):
        read_sources([io.BytesIO(head) for head in reversed(heads)], sizes)
    with pytest.raises(GGUFError, match="truncated GGUF payload"):
        read_sources([io.BytesIO(head) for head in heads], (sizes[0], 1 << 20))
    layout, calls, _, _, _ = compile_native_graph(tmp_path, source, source["template"])
    assert len(calls["operations"]) == 1011
    assert layout["memory"]["arena"]["total_size"] >= 54781585920


def test_all_46_generated_blocks_import_and_run_q8_token_io(tmp_path):
    width, heads, kv, dim, rotary, experts, vocab = 256, 8, 2, 32, 16, 10, 17
    formats = [("Q5_1", ("Q8_0",) * 3), ("IQ4_NL", ("Q5_K", "Q5_K", "Q5_1"))]
    formats = [formats[layer % 2] for layer in range(45)]
    graph, config, schema = build_circuit(
        3, formats, vocab=vocab, width=width, heads=heads, kv_heads=kv,
        dim=dim, rotary=rotary, experts=experts, inner=256, dense_inner=288)
    shards, tensors, sources, dense = packed_fixture(schema)
    entries = bind_entries(tensors, schema)
    with pytest.raises(GGUFError, match="missing=.*attn_q.bias"):
        bind_entries({k: v for k, v in tensors.items() if k != "blk.3.attn_q.bias"}, schema)
    changed = dict(tensors)
    down = "blk.2.ffn_down_exps.weight"
    changed[down] = replace(changed[down], ggml_type=7)
    with pytest.raises(GGUFError, match="blk.2.ffn_down_exps.weight"):
        bind_entries(changed, schema)
    plan = {"config": config, "template": graph, "entries": entries, "quant_summary": {}}
    layout, calls, _, _, run = compile_native_graph(tmp_path, plan, graph)
    providers = [op["call_abi"]["kernel_id"] for op in calls["operations"]]
    assert len(providers) == 1011
    assert providers.count("routed_swiglu_experts_checked_q3_k_iq4_nl") == 22
    assert providers.count("routed_swiglu_experts_checked_q3_k_q5_1") == 23
    assert providers[0] == "embedding_lookup_q8_0_checked_f32"
    assert providers[-1] == "linear_rows_q8_0_checked_f32"
    path = tmp_path / "arena.bin"
    materialize(path, layout, shards, sources)

    tokens = (2, 11)
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
        arena = (ctypes.c_uint8 * len(mapped)).from_buffer(mapped)
        try:
            actual = list(token_logits(run, arena, layout, vocab, experts, tokens))
            with pytest.raises(ValueError, match="outside the vocabulary"):
                list(token_logits(run, arena, layout, vocab, experts, (vocab,)))
            np.testing.assert_array_equal(list(token_logits(run, arena, layout, vocab, experts, tokens)), actual)
        finally:
            del arena

    keys, values = [[] for _ in range(46)], [[] for _ in range(46)]
    for pos, (token, logits) in enumerate(zip(tokens, actual, strict=True)):
        x = dense["token_embd.weight"][token].copy()
        for layer in range(46):
            def get(role, eid=None):
                matrix = dense[f"blk.{layer}.{role}"]
                return matrix if eid is None else matrix[eid]

            _, _, residual, ffn = reference_attention(
                x, pos, keys[layer], values[layer], get, heads=heads, kv_heads=kv, dim=dim, rotary=rotary)
            if layer:
                _, update = reference_routed_ffn(ffn, get)
            else:
                update = reference_mlp(ffn, *(get(f"ffn_{role}.weight") for role in ("gate", "up", "down")))
            x = residual + update
        x = x.astype(np.float64)
        x = (x / np.sqrt(np.mean(x * x) + 1e-5) * dense["output_norm.weight"]).astype(np.float32)
        expected = (dense["output.weight"].astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
        np.testing.assert_allclose(logits, expected, rtol=3e-5, atol=2e-5)
        assert logits.argmax() == expected.argmax()
        print(f"position={pos}, argmax={logits.argmax()}, max_abs={np.max(np.abs(logits - expected)):.9g}")
