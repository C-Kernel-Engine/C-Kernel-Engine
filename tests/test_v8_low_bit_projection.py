"""Synthetic GGUF blocks, no checkpoint. Replay pinned GGML outputs through C codegen."""
import ctypes
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts import convert_gguf_to_bump_v8 as gguf
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from tests.test_v8_q3_k_projection import graph_for, ggml_decode

SIZES = dict(iq1_s=50, iq1_m=56, iq2_xxs=66, iq2_xs=74, iq2_s=82, q2_k=84,
             iq3_xxs=98, iq3_s=110, iq4_xs=136, q4_k=144, q6_k=210)
GOLD = Path(__file__).parent / "fixtures/low_bit_ggml.json"


def sample(name):
    rng = np.random.default_rng(744)
    packed = rng.integers(0, 256, (10, SIZES[name]), dtype=np.uint8)
    scales = np.array([0x2400, 0xa840] * 5, dtype='<u2')
    if name == 'iq1_m':
        for i in range(4):
            packed[:, 49+2*i] &= 15
            packed[:, 49+2*i] |= (((scales >> (4*i)) & 15) << 4).astype(np.uint8)
    else:
        offset = {"q2_k": 80, "q6_k": 208}.get(name, 0)
        packed[:, offset:offset+2] = scales.view(np.uint8).reshape(-1, 2)
        if name == 'q4_k':
            packed[:, 2:4] = [0, 33]
        if name == 'q2_k':
            packed[:, 82:] = [0, 33]
    return packed.ravel(), rng.integers(-128, 128, (3, 512)).astype(np.float32) / 128


def oracle(name, decode):
    packed, x = sample(name)
    dense = decode(packed, (5, 512), name.replace("_k", "_K"))
    return (x.astype(np.float64) @ dense.astype(np.float64).T).astype(np.float32)


@pytest.mark.parametrize("name", SIZES)
def test_generated_low_bit_projection(name, tmp_path, request):
    expected = np.array(json.loads(GOLD.read_text())[name], np.float32)
    if os.getenv('CK_Q3_K_GGML_BASE'):
        np.testing.assert_array_equal(oracle(name, request.getfixturevalue('ggml_decode')), expected)
    packed, x = sample(name)
    dtype = getattr(gguf, "GGML_TYPE_" + name.upper())
    assert gguf.ggml_row_bytes(dtype, 512) == 2*SIZES[name]
    with pytest.raises(gguf.GGUFError):
        gguf.ggml_row_bytes(dtype, 255)
    graph, config, schema = graph_for(3, 512, 5)
    op, = graph["block_types"]["block"]["body"]["ops"]
    op["op"] = f"linear_rows_{name}_checked"
    op["kernel"] = op["op"] + "_f32"
    op["params"]["call_constants"]["weight_bytes"] = packed.size
    schema["projection.weight"] = ([5, 512], name.upper())
    weights = {"projection.weight": packed}
    run, arena, view, loaded = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config,
                                                             extra_exports=(op["kernel"],))
    view("input")[:] = x
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), expected)
    view("input")[-1, -1] = np.inf
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), expected)

    # Direct calls exercise spans and unaligned GGUF slices that a valid
    # generated arena would never produce.
    kernel = getattr(loaded, op["kernel"])
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    kernel.argtypes = [ptr, size, ptr, size, ptr, size, size, size, size]
    raw = np.empty(packed.size + 1, np.uint8)
    raw[1:] = packed
    out = np.empty_like(expected)

    def call(nbytes, dst=out):
        return kernel(x.ctypes.data, x.size, raw.ctypes.data + 1, nbytes,
                      dst.ctypes.data, dst.size, 3, 512, 5)

    assert call(packed.size) == 0
    np.testing.assert_array_equal(out, expected)
    assert call(packed.size - 1) == -2
    assert call(packed.size, x) == -1
    # Corrupt only the final block. Earlier channels must stay unpublished.
    last = raw[-SIZES[name]:]
    if name == "iq1_m":
        last[49::2] |= 240
    else:
        offset = {"q2_k": 80, "q6_k": 208}.get(name, 0)
        last[offset:offset+2] = [0, 126]
    out.fill(42)
    assert call(packed.size) == -3
    np.testing.assert_array_equal(out, 42)


@pytest.mark.parametrize("name", SIZES)
def test_low_bit_source_spans(name):
    dtype = getattr(gguf, "GGML_TYPE_" + name.upper())
    tensors = {"bank": gguf.TensorInfo("bank", (4096, 2048, 256), dtype, 0)}
    size = SIZES[name] * 16 * 2048 * 256
    gguf.validate_gguf_payload(tensors, 64, 32, 64 + size, require_known_sizes=True)
    with pytest.raises(gguf.GGUFError, match="truncated"):
        gguf.validate_gguf_payload(tensors, 64, 32, 64 + size - 1)
    tensors["next"] = gguf.TensorInfo("next", (1,), gguf.GGML_TYPE_F32, size - 32)
    with pytest.raises(gguf.GGUFError, match="overlaps"):
        gguf.validate_gguf_payload(tensors, 64, 32, size + 64)
