"""Run native Q3_K projection with no dense weight copy in the generated graph."""

import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_IQ1_M, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q3_K, GGML_TYPE_Q5_1, ggml_row_bytes,
)
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph

FILES = {
    "gate": ("expert0-gate.q3_k", "85b64e5bf6df1d63117eefabe7b30fd56594a8cdc8bb73e2dcfce5409ef89d86"),
    "up": ("expert0-up.q3_k", "29848c4fda66d4e2fd3eba201a930fe244a822eee2ac93a2dde17de6f26214d4"),
    "down": ("expert0-down.q5_1", "22f9d05b1b044b4ee832ec25ee0eec6e58e33bcaea719fa6a4621fde4f7f2d04"),
}


PACKED_TYPES = {"q3_k": GGML_TYPE_Q3_K, "q5_1": GGML_TYPE_Q5_1,
                "iq1_m": GGML_TYPE_IQ1_M, "iq3_xxs": GGML_TYPE_IQ3_XXS}


def linear_op(name, rows, width, channels, *, source, weight, dtype="q3_k"):
    op = f"linear_rows_{dtype}_checked"
    ggml_type = PACKED_TYPES[dtype]
    return {
        "id": name, "op": op, "kernel": op + "_f32", "returns_status": True,
        "weight_refs": {"weight": weight},
        "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
        "params": {"M": rows, "K": width, "N": channels, "call_constants": {
            "input_elements": rows * width, "weight_bytes": channels * ggml_row_bytes(ggml_type, width),
            "output_elements": rows * channels, "rows": rows, "width": width, "channels": channels,
        }},
    }


def graph_for(rows, width, channels):
    graph = projection_graph(rows, width, channels)
    graph["name"] = "q3_k_projection"
    graph["native_entry"]["function"] = "ck_q3_k_projection"
    graph["block_types"]["block"]["body"]["ops"] = [
        linear_op("output", rows, width, channels, source="external:input", weight="projection.weight"),
    ]
    config = dict(num_layers=1, embed_dim=width, num_heads=1, num_kv_heads=1, head_dim=width,
                  intermediate_size=channels, context_length=rows, max_seq_len=rows,
                  activation_buffer_dtypes={"input": "fp32", "output": "fp32"})
    schema = {"projection.weight": ([channels, width], "Q3_K")}
    return graph, config, schema


def packed_blocks(rng, count):
    """Pack known logical groups rather than decoding the bytes under test."""
    scales = rng.integers(-32, 32, (count, 4, 4))
    codes = rng.integers(-4, 4, (count, 2, 4, 32))
    steps = np.exp2(rng.integers(-12, -5, count)).astype("<f2")
    packed = np.empty((count, 110), dtype=np.uint8)
    bits = 1 << np.arange(8)[None, :, None]
    packed[:, :32] = ((codes.reshape(count, 8, 32) >= 0) * bits).sum(axis=1)
    packed[:, 32:96] = (((codes & 3) << (2 * np.arange(4)[None, None, :, None]))
                        .sum(axis=2).reshape(count, 64))
    unsigned = scales + 32
    packed[:, 96:104] = ((unsigned[:, :2] & 15) | ((unsigned[:, 2:] & 15) << 4)).reshape(count, 8)
    packed[:, 104:108] = ((unsigned >> 4) << (2 * np.arange(4)[None, :, None])).sum(axis=1)
    packed[:, 108:] = steps.view(np.uint8).reshape(count, 2)
    dense = steps.astype(np.float32)[:, None] * np.repeat(scales.reshape(count, 16), 16, axis=1)
    dense *= codes.reshape(count, 256)
    return packed.ravel(), dense


@pytest.fixture
def ggml_decode():
    library = os.environ.get("CK_Q3_K_GGML_BASE")
    if not library:
        pytest.skip("pinned llama.cpp GGML base library is required")
    ggml = ctypes.CDLL(library)

    class InitParams(ctypes.Structure):
        _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p),
                    ("no_alloc", ctypes.c_bool)]

    ggml.ggml_init.argtypes = [InitParams]
    ggml.ggml_init.restype = ctypes.c_void_p
    ggml.ggml_free.argtypes = [ctypes.c_void_p]
    ggml.ggml_free.restype = None
    ctx = ggml.ggml_init(InitParams(1024, None, True))
    assert ctx

    def read(packed, shape, dtype):
        dense = np.empty(shape, dtype=np.float32)
        decode = getattr(ggml, f"dequantize_row_{dtype}")
        decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        decode.restype = None
        decode(packed.ctypes.data, dense.ctypes.data, dense.size)
        return dense

    try:
        yield read
    finally:
        ggml.ggml_free(ctx)


@pytest.fixture
def ggml_dequant(request):
    directory = os.environ.get("CK_INTELLECT3_ROUTER_SLICES")
    if not directory:
        pytest.skip("pinned packed expert slices are required")
    decode = request.getfixturevalue("ggml_decode")

    def read(role, shape):
        filename, digest = FILES[role]
        contents = (Path(directory) / filename).read_bytes()
        assert hashlib.sha256(contents).hexdigest() == digest
        packed = np.frombuffer(contents, dtype=np.uint8)
        return packed, decode(packed, shape, "q5_1" if role == "down" else "q3_K")

    return read


def q5_1_blocks(rng, count):
    codes = rng.integers(0, 32, (count, 32), dtype=np.uint8)
    d = np.full(count, 0.03125, dtype="<f2")
    m = np.full(count, -0.375, dtype="<f2")
    raw = np.empty((count, 24), dtype=np.uint8)
    raw[:, :2] = d.view(np.uint8).reshape(count, 2)
    raw[:, 2:4] = m.view(np.uint8).reshape(count, 2)
    raw[:, 4:8] = np.packbits(codes >> 4, axis=1, bitorder="little")
    raw[:, 8:] = (codes[:, :16] & 15) | ((codes[:, 16:] & 15) << 4)
    return raw.ravel(), (d[:, None] * codes + m[:, None]).astype(np.float32)


@pytest.mark.parametrize("released", [False, True], ids=["synthetic", "checkpoint"])
def test_generated_q3_k_projection(tmp_path, released, request):
    rng = np.random.default_rng(615)
    if released:
        width, channels = 4096, 1408
        packed, dense = request.getfixturevalue("ggml_dequant")("gate", (channels, width))
    else:
        width, channels = 512, 5
        packed, dense = packed_blocks(rng, channels * (width // 256))
        dense = dense.reshape(channels, width)

    rows = 3
    inputs = rng.normal(size=(rows, width)).astype(np.float32)
    graph, config, schema = graph_for(rows, width, channels)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {"projection.weight": packed}, schema, source_config=config)
    view("input")[:] = inputs
    assert run(arena, len(arena)) == 0
    expected = (inputs.astype(np.float64) @ dense.astype(np.float64).T).astype(np.float32)
    assert np.max(np.abs(expected)) > 0.1
    np.testing.assert_array_equal(view("output"), expected)
    view("input")[0, 0] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), expected)


def test_generated_q3_k_projection_rejects_truncated_weight(tmp_path):
    graph, config, schema = graph_for(1, 256, 1)
    with pytest.raises(ValueError, match="storage disagrees"):
        compile_checked_weight_graph(tmp_path, graph, {"projection.weight": np.zeros(109, np.uint8)},
                                     schema, source_config=config)


@pytest.mark.parametrize("released", [False, True], ids=["synthetic", "checkpoint"])
def test_generated_mixed_packed_expert(tmp_path, released, request):
    rng = np.random.default_rng(408)
    rows, width, inner = (3, 4096, 1408) if released else (3, 256, 512)
    schema = {f"expert.{role}": ([inner, width], "Q3_K") for role in ("gate", "up")}
    schema["expert.down"] = ([width, inner], "Q5_1")
    packed, dense = {}, {}
    for name, (shape, dtype) in schema.items():
        if released:
            packed[name], dense[name] = request.getfixturevalue("ggml_dequant")(name.split(".")[-1], shape)
        elif dtype == "Q3_K":
            packed[name], values = packed_blocks(rng, shape[0] * (shape[1] // 256))
            dense[name] = values.reshape(shape)
        else:
            packed[name], values = q5_1_blocks(rng, shape[0] * (shape[1] // 32))
            dense[name] = values.reshape(shape)

    inputs = rng.normal(0.0, 0.25, (rows, width)).astype(np.float32)
    check_mixed_expert(tmp_path, inputs, schema, packed, dense)


def check_mixed_expert(tmp_path, inputs, schema, packed, dense):
    """Compare every stage of a single packed SwiGLU expert before routing."""
    rows, width = inputs.shape
    inner, k = schema["expert.gate"][0]
    assert width == k and schema["expert.up"][0] == [inner, width]
    assert schema["expert.down"][0] == [width, inner]
    graph, config, _ = graph_for(rows, width, width)
    graph["name"] = "mixed_packed_expert"
    graph["native_entry"]["function"] = "ck_mixed_packed_expert"
    config["intermediate_size"] = inner
    for key in ("gate", "up", "activation"):
        graph["activation_buffers"][key] = {"shape": [rows, inner]}
        graph["activation_bindings"][key] = key
        config["activation_buffer_dtypes"][key] = "fp32"
    graph["block_types"]["block"]["body"]["ops"] = [
        *(linear_op(role, rows, width, inner, source="external:input", weight=f"expert.{role}",
                    dtype=schema[f"expert.{role}"][1].lower())
          for role in ("gate", "up")),
        {
            "id": "activation", "op": "silu_mul_rows_checked", "kernel": "silu_mul_rows_checked_f32",
            "returns_status": True,
            "graph_slots": {"inputs": {"gate": "gate", "up": "up"}, "outputs": {"output": "activation"}},
            "params": {"N": rows * inner, "call_constants": dict.fromkeys(
                ("gate_elements", "up_elements", "output_elements", "elements"), rows * inner)},
        },
        linear_op("output", rows, inner, width, source="activation", weight="expert.down",
                  dtype=schema["expert.down"][1].lower()),
    ]
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, packed, schema, source_config=config)
    view("input")[:] = inputs
    assert run(arena, len(arena)) == 0
    gate, up = [(inputs.astype(np.float64) @ dense["expert." + role].astype(np.float64).T).astype(np.float32)
                for role in ("gate", "up")]
    np.testing.assert_array_equal(view("gate"), gate)
    np.testing.assert_array_equal(view("up"), up)
    activation = ((gate.astype(np.float64) / (1 + np.exp(-gate.astype(np.float64)))) * up).astype(np.float32)
    np.testing.assert_allclose(view("activation"), activation, rtol=3e-6, atol=5e-7)
    actual_activated = view("activation").astype(np.float64)
    down = dense["expert.down"].astype(np.float64).T
    np.testing.assert_array_equal(view("output"), (actual_activated @ down).astype(np.float32))
    expected = (activation.astype(np.float64) @ down).astype(np.float32)
    np.testing.assert_allclose(view("output"), expected, rtol=3e-6, atol=5e-6)
    print(f"mixed expert activation max abs={np.max(np.abs(view('activation') - activation)):.9g}, "
          f"connected output max abs={np.max(np.abs(view('output') - expected)):.9g}, "
          f"arena bytes={len(arena)}")
