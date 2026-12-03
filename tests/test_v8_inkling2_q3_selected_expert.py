"""Generated expert using the real Unsloth checkpoint's first storage pair."""

import ctypes as ct
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_inkling2_iq2_xs_projection import BLOCK
from version.v8.scripts.build_inkling2_mini_projection_circuit import selected_iq2_xs_nvfp4_expert
from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def build(folder, shape, gate_up, down, *, target="portable"):
    rows, width, inner = shape
    graph = selected_iq2_xs_nvfp4_expert(rows, width, inner)
    refs = {
        node["id"]: node["weight_refs"]["weight"]
        for node in graph["block_types"]["block"]["body"]["ops"] if "weight_refs" in node
    }
    gate, up = np.split(np.ascontiguousarray(gate_up, dtype=np.uint8).reshape(-1), 2)
    weights = {refs["gate_raw"]: gate, refs["up_raw"]: up, refs["down_raw"]: down.reshape(-1)}
    shapes = {refs["gate_raw"]: ([inner, width], "IQ2_XS"), refs["up_raw"]: ([inner, width], "IQ2_XS"),
              refs["down_raw"]: ([width, inner], "NVFP4")}
    folder.mkdir()
    return compile_checked_weight_graph(
        folder, graph, weights, shapes,
        source_config={"num_layers": 1, "num_heads": 1, "num_kv_heads": 1, "head_dim": width,
                       "embed_dim": width, "intermediate_size": inner, "context_length": rows,
                       "max_seq_len": rows, "activation_buffer_dtypes": dict.fromkeys(graph["activation_buffers"], "fp32")},
        target_isa=target, extra_exports=("quantize_row_q8_k_ref",),
    )


def test_generated_expert_applies_both_checkpoint_scales(tmp_path):
    weights = np.zeros(128, dtype=BLOCK)
    weights["scale"] = 0.125
    down = np.tile(np.array([56] * 4 + [0x22] * 32, dtype=np.uint8), 256)
    run, arena, view, _ = build(tmp_path / "expert", (2, 256, 64), weights.view(np.uint8), down)
    x = view("hidden")
    x[:] = 0
    x[:, 0] = [127, -127]
    view("gate_up_scale")[:] = 0.125
    view("down_scale")[:] = 0.25
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("gate")[:, 0], [1.984375, -1.984375])
    base = view("down").copy()
    assert np.all(base[0] > 0)
    view("down_scale")[:] = 0.5
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("down"), base * 2)
    view("down_scale")[:] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("down"), base * 2)
    view("down_scale")[:] = 0.5
    view("gate_up_scale")[:] = 0
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("down"), np.zeros_like(base))


def verified(path, digest):
    data = Path(path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    return np.frombuffer(data, np.uint8).copy()


def ggml_dot(function, width, row_bytes, weights, packed):
    matrix = np.empty((len(packed), weights.nbytes // row_bytes), dtype=np.float32)
    function.argtypes = [ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                         ct.c_void_p, ct.c_size_t, ct.c_int]
    function.restype = None
    for row in range(len(packed)):
        for channel in range(matrix.shape[1]):
            function(width, matrix.ctypes.data + 4 * (row * matrix.shape[1] + channel), 0,
                     weights.ctypes.data + channel * row_bytes, 0, packed[row].ctypes.data, 0, 1)
    return matrix


def pack_q8_0(x):
    blocks = x.reshape(x.shape[0], -1, 32)
    peak = np.abs(blocks).max(axis=-1)
    packed = np.empty((*peak.shape, 34), dtype=np.uint8)
    packed[..., :2] = (peak / np.float32(127)).astype("<f2").view(np.uint8).reshape(*peak.shape, 2)
    inverse = np.divide(np.float32(127), peak, out=np.zeros_like(peak), where=peak != 0)
    packed[..., 2:] = np.rint(blocks * inverse[..., None]).clip(-127, 127).astype(np.int8).view(np.uint8)
    return packed


@pytest.mark.parametrize("target", ["portable", "avx2_fma"])
def test_released_selected_expert_matches_ggml_packed_projections(tmp_path, target):
    gate_path = os.environ.get("CK_INKLING_IQ2_XS_EXPERT")
    down_path = os.environ.get("CK_INKLING_NVFP4_EXPERT")
    library = os.environ.get("CK_LLAMA_GGML_CPU_LIB")
    if not (gate_path and down_path and library):
        pytest.skip("released mixed expert ranges and GGML CPU oracle not configured")
    weight = verified(gate_path, "b3f5e6639cb4779942b0a4ac21babbfafadf64e7f8095008424ff9f53c5fc41e")
    down = verified(down_path, "48e2cc02b57c8cf59e36a9a0562b17ec6b692b904d3d203dc193b47699e93355")
    # F32 scalars at bytes 868204256 and 675921120 of the pinned Unsloth file.
    gate_scale = np.float32(4.505967444856651e-05)
    down_scale = np.float32(8.990181231638417e-05)
    ggml = ct.CDLL(library)
    ggml.ggml_cpu_init.argtypes = []
    ggml.ggml_cpu_init.restype = None
    ggml.ggml_cpu_init()
    try:
        checked_target_flags(target)
    except ValueError:
        pytest.skip(f"{target} unavailable")
    rows, width, inner = 4, 2304, 1152
    run, arena, view, native = build(tmp_path / "expert", (rows, width, inner), weight, down, target=target)
    x = np.random.default_rng(811).normal(0, 0.25, (rows, width)).astype(np.float32)
    view("hidden")[:] = x
    view("gate_up_scale")[:] = gate_scale
    view("down_scale")[:] = down_scale
    assert run(arena, len(arena)) == 0
    timings = []
    for _ in range(5):
        start = perf_counter()
        assert run(arena, len(arena)) == 0
        timings.append(perf_counter() - start)
    quant = native.quantize_row_q8_k_ref
    quant.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    quant.restype = None
    packed = np.empty((rows, width // 256 * 292), dtype=np.uint8)
    for row in range(rows):
        quant(x[row].ctypes.data, packed[row].ctypes.data, width)
    gate, up = np.split(ggml_dot(ggml.ggml_vec_dot_iq2_xs_q8_K_generic, width, width // 256 * 74,
                                weight, packed) * gate_scale, 2, axis=1)
    np.testing.assert_array_equal(view("gate"), gate)
    np.testing.assert_array_equal(view("up"), up)
    activated = (4 * np.tanh(gate / 4) / (1 + np.exp(-gate))) * (25 * np.tanh(up / 25))
    np.testing.assert_allclose(view("activated"), activated, atol=1e-7, rtol=2e-6)
    expected = ggml_dot(ggml.ggml_vec_dot_nvfp4_q8_0, inner, inner // 64 * 36, down,
                        pack_q8_0(activated)) * down_scale
    peak = np.max(np.abs(view("down") - expected))
    print(f"mixed expert max_abs={peak:.9g}, target={target}, median_ms={np.median(timings)*1000:.3f}")
    np.testing.assert_allclose(view("down"), expected, atol=2e-5, rtol=2e-5)
