"""Packed IQ2_XS math, generated staging, and the released Inkling expert."""

import ctypes as ct
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
    GGML_TYPE_NVFP4, GGML_TYPE_Q3_K, GGUFError, ggml_row_bytes,
)
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


KIND = "linear_rows_checked_no_bias"
PROVIDER = "linear_rows_iq2_xs_q8_k_checked_f32"
BLOCK = np.dtype([("scale", "<f2"), ("codes", "<u2", 32), ("subscales", "u1", 8)])


def build(folder, shape, weight, isa="portable"):
    rows, width, channels = shape
    graph = projection_graph(*shape)
    graph.update(name="iq2_xs_projection")
    graph["native_entry"]["function"] = "ck_iq2_xs_projection"
    node = graph["block_types"]["block"]["body"]["ops"][0]
    node.update(op=KIND, kernel=PROVIDER,
                operation_interface="linear.row_major.checked.iq2_xs_q8_k_internal.v1")
    work = rows * (channels + width // 256 * 73)
    node["params"] = dict(M=rows, K=width, N=channels, W=work, call_constants=dict(
        rows=rows, width=width, channels=channels, work_elements=work,
        weight_bytes=weight.nbytes, input_elements=rows * width, output_elements=rows * channels,
    ))
    folder.mkdir()
    return compile_checked_weight_graph(
        folder, graph, {"projection.weight": weight.view(np.uint8).reshape(-1)},
        {"projection.weight": ([channels, width], "IQ2_XS")},
        source_config=dict(num_layers=1, embed_dim=width, num_heads=1, num_kv_heads=1,
                           head_dim=width, intermediate_size=channels, context_length=rows,
                           max_seq_len=rows, activation_buffer_dtypes={"input": "fp32", "output": "fp32"}),
        target_isa=isa, extra_exports=("ck_set_num_threads", "quantize_row_q8_k_ref"),
    )


@pytest.mark.parametrize("kind,width,packed", [
    (GGML_TYPE_Q3_K, 256, 110), (GGML_TYPE_IQ2_XXS, 256, 66), (GGML_TYPE_IQ2_XS, 256, 74),
    (GGML_TYPE_IQ2_S, 256, 82), (GGML_TYPE_IQ3_XXS, 256, 98), (GGML_TYPE_IQ3_S, 256, 110),
    (GGML_TYPE_NVFP4, 64, 36),
])
def test_low_bit_gguf_row_geometry(kind, width, packed):
    assert ggml_row_bytes(kind, width * 3) == packed * 3
    for invalid in (0, width - 1, width + 1):
        with pytest.raises(GGUFError, match="positive multiple"):
            ggml_row_bytes(kind, invalid)


def test_generated_iq2_xs_projection_matches_independent_sign_and_scale_fixture(tmp_path):
    shape = (2, 512, 3)
    rng = np.random.default_rng(197)
    weights = np.zeros((3, 2), dtype=BLOCK)
    weights["scale"] = [[0.125, -0.25], [0.25, 0.0625], [0, 0.125]]
    indices = rng.integers(0, 2, (3, 2, 32), dtype=np.uint16)
    signs = rng.integers(0, 128, indices.shape, dtype=np.uint16)
    weights["codes"] = indices | (signs << 9)
    weights["subscales"] = rng.integers(0, 256, (3, 2, 8), dtype=np.uint8)
    x = rng.integers(-111, 112, shape[:2]).astype(np.float32)
    x[:, ::256] = 127
    magnitudes = np.full((3, 2, 32, 8), 8)
    magnitudes[..., 0] = np.where(indices == 1, 43, 8)
    signs = np.array([[-1 if (int(s) >> j) & 1 else 1 for j in range(7)]
                      + [(-1) ** int(s).bit_count()] for s in signs.flatten()]).reshape(magnitudes.shape)
    scales = np.stack((weights["subscales"] & 15, weights["subscales"] >> 4), axis=-1)
    scales = np.repeat(1 + 2 * scales.reshape(3, 2, 16), 2, axis=-1)
    dense = weights["scale"][..., None, None].astype(np.float64) * scales[..., None] * signs * magnitudes / 8
    expected = (x @ dense.reshape(3, 512).T).astype(np.float32)
    for isa in ("portable", "avx2_fma"):
        try:
            checked_target_flags(isa)
        except ValueError:
            continue
        run, arena, view, lib = build(tmp_path / isa, shape, weights, isa)
        lib.ck_set_num_threads(1)
        view("input")[:] = x
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(view("output"), expected)
        view("input")[1, -1] = np.nan
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("output"), expected)


def test_released_iq2_xs_projection_matches_ggml_on_identical_q8_k(tmp_path):
    asset = os.environ.get("CK_INKLING_IQ2_XS_EXPERT")
    library = os.environ.get("CK_LLAMA_GGML_CPU_LIB")
    if not (asset and library):
        pytest.skip("released IQ2_XS range and GGML CPU oracle not configured")
    data = Path(asset).read_bytes()
    assert hashlib.sha256(data).hexdigest() == "b3f5e6639cb4779942b0a4ac21babbfafadf64e7f8095008424ff9f53c5fc41e"
    rows, width, channels = 4, 2304, 2304
    weight = np.frombuffer(data, dtype=np.uint8).copy()
    x = np.random.default_rng(881).normal(0, 0.25, size=(rows, width)).astype(np.float32)
    ggml = ct.CDLL(library)
    ggml.ggml_cpu_init.argtypes = []
    ggml.ggml_cpu_init.restype = None
    ggml.ggml_cpu_init()
    ref = ggml.ggml_vec_dot_iq2_xs_q8_K_generic
    ref.argtypes = [ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                    ct.c_void_p, ct.c_size_t, ct.c_int]
    ref.restype = None
    expected = np.zeros((rows, channels), np.float32)
    native = {}
    for isa in ("portable", "avx2_fma"):
        try:
            checked_target_flags(isa)
        except ValueError:
            continue
        run, arena, view, lib = build(tmp_path / isa, (rows, width, channels), weight, isa)
        lib.ck_set_num_threads(1)
        view("input")[:] = x
        assert run(arena, len(arena)) == 0
        timings = []
        for _ in range(5):
            start = perf_counter()
            assert run(arena, len(arena)) == 0
            timings.append(perf_counter() - start)
        native[isa] = view("output").copy()
        print(f"{isa}: {np.median(timings)*1000:.3f} ms")
        if isa == "portable":
            quant = lib.quantize_row_q8_k_ref
            quant.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
            quant.restype = None
            for row in range(rows):
                packed = np.empty(width // 256 * 292, dtype=np.uint8)
                quant(x[row].ctypes.data, packed.ctypes.data, width)
                for channel in range(channels):
                    ref(width, expected.ctypes.data + 4 * (row * channels + channel), 0,
                        weight.ctypes.data + channel * (width // 256) * BLOCK.itemsize, 0,
                        packed.ctypes.data, 0, 1)
    for isa, output in native.items():
        print(f"{isa}: max_abs_vs_ggml={np.max(np.abs(output - expected)):.9g}")
        np.testing.assert_allclose(output, expected, rtol=2e-6, atol=2e-6)
        np.testing.assert_array_equal(output, native["portable"])
