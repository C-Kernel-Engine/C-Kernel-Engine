"""Run the checked FP32-stream projection with actual BF16 weight storage."""

import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def compile_projection(tmp_path, rows, weight, *, isa="portable"):
    channels, width = weight.shape
    graph = projection_graph(rows, width, channels)
    op = graph["block_types"]["block"]["body"]["ops"][0]
    op.update(op="linear_rows_checked_no_bias", kernel="linear_rows_bf16_rne_checked_f32")
    op["params"].update(W=rows * channels, call_constants={
        "rows": rows, "width": width, "channels": channels,
        "input_elements": rows * width, "weight_bytes": weight.nbytes,
        "output_elements": rows * channels, "work_elements": rows * channels,
    })
    config = {"model": "bf16_projection", "arch": "bounded_graph", "num_layers": 1,
              "embed_dim": width, "num_heads": 1, "num_kv_heads": 1, "head_dim": width,
              "intermediate_size": width, "context_length": rows, "max_seq_len": rows,
              "vocab_size": channels}
    return compile_checked_weight_graph(
        tmp_path, graph, {"projection.weight": weight}, {"projection.weight": ([channels, width], "BF16")},
        source_config=config, target_isa=isa,
    )


def test_generated_bf16_midpoints_and_failed_row_is_atomic(tmp_path):
    weight = np.array([[1, 0, 0, 0, 0], [0, -1, 0, 0, 0], [0, 0, 1, 2, -1]], dtype=np.float32)
    bits = (weight.view(np.uint32) >> 16).astype(np.uint16)
    fn, arena, view, _ = compile_projection(tmp_path, 2, bits)
    x = view("input")
    x[:] = [[1.00390625, 1.01171875, 0.25, 1.25, -0.5],
            [-1.00390625, -1.01171875, 0, 0.5, 0.5]]
    assert fn(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), [[1, -1.015625, 3.25], [-1, 1.015625, 0.5]])
    view("output")[:] = 77
    x[1, 3] = np.finfo(np.float32).max
    assert fn(arena, len(arena)) != 0
    assert np.all(view("output") == 77)


@pytest.mark.parametrize("isa", ["portable", "avx2_fma"])
def test_released_sink_projection_with_ggml_bf16_runtime(tmp_path, isa):
    artifact = os.environ.get("CK_INKLING_BF16_SINK")
    ggml = os.environ.get("CK_INKLING_BF16_GGML_LIBDIR")
    if not artifact or not ggml:
        pytest.skip("configure the released sink slice and llama.cpp b12962 Haswell libraries")
    if not {"avx2", "fma"} <= set(Path("/proc/cpuinfo").read_text().split()):
        pytest.skip("the configured oracle requires Haswell SIMD")
    width, channels, rows = 2304, 24, 3
    data = Path(artifact).read_bytes()
    assert hashlib.sha256(data).hexdigest() == "57f796b1a9158a18e7f791993e15da0cf84dc5497c82cfdd357715b8e8e6170b"
    weight = np.frombuffer(data, dtype="<u2").reshape(channels, width)
    fn, arena, view, _ = compile_projection(tmp_path, rows, weight, isa=isa)
    x = np.random.default_rng(8078).normal(size=(rows, width)).astype(np.float32)
    view("input")[:] = x
    assert fn(arena, len(arena)) == 0

    bf16 = np.empty(x.shape, dtype=np.uint16)
    base = ctypes.CDLL(str(Path(ggml) / "libggml-base.so"))
    cpu = ctypes.CDLL(str(Path(ggml) / "libggml-cpu-haswell.so"))
    cpu.ggml_cpu_init()
    pack = base.ggml_fp32_to_bf16_row
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    pack.argtypes = [ptr, ptr, ctypes.c_int64]
    pack.restype = None
    pack(x.ctypes.data, bf16.ctypes.data, x.size)
    dot = cpu.ggml_vec_dot_bf16
    dot.argtypes = [ctypes.c_int, ptr, size, ptr, size, ptr, size, ctypes.c_int]
    dot.restype = None
    expected = np.empty((rows, channels), dtype=np.float32)
    for row in range(rows):
        for col in range(channels):
            dot(width, expected[row].ctypes.data + col * 4, 0,
                weight[col].ctypes.data, 0, bf16[row].ctypes.data, 0, 1)

    def to_float(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32)

    ordered = np.zeros((rows, channels), dtype=np.float32)
    x_round, weights = to_float(bf16), to_float(weight)
    for k in range(width):
        ordered += x_round[:, k, None] * weights[None, :, k]
    actual = view("output")
    np.testing.assert_array_equal(actual, ordered)
    print(f"{isa}: GGML max abs {np.max(np.abs(actual - expected)):.9g}")
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
