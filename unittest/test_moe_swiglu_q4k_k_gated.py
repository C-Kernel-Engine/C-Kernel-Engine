"""Checked gated shared expert with Q8_K down activations."""

import ctypes as C
import struct
from pathlib import Path

import numpy as np
import pytest


LIB = C.CDLL(str(Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"))
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def _weights(rng, blocks, dtype):
    size = 144 if dtype == "q4k" else 210
    payload = bytearray(rng.integers(0, 256, size=blocks * size, dtype=np.uint8))
    for i in range(blocks):
        if dtype == "q4k":
            struct.pack_into("<ee", payload, i * size, 0.001, 0.001)
        else:
            struct.pack_into("<e", payload, (i + 1) * size - 2, 0.001)
    return C.create_string_buffer(bytes(payload), len(payload))


@pytest.mark.parametrize("down_dtype", ["q4k", "q6k"])
def test_gated_shared_expert_down_storage(down_dtype):
    hidden, intermediate = 256, 256
    rng = np.random.default_rng(3182)
    x = rng.normal(0, 0.2, (1, hidden)).astype(np.float32)
    routed = rng.normal(0, 0.2, x.shape).astype(np.float32)
    router = np.zeros_like(x)
    gate = _weights(rng, intermediate, "q4k")
    up = _weights(rng, intermediate, "q4k")
    down = _weights(rng, hidden, down_dtype)
    out = np.full_like(x, 987.0)
    shared = np.empty_like(x)
    requested_bytes = LIB.moe_swiglu_shared_q4k_q8_k_gated_workspace_bytes
    requested_bytes.argtypes, requested_bytes.restype = [C.c_int, C.c_int], C.c_size_t
    size = requested_bytes(hidden, intermediate)
    assert size > 0 and requested_bytes(hidden, 32) == 0
    work = C.create_string_buffer(size)

    pack = LIB.quantize_row_q8_k
    pack.argtypes, pack.restype = [F32, C.c_void_p, C.c_int], None
    packed_x, packed_activation = C.create_string_buffer(292), C.create_string_buffer(292)
    pack(x, packed_x, hidden)
    project = LIB.gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch
    project.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, F32, C.c_int, C.c_int, C.c_int]
    project.restype = None
    g, u, activation = (np.empty((1, intermediate), dtype=np.float32) for _ in range(3))
    project(packed_x, gate, None, g, 1, intermediate, hidden)
    project(packed_x, up, None, u, 1, intermediate, hidden)
    swiglu = LIB.swiglu_forward_ggml_split
    swiglu.argtypes, swiglu.restype = [F32, F32, F32, C.c_int, C.c_int], None
    swiglu(g, u, activation, 1, intermediate)
    pack(activation, packed_activation, intermediate)
    down_op = getattr(LIB, {"q4k": "gemv_q4_k_q8_k", "q6k": "gemv_q6_k_q8_k"}[down_dtype])
    down_op.argtypes = [F32, C.c_void_p, C.c_void_p, C.c_int, C.c_int]
    down_op.restype = None
    down_op(shared, down, packed_activation, hidden, intermediate)
    assert np.isfinite(shared).all() and np.any(shared != 0)

    provider = getattr(LIB, f"moe_swiglu_shared_forward_q4k_{down_dtype}_gated_workspace")
    provider.argtypes = [F32, F32, C.c_void_p, C.c_void_p, C.c_void_p, F32, F32,
                         C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_size_t]
    provider.restype = C.c_int
    assert provider(x, routed, gate, up, down, router, out, 1, hidden, intermediate, work, size - 1) == -1
    np.testing.assert_array_equal(out, np.full_like(x, 987.0))
    assert provider(x, routed, gate, up, down, router, out, 1, hidden, intermediate, work, size) == 0
    np.testing.assert_array_equal(out, routed + np.float32(0.5) * shared)
