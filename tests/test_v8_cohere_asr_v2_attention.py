from __future__ import annotations

import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "version/v8/kernel_maps/attention_forward_cross_head_major_gqa_sdpa_bf16_storage_workspace.json"
EAGER_MAP = ROOT / "version/v8/kernel_maps/attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace.json"
CIRCUIT = ROOT / "version/v8/circuits/cohere_asr_v2.json"
FUNCTION = "attention_forward_cross_head_major_gqa_sdpa_bf16_storage_workspace"
FLOAT_P = ctypes.POINTER(ctypes.c_float)


def bf16_values(values: np.ndarray) -> np.ndarray:
    return torch.from_numpy(values).to(torch.bfloat16).float().numpy()


@pytest.fixture(scope="module")
def kernel():
    with tempfile.TemporaryDirectory(prefix="cke-cohere-asr-v2-attention-") as directory:
        library_path = Path(directory) / "libattention.so"
        subprocess.run(
            [
                "gcc", "-std=gnu11", "-O2", "-shared", "-fPIC", "-mavx2", "-mfma", "-mf16c",
                "-I", str(ROOT / "include"),
                str(ROOT / "src/kernels/attention_kernels.c"),
                str(ROOT / "src/kernels/attention_kernels_sliding.c"),
                str(ROOT / "src/kernels/attention_flash_true.c"),
                str(ROOT / "src/kernels/softmax_kernels.c"),
                str(ROOT / "src/ckernel_strict.c"),
                str(ROOT / "src/ck_threadpool.c"),
                "-lm", "-lpthread", "-o", str(library_path),
            ],
            check=True,
        )
        library = ctypes.CDLL(str(library_path))
        function = getattr(library, FUNCTION)
        function.argtypes = [
            FLOAT_P, FLOAT_P, FLOAT_P, FLOAT_P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            FLOAT_P, ctypes.c_size_t, FLOAT_P, ctypes.c_size_t,
        ]
        function.restype = ctypes.c_int
        yield function


@pytest.mark.parametrize(
    ("heads", "kv_heads", "q_tokens", "kv_tokens", "dim", "aligned"),
    [(8, 8, 3, 11, 96, 96), (8, 8, 1, 19, 128, 128), (8, 8, 4, 7, 160, 160), (8, 4, 2, 13, 128, 128)],
)
def test_cross_attention_supports_independent_extents(
    kernel, heads, kv_heads, q_tokens, kv_tokens, dim, aligned
):
    rng = np.random.default_rng(20261210 + dim + q_tokens)
    q = bf16_values(rng.standard_normal((heads, q_tokens, aligned), dtype=np.float32))
    k = bf16_values(rng.standard_normal((kv_heads, kv_tokens, aligned), dtype=np.float32))
    v = bf16_values(rng.standard_normal((kv_heads, kv_tokens, aligned), dtype=np.float32))
    actual = np.full_like(q, np.nan)
    v_transpose = np.empty((dim, kv_tokens), dtype=np.float32)
    tiles = np.empty(1024, dtype=np.float32)

    status = kernel(
        q.ctypes.data_as(FLOAT_P), k.ctypes.data_as(FLOAT_P), v.ctypes.data_as(FLOAT_P),
        actual.ctypes.data_as(FLOAT_P), heads, kv_heads, q_tokens, kv_tokens,
        dim, aligned, kv_tokens, v_transpose.ctypes.data_as(FLOAT_P), v_transpose.nbytes,
        tiles.ctypes.data_as(FLOAT_P), tiles.nbytes,
    )
    assert status == 1

    tq = torch.from_numpy(q).to(torch.bfloat16).unsqueeze(0)
    tk = torch.from_numpy(k).to(torch.bfloat16).unsqueeze(0)
    tv = torch.from_numpy(v).to(torch.bfloat16).unsqueeze(0)
    if heads != kv_heads:
        repeats = heads // kv_heads
        tk = tk.repeat_interleave(repeats, dim=1)
        tv = tv.repeat_interleave(repeats, dim=1)
    expected = torch.nn.functional.scaled_dot_product_attention(tq, tk, tv)[0].float().numpy()
    diff = np.abs(actual - expected)
    assert np.isfinite(actual).all()
    assert float(diff.max(initial=0.0)) <= 0.03125
    assert float(np.sqrt(np.mean(diff * diff))) <= 0.006


def test_cross_attention_rejects_undersized_workspace(kernel):
    values = np.zeros((1, 2, 8), dtype=np.float32)
    workspace = np.zeros(16, dtype=np.float32)
    assert kernel(
        values.ctypes.data_as(FLOAT_P), values.ctypes.data_as(FLOAT_P),
        values.ctypes.data_as(FLOAT_P), values.ctypes.data_as(FLOAT_P),
        1, 1, 2, 2, 8, 8, 2,
        workspace.ctypes.data_as(FLOAT_P), 4,
        workspace.ctypes.data_as(FLOAT_P), 4,
    ) == 0


def test_cross_attention_map_declares_workspace_and_no_allocation_helper():
    kernel_map = json.loads(MAP.read_text(encoding="utf-8"))
    assert kernel_map["impl"]["function"] == FUNCTION
    assert {item["name"] for item in kernel_map["scratch"]} == {
        "v_transpose", "score_probability_tiles"
    }
    source = (ROOT / "src/kernels/attention_kernels.c").read_text(encoding="utf-8")
    start = source.index(f"int {FUNCTION}(")
    body = source[start:source.index("\n}\n", start) + 3]
    assert "malloc(" not in body
    assert "calloc(" not in body
    assert "realloc(" not in body
    assert "free(" not in body


def test_cohere_circuit_selects_governed_pytorch_eager_attention_provider():
    circuit = json.loads(CIRCUIT.read_text(encoding="utf-8"))
    kernel_map = json.loads(EAGER_MAP.read_text(encoding="utf-8"))
    function = kernel_map["impl"]["function"]

    assert circuit["kernels"]["full_attention"] == kernel_map["id"]
    assert function == (
        "attention_forward_cross_head_major_gqa_pytorch_eager_"
        "bf16_storage_workspace"
    )
    scratch = kernel_map["scratch"]
    assert len(scratch) == 1
    assert scratch[0]["name"] == "workspace"
    assert scratch[0]["size_resolution"] == "required"
    assert kernel_map["impl"]["variants"][0]["requires"] == [
        "avx512f", "avx512_bf16"
    ]
    assert "oneDNN primitive construction may allocate internally" in (
        kernel_map["constraints"]["notes"]
    )

    source = (ROOT / "src/kernels/attention_kernels.c").read_text(
        encoding="utf-8"
    )
    start = source.index(f"int {function}(")
    body = source[start:source.index("\n}\n", start) + 3]
    for allocator in ("malloc(", "calloc(", "realloc(", "free("):
        assert allocator not in body
