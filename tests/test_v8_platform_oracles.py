"""Named provider comparisons whose certification requires specific CPU libraries."""

import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from tests.v8_provider_helpers import engine, invoke, values

ROOT = Path(__file__).resolve().parents[1]


def compare(script, marker, *, library=None):
    env = os.environ.copy()
    if library:
        env["CK_ENGINE_SO"] = str(Path(library).resolve(strict=True))
    result = subprocess.run([sys.executable, str(ROOT / "unittest/bf16" / script)],
                            cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    if "SKIP:" in output:
        pytest.skip(output.strip())
    assert marker in result.stdout, output


def test_vision_mkl(engine):
    library = os.environ.get("CK_COVERAGE_MKL_ENGINE")
    if not library and not hasattr(engine, "mrope_qk_vision_bf16_pytorch_storage"):
        pytest.skip("USE_MKL engine unavailable")
    compare("test_vision_mrope_pytorch_bf16.py", "2/2 exact", library=library)


def test_recurrent_dt():
    compare("test_recurrent_dt_gate_pytorch_fp32.py", "PyTorch recurrent dt gate exact=")


def test_erf_storage():
    if torch.backends.cpu.get_cpu_capability() != "AVX512":
        pytest.skip("AVX-512 unavailable")
    compare("test_gelu_pytorch_erf_sleef_storage_bf16.py", "2/2 exact")


def test_prefill_gqa():
    compare("test_attention_decode_gqa_pytorch_math_bf16.py", "native-GQA decode/prefill parity:")


def test_amx_full_attention(engine):
    if not engine.ck_gemm_bf16_amx_available():
        pytest.skip("AMX-BF16 unavailable")
    q, k, v = [values(2, 16, 72, seed=i) for i in (1, 2, 3)]
    out = torch.full_like(q, torch.nan)
    invoke(engine, "attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage",
           q, k, v, out, 2, 2, 16, 72, 72, 16)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q[None].bfloat16(), k[None].bfloat16(), v[None].bfloat16())
    torch.testing.assert_close(out, expected[0].float(), atol=0, rtol=0)


def test_amx_gemm(engine):
    if not engine.ck_gemm_bf16_amx_available():
        pytest.skip("AMX-BF16 unavailable")
    compare("test_gemm_storage_contract_bf16.py", "amx_16x32x32 max_diff=0 tol=0 [PASS]")
