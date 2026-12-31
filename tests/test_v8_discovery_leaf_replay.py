"""Verify the portable provider build's own discovery API through generated calls."""
import ctypes
import json
from pathlib import Path

import numpy as np
import pytest

LABELS = {
    "ck_q4_k_q8_k_provider_name": b"q4_k_q8_k_ref",
    "ck_quantize_row_q8_k_provider_name": b"q8_k_quantize_ref",
    "ck_q5_0_q8_0_provider_name": b"q5_0_q8_0_ref",
    "ck_q5_1_q8_1_provider_name": b"q5_1_q8_1_ref",
    "ck_quantize_row_q8_1_provider_name": b"q8_1_quantize_ref",
    "ck_q5_k_provider_name": b"q5_k_q8_k_ref",
    "ck_q6_k_prepared_provider_name": b"q6_k_prepared_unavailable",
    "ck_q6_k_q8_k_provider_name": b"q6_k_q8_k_ref",
    "ck_rmsnorm_provider_name": b"rmsnorm_scalar",
    "ck_swiglu_ggml_provider_name": b"swiglu_ggml_ref",
    "gated_deltanet_impl_name": b"REF",
    "gemm_get_backend": b"Native",
    "gemm_batch_int8_impl_name": b"Scalar",
}


@pytest.mark.parametrize("provider", [
    "ck_flash_attn_choose_tile_k",
    "ck_flash_attn_fast_exp_kind",
    "ck_attention_bf16_pytorch_gqa_available",
    "ck_attention_sparse_bf16_pytorch_gqa_available",
    "ck_muse_attention_compiled",
    "audio_conv1d_checked_avx2_fma_available",
    "audio_conv1d_checked_hardware_fma_available",
    "gated_deltanet_impl_name",
    "gemm_batch_int8_impl_name",
    "amx_available",
    "ck_gemm_bf16_amx_available",
    "ck_nvfp4_uses_avx2",
    "ck_q4_k_q8_k_provider_name",
    "ck_quantize_row_q8_k_provider_name",
    "ck_q4k_packed_vnni_x16_available",
    "ck_q4k_packed_vnni_x8_available",
    "ck_q4k_packed_vnni_x8_compact_order_available",
    "ck_q5_0_q8_0_provider_name",
    "ck_q5_1_q8_1_provider_name",
    "ck_quantize_row_q8_1_provider_name",
    "ck_q5_k_provider_name",
    "ck_q6_k_prepared_provider_name",
    "ck_q6_k_q8_k_provider_name",
    "qk_norm_backward_last_isa",
    "ck_rmsnorm_provider_name",
    "ck_swiglu_ggml_provider_name",
    "gemm_get_backend",
])
def test_discovery_leaf(tmp_path, provider, monkeypatch):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    monkeypatch.delenv("CK_STRICT_PARITY", raising=False)
    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    scalar = spec["call_abi"]["scalar_result"]
    params = []
    call, args = _provider_call("leaf", provider, {"D_h": ("int", 96)}, params)
    call["returns_status"] = False
    typ = {"const char *": "const char **", "int": "int *", "bool": "bool *"}[scalar]
    params.append({"name": "result", "c_type": typ})
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_discovery_leaf", "params": params}, [call],
        provider_warnings="report")
    result = {"const char *": ctypes.c_char_p, "int": ctypes.c_int, "bool": ctypes.c_bool}[scalar]()
    assert run(*args, None) != 0
    assert run(*args, ctypes.byref(result)) == 0
    if name in LABELS:
        assert result.value == LABELS[name]
    elif name.startswith("audio_conv1d"):
        from numpy._core._multiarray_umath import __cpu_features__
        flags = __cpu_features__
        assert result.value == int(flags.get("FMA3", False) and
                                   ("avx2" not in name or flags.get("AVX2", False)))
    elif name == "ck_flash_attn_choose_tile_k":
        for width, tile in [(64, 32), (96, 16), (256, 8)]:
            assert run(width, ctypes.byref(result)) == 0
            assert result.value == tile
    elif name == "ck_attention_bf16_pytorch_gqa_available":
        assert result.value == 1
    else:
        # The portable profile omits ISA-specific providers.
        assert result.value == 0
