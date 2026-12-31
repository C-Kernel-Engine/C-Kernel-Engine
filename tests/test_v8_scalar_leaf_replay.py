"""Scalar returns for numeric operations and memory planning."""
import ctypes
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_quantized_leaf_replay import _weights


def _size(name, d):
    def aligned(x):
        return (x + 63) // 64 * 64

    if "_block_size" in name:
        if "prepared" in name:
            return 276 if "q5" in name else 274
        lanes = 16 if "x16" in name else 8 if "x8" in name else 1
        codes = 256 if "u8" in name else 128
        # Two half scales, sixteen bytes of subscales, optional active lane descriptor.
        return lanes * (4 + 16 + codes) + (lanes if lanes > 1 else 0)
    if "scratch_elems" in name:
        if "channelmix" in name:
            return d["dim"] + d["hidden_dim"]
        return d["dim"] * (19 if "block" in name else 7)
    if "router" in name:
        return aligned(4 * d["n_experts"])
    h, i = d["hidden_dim"], d["intermediate_dim"]

    def q8(width, k_block):
        return width // 256 * 292 if k_block else width // 32 * 34

    if "moe_swiglu" in name:
        batch = 4 if "shared_q4k" in name else 1
        up = q8(h, "q4k" in name)
        down = q8(i, "q5k" in name or "q8_k" in name)
        return sum(aligned(batch * n) for n in (up, 4*i, 4*i, down, 4*h))
    tile = 64
    qkv = tile * (4*h + max(q8(h, False), q8(h, True)))
    mlp = tile * (q8(h, False) + 8*i + q8(i, True))
    if name.startswith("mega"):
        t, heads, width = d["tokens"], d["num_heads"], d["aligned_head_dim"]
        if "outproj" in name:
            return aligned(t * heads * q8(width, False)) + 2 * aligned(t*h*4) + mlp
        return 2 * aligned(t * heads * width * 4) + aligned(t*h*4) + qkv
    if "swiglu" in name:
        return mlp if "quant" in name else tile * 2 * 512 * 4
    return qkv if "quant" in name else tile * d["hidden"] * 4


@pytest.mark.parametrize("provider", [
    "ck_attention_pytorch_sdpa_scale_f32",
    "moe_swiglu_expert_q4k_q5k_workspace_bytes",
    "moe_swiglu_expert_q4k_q8_0_workspace_bytes",
    "moe_swiglu_shared_q4k_q8_0_gated_workspace_bytes",
    "moe_swiglu_shared_q4k_q8_k_gated_workspace_bytes",
    "moe_swiglu_shared_q8_0_gated_workspace_bytes",
    "mega_fused_attention_prefill_scratch_size",
    "mega_fused_attention_prefill_q8_0_scratch_size",
    "mega_fused_outproj_mlp_prefill_scratch_size",
    "fused_mlp_swiglu_prefill_w1w2_quant_scratch_size",
    "fused_mlp_swiglu_scratch_size",
    "fused_rmsnorm_qkv_prefill_head_major_quant_scratch_size",
    "fused_rmsnorm_qkv_scratch_size",
    "ck_gemm_nt_f16_simd_lanes",
    "dot_f16",
    "ck_ue4m3_to_fp32",
    "moe_swiglu_nvfp4_workspace_bytes",
    "dot_q4_0",
    "dot_q4_1",
    "dot_q4_k",
    "q4_k_packed_meta_block_size",
    "q4_k_packed_meta_x16_block_size",
    "q4_k_packed_meta_x8_block_size",
    "q4_k_packed_u8_block_size",
    "q4_k_packed_u8_x16_block_size",
    "q4_k_packed_vnni_x16_block_size",
    "q4_k_packed_vnni_x8_block_size",
    "dot_q5_0",
    "dot_q5_1",
    "ck_q5_k_prepared_block_size",
    "ck_q6_k_prepared_block_size",
    "dot_q8_0",
    "ck_rwkv7_channelmix_scratch_elems",
    "ck_rwkv7_time_mix_block_scratch_elems",
    "ck_rwkv7_time_mix_scratch_elems",
    "sigmoid_scalar",
    "argmax_f32",
    "moe_softmax_topk_router_workspace_bytes",
])
def test_scalar_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    scalar = spec["call_abi"]["scalar_result"]
    rng = np.random.default_rng(1859)
    dims = dict(head_dim=96, n_experts=83, dim=61, hidden_dim=512, intermediate_dim=768,
                aligned_embed_dim=512, hidden=95, aligned_intermediate_dim=768,
                intermediate=128, tokens=3, num_heads=4, aligned_head_dim=128)
    bindings = {}
    if scalar == "size_t":
        bindings = {p["name"]: ("int", dims[p["name"]]) for p in spec["call_abi"]["params"]}
        expected = _size(name, dims)
    elif name.startswith("dot_"):
        k = 512
        x = (rng.integers(-64, 64, k) / 256).astype("f4")
        x[::32] = -127 / 256
        if name == "dot_f16":
            dense = rng.normal(size=k).astype("f2")
            weight = dense.view("u2")
        else:
            raw, dense = _weights(rng, name[4:], 2 if name.endswith("_k") else k//32)
            weight = raw.ctypes.data
        key = spec["call_abi"]["params"][0]
        bindings = {key["name"]: (key["cast"], weight), "x": ("const float *", x), "K": ("int", k)}
        expected = dense.ravel().astype("f8") @ x
    elif name == "sigmoid_scalar":
        bindings["x"] = ("float", -1.75)
        expected = 1 / (1 + np.exp(1.75))
    elif name == "ck_attention_pytorch_sdpa_scale_f32":
        bindings["head_dim"] = ("int", dims["head_dim"])
        expected = 1 / np.sqrt(dims["head_dim"])
    elif name == "argmax_f32":
        scores = np.array([-2, 0, 5, 1, 5, -3], dtype="f4")
        bindings.update(scores=("const float *", scores), n=("int", len(scores)))
        expected = np.argmax(scores)
    elif name == "ck_ue4m3_to_fp32":
        bindings["value"] = ("uint8_t", 0)
        expected = 0
    else:
        assert name == "ck_gemm_nt_f16_simd_lanes"
        expected = 1  # Portable replay disables F16C.
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    call["returns_status"] = False
    params.append({"name": "result", "c_type": scalar + " *"})
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_scalar_leaf", "params": params}, [call], provider_warnings="report")
    result = {"float": ctypes.c_float, "size_t": ctypes.c_size_t, "int": ctypes.c_int}[scalar]()
    assert run(*args, None) != 0
    assert run(*args, ctypes.byref(result)) == 0
    if scalar == "float":
        np.testing.assert_allclose(result.value, expected, rtol=1e-5, atol=1e-6)
    else:
        assert result.value == expected
    if name == "ck_ue4m3_to_fp32":
        for value in range(256):
            exponent, mantissa = divmod(value & 127, 8)
            decoded = (8 + mantissa) * 2.0 ** (exponent - 11) if exponent else mantissa / 1024
            assert run(value, ctypes.byref(result)) == 0
            assert result.value == (0 if value & 127 == 127 else decoded)


def test_scalar_replay_rejects_status_and_wrong_output():
    from tests.test_v8_decision_provider_replay import _provider_call
    from codegen_checked_calls_v8 import CheckedCallCodegenError, emit_checked_calls

    root = Path(__file__).resolve().parents[1]
    params = []
    call, _ = _provider_call("leaf", "sigmoid_scalar", {"x": ("float", 1.0)}, params)
    plan = {"mode": "prefill", "operations": [call],
            "entry": {"function": "ck_scalar_leaf", "params": params},
            "runtime_extent_contract": {"version": 1, "runtime_lengths": {}}}
    with pytest.raises(CheckedCallCodegenError, match="typed diagnostic"):
        emit_checked_calls(plan, root, provider_replay=True)
    params.append({"name": "result", "c_type": "int *"})
    with pytest.raises(CheckedCallCodegenError, match="typed diagnostic"):
        emit_checked_calls(plan, root, provider_replay=True)
    params[-1]["c_type"] = "float *"
    with pytest.raises(CheckedCallCodegenError, match="requires checked provider status"):
        emit_checked_calls(plan, root)
    call["returns_status"] = True
    with pytest.raises(CheckedCallCodegenError, match="typed diagnostic"):
        emit_checked_calls(plan, root, provider_replay=True)
