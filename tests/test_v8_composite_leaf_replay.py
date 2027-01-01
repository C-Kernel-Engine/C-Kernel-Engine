"""Checked calls through logical IDs, internal projections and fused providers."""

import ctypes
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_quantized_leaf_replay import _weights
from tests.test_v8_fusion_leaf_replay import _quantized


def _case(name, rng):
    def data(*shape):
        return rng.integers(-8, 9, shape).astype("f4") / 32

    args = dict(eps=1e-5)
    if "deltanet" in name:
        from tests.test_v8_state_leaf_replay import _reference

        result = _reference(name, rng, args, args)
        return args, result
    if name == "dense_embedding_lookup":
        ids = np.array([4, 1, 2], "i4")
        table, decoded = _weights(rng, "q8_0", 5)
        args.update(
            token_ids=ids,
            num_tokens=3,
            vocab_size=5,
            token_emb=table,
            pos_emb=None,
            embed_dim=32,
            aligned_embed_dim=32,
            context_len=3,
            add_pos=0,
        )
        return args, dict(output=decoded.reshape(5, 32)[ids])
    if name == "v_norm":
        x = data(3, 2, 16)
        args.update(input=x, tokens=3, num_kv_heads=2, head_dim=16, rstd_cache=None)
        return args, dict(output=x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + args["eps"]))
    if name.startswith("gemma4"):
        x, inputs = data(3, 256), data(3, 2, 256)
        gamma = data(256)
        args.update(
            hidden=x,
            per_layer_input=inputs,
            inp_gate=np.eye(256, dtype="f4"),
            proj=np.eye(256, dtype="f4"),
            post_norm=gamma,
            out_scale=np.array([0.75], "f4"),
            tokens=3,
            layer=1,
            num_layers=2,
            embed_dim=256,
            per_layer_dim=256,
            segment_lengths=np.array([2, 1], "i4"),
            num_segments=2,
            singleton_tail=1,
        )
        gate = (0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))).astype("f2").astype("f4")
        branch = gate * inputs[:, 1]
        z = branch * gamma / np.sqrt(np.mean(branch**2, axis=1, keepdims=True) + args["eps"])
        return args, dict(hidden=(x + z) * 0.75)
    if name.startswith("hyper"):
        x, weight = data(3, 2, 128), data(2, 128)
        final = "final" in name
        down, a = _weights(rng, "q6_k" if "q6k" in name else "q4_k", 32)
        up, b = _weights(rng, "q5_0", 256)
        inject, w = _weights(rng, "q4_k", 2)
        args.update(
            hyper_input=x,
            norm_weight=weight,
            mix_down_weight=down,
            mix_up_weight=up,
            inject_weight=None if final else inject,
            rows=3,
            streams=2,
            hidden_dim=128,
            dynamic_dim=32,
            emit_injection=int(not final),
            normalized_scratch=np.empty_like(x),
            dynamic_scratch=np.empty((3, 32), "f4"),
            mix_scratch=np.empty_like(x),
        )
        z = x * weight / np.sqrt(np.mean(x * x, axis=2, keepdims=True) + args["eps"])
        q = _quantized(z.reshape(3, 256), 256)
        dynamic = q @ a.reshape(32, 256).T / 2
        hidden = _quantized(dynamic / (1 + np.exp(-dynamic)))
        mix = hidden @ b.reshape(256, 32).T
        result = dict(mixed_output=(z / (1 + np.exp(-mix.reshape(x.shape)))).mean(1))
        if final:
            args["injection_output"] = None
        else:
            result["injection_output"] = 2 / (1 + np.exp(-q @ w.reshape(2, 256).T / 2))
        return args, result
    if "nvfp4" in name:
        from tests.test_v8_lowbit_leaf_replay import _nvfp4

        expert = "expert" in name
        count = 2 if expert else 1
        x = data(3, 64)
        x[:, ::32] = 127 / 128
        args.update(
            hidden=x,
            rows=3,
            hidden_dim=64,
            intermediate_dim=64,
            workspace=np.zeros(65536, "u1"),
            workspace_bytes=65536,
        )
        weights = {}
        for part in ("gate", "up", "down"):
            key = ("expert_" if expert else "shared_") + part
            args[key], dense = _nvfp4(rng, count * 64, 64)
            scales = np.array([0.125, 0.25], "f4")[:count]
            args[key + ("_scales" if expert else "_scale")] = scales
            weights[part] = dense.reshape(count, 64, 64) * scales[:, None, None]
        gate, up, down = (weights[key].transpose(0, 2, 1) for key in ("gate", "up", "down"))
        g = x @ gate
        out = _quantized(g / (1 + np.exp(-g)) * (x @ up)) @ down
        if expert:
            args.update(
                indices=np.tile(np.array([0, 1], "i4"), (3, 1)),
                n_experts=2,
                top_k=2,
                routing_weights=np.tile(np.array([0.25, 0.75], "f4"), (3, 1)),
            )
            return args, dict(output=0.25 * out[0] + 0.75 * out[1])
        route = data(3, 64)
        args.update(routed=route, combination_scale=0.5)
        return args, dict(output=(out[0] + route) * 0.5)
    return _projection(name, rng, data)


def _projection(name, rng, data):
    from tests.test_v8_fusion_leaf_replay import _reference

    args = dict(
        tokens=3,
        aligned_embed_dim=128,
        num_heads=4,
        aligned_head_dim=32,
        num_kv_heads=2,
        kv_stride_tokens=3,
        scratch=np.empty(262144, "f4"),
    )
    if name.startswith("ck_attention"):
        x, w, b = data(4, 3, 32), data(128, 128), data(128)
        args.update(attn_out=x, wo=w, bo=b, wo_dtype=0)
        return args, dict(out=np.einsum("htd,hed->te", x, w.reshape(4, 128, 32)) + b)
    if name.startswith(("ck_qkv", "fused_rms")):
        norm = name.startswith("fused")
        x = data(3, 128)
        if norm:
            x = rng.choice([-1, 1], (3, 128)).astype("f4")
            gamma = data(128)
            gamma[::32] = 127 / 128
            args.update(x=x, gamma=gamma, seq_len=3, eps=1e-5, embed_dim=128, head_dim=32)
            x = x * gamma / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-5)
            x = _quantized(x)
        else:
            args["input"] = x
        result = {}
        for key, h in zip("qkv", (4, 2, 2)):
            w, b = data(h, 32, 128), data(h, 1, 32)
            if norm:
                packed, dense = _weights(rng, "q8_0", h * 32 * 4)
                args["W" + key] = packed
                w = dense.reshape(h, 32, 128)
            else:
                args["w" + key] = w
            args[("B" if norm else "b") + key] = b
            args["w" + key + ("_dt" if norm else "_dtype")] = 9 if norm else 0
            result[key.upper() if norm else key] = x @ w.transpose(0, 2, 1) + b
        return args, result
    if name.endswith("outproj_mlp_prefill"):
        x, residual = data(4, 3, 32), data(3, 128)
        wo, w = _weights(rng, "q5_0", 512)
        bo, gamma = data(128), data(128)
        h = _quantized(x.transpose(1, 0, 2).reshape(3, 128)) @ w.reshape(128, 128).T + bo + residual
        z = h * gamma / np.sqrt(np.mean(h * h, axis=1, keepdims=True) + 1e-5)
        w1, a = _weights(rng, "q5_0", 2048)
        w2, b = _weights(rng, "q6_k", 128)
        b1, b2 = data(512), data(128)
        gate, up = np.split(_quantized(z) @ a.reshape(512, 128).T + b1, 2, axis=1)
        active = _quantized(up * gate / (1 + np.exp(-gate)), 256)
        args.update(
            attn_out=x,
            residual=residual,
            wo=wo,
            bo=bo,
            wo_dt=11,
            ln2_gamma=gamma,
            w1=w1,
            b1=b1,
            w1_dt=11,
            w2=w2,
            b2=b2,
            w2_dt=8,
            embed_dim=128,
            intermediate_dim=256,
            aligned_intermediate_dim=256,
            eps="1e-5f",
        )
        return args, dict(output=h + active @ b.reshape(128, 256).T + b2)
    if name == "mega_fused_attention_decode":
        from tests.test_v8_cache_leaf_replay import _reference as cache_reference

        for key in ("q_output_workspace", "kv_workspace"):
            args[key] = np.zeros(128, "f4")
            args[key + "_bytes"] = args[key].nbytes
        return args, cache_reference(name, rng, args, args)
    args.update(ith=0, nth=1)
    result = _reference(name, rng, args, args, mixed="prefill" in name)
    if "prefill" in name:
        args["eps"] = "1e-5f"
    return args, result


@pytest.mark.parametrize(
    "provider",
    [
        "ck_attention_project_head_major_quant",
        "ck_qkv_project_head_major_quant",
        "dense_embedding_lookup",
        "fused_rmsnorm_qkv_prefill_head_major_quant",
        "gated_deltanet_autoregressive_backward_f32",
        "gemma4_per_layer_embed_forward",
        "hyper_connection_final_mix_q4k_q5_0",
        "hyper_connection_mix_q4k_q5_0_q4k",
        "hyper_connection_mix_q6k_q5_0_q4k",
        "mega_fused_attention_decode",
        "mega_fused_attention_decode_q5_0",
        "mega_fused_attention_prefill",
        "mega_fused_outproj_mlp_prefill",
        "moe_swiglu_expert_forward_nvfp4",
        "moe_swiglu_shared_forward_nvfp4",
        "v_norm",
    ],
)
def test_composite_leaf(tmp_path, provider, monkeypatch):
    phases = ("backward" if "backward" in provider else "decode" if "decode" in provider else "prefill",)
    if provider in ("moe_swiglu_expert_forward_nvfp4", "moe_swiglu_shared_forward_nvfp4"):
        phases = ("prefill", "decode")
    for phase in phases:
        work = tmp_path / phase
        work.mkdir()
        _composite_leaf_phase(work, provider, monkeypatch, phase)


def _composite_leaf_phase(tmp_path, provider, monkeypatch, phase):
    from scripts.check_kernel_source_abi import signature
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay
    from codegen_checked_calls_v8 import _kernel_map

    monkeypatch.setenv("CK_NUM_THREADS", "2")
    monkeypatch.setenv("CK_Q8_0_OUTPROJ", "0")
    spec = _kernel_map(Path(__file__).resolve().parents[1], provider, replay=True)
    impl = spec["impl"]
    args, expected = _case(provider, np.random.default_rng(1931))
    for key, ref in expected.items():
        args.setdefault(key, np.full(ref.shape, np.nan, "f4"))
    inputs, params = {}, []
    for arg in signature(impl["function"], impl["c_declaration"])[1]:
        key, typ = arg["name"], arg["type"]
        value = args[key]
        if isinstance(value, np.ndarray) and "*" in typ:
            value = (
                value.ctypes.data
                if "void" in typ
                else value.ctypes.data_as(ctypes.POINTER(ctypes.c_int if "int" in typ else ctypes.c_float))
            )
        inputs[key] = typ, value
    call, values = _provider_call("composite", spec["_source_file"][:-5], inputs, params)
    call["call_abi"]["kernel_id"] = provider
    *_, run = compile_checked_provider_replay(
        tmp_path,
        {"function": "ck_composite_replay", "params": params},
        [call],
        mode=phase,
        provider_warnings="report",
        target_isa="avx2_fma_f16c",
    )
    assert run(*values) == 0
    for key, ref in expected.items():
        np.testing.assert_allclose(args[key], ref, atol=2e-6, rtol=1e-5, err_msg=key)
