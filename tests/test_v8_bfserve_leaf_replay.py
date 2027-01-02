"""Check BF16 boundaries using exactly representable inputs and NumPy math."""
import json

import numpy as np
import pytest


def _bits(x):
    bits = np.asarray(x, dtype="<f4").view("<u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype("<u2")


def _bf(x):
    return (_bits(x).astype("<u4") << 16).view("<f4")


def _case(name):
    rng = np.random.default_rng(971)

    def values(*shape):
        return rng.integers(-4, 5, shape).astype("f4") / 16

    if name.startswith("linear_rows"):
        x, w = values(2,16), values(64,16)
        packed = _bits(w).reshape(64,8,2).transpose(1,0,2).copy()
        return dict(input=_bits(x),input_elements=x.size,weight=packed,weight_elements=w.size,
            output_elements=128,staged_elements=128,rows=2,input_width=16,output_width=64,pair_chunk=4), dict(output=_bits(x@w.T),staged=_bits(x@w.T))
    if name.startswith("recurrent_dt_gate"):
        bias, a = values(48), values(48)
        x = np.tile(-bias,(7,1))
        return dict(alpha=x,dt_bias=bias,a=a,rows=7,num_heads=48,state_dim=1), dict(gate=np.logaddexp(0,x+bias)*a)
    if name.startswith("qsa_attention"):
        q,k,v = values(1,2,128),values(4,128),values(4,128)
        return dict(query=q,key_cache=_bits(k),value_cache=_bits(v),selected_indices=np.array([2],"f4"),
            score_scratch=np.zeros(65536,"u1"),rows=1,query_heads=2,kv_heads=1,head_dim=128,
            selection_width=1,context_length=4,position=3), dict(output=np.tile(v[2],(2,1)))
    if name.startswith("mrope_qk_vision"):
        q,k = values(1,4,72),values(1,4,72)
        positions = np.array([[0,0,1,1],[0,1,0,1]],'i4')
        theta = positions.T[:,:,None]*10000.**(-np.arange(18)/18)
        phase = np.tile(theta.reshape(4,36),2)
        def rotate(x):
            rotated = np.concatenate((-x[...,36:],x[...,:36]),axis=-1)
            return _bf(x*np.cos(phase)+rotated*np.sin(phase))
        return dict(q=q,k=k,positions=positions,num_heads=1,num_kv_heads=1,num_tokens=4,
            head_dim=72,aligned_head_dim=72,n_dims=72,section_0=18,section_1=18,section_2=0,
            section_3=0,n_ctx_orig=32768,freq_base=10000.,freq_scale=1.,ext_factor=0.,
            attn_factor=1.,beta_fast=32.,beta_slow=1.),dict(q=rotate(q),k=rotate(k))
    if name.startswith(("gemm", "ck_gemm", "patch")):
        m, n, k = 16, 32, 64
        a, b, bias = values(m, k), values(n, k), values(n)
        product = a @ b.T
        if name.startswith("patch"):
            return dict(input=a, weights=_bits(b), bias=bias, batch=m, out_channels=n,
                        in_channels=2, temporal=2, patch_h=4, patch_w=4), dict(output=_bf(product+bias))
        if name.startswith("ck_gemm"):
            return dict(A=_bits(a), B=_bits(b), M=m, N=n, K=k, accumulate=0), dict(C=product)
        return dict(A=a, B=_bits(b), bias=bias, M=m, N=n, K=k), dict(C=_bf(product+bias))
    if name.startswith("audio_conv"):
        one = "1d" in name
        h = 1 if one else 5
        kh = 1 if one else 3
        x, w, bias = values(4, h, 7), values(8, 4, kh, 3), values(8)
        dims = dict(input_channels=4, output_channels=8, groups=1)
        if one:
            dims.update(input_frames=7, output_frames=4, kernel_size=3, stride=2, padding=1)
        else:
            dims.update(input_height=h, input_width=7, output_height=3, output_width=4,
                        kernel_height=kh, kernel_width=3, stride_height=2, stride_width=2,
                        padding_height=1, padding_width=1)
        padded = np.pad(x, ((0, 0), (kh//2, kh//2), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, 3), axis=(1, 2))
        out = np.einsum("chwij,ocij->ohw", windows[:, ::2, ::2], w)
        return dict(input=x, weights=_bits(w), bias=bias, **dims), dict(output=_bf(out + bias[:, None, None]))
    if name == "gelu_pytorch_erf_sleef_bf16_storage":
        import math
        x = values(128)
        y = _bf(.5*x*(1+np.vectorize(math.erf)(x/np.sqrt(2))))
        return dict(data=x, n=x.size), dict(data=y)
    if name.startswith("attention_forward_causal_head_major_gqa_prefill_full_bf16cache"):
        q = values(2, 16, 64)
        k = _bits(values(1, 16, 64))
        v = np.tile(values(1, 1, 64), (1, 16, 1))
        return dict(q=q,k_cache=k,v_cache=_bits(v),num_heads=2,num_kv_heads=1,
                    q_tokens=16,past_tokens=0,cache_capacity=16,head_dim=64,
                    aligned_head_dim=64,reduction=4), dict(output=np.tile(v,(2,1,1)))
    if name.startswith("attention_forward_full_head_major_gqa_pytorch_cpu_flash"):
        q = values(1,16,72)
        k = np.tile(values(1,1,72),(1,16,1))
        v = values(1,16,72)
        # Equal key rows force exactly representable 1/16 softmax weights.
        return dict(q=q,k=k,v=v,num_heads=1,num_kv_heads=1,num_tokens=16,
                    head_dim=72,aligned_head_dim=72,kv_stride_tokens=16), dict(output=_bf(np.broadcast_to(v.mean(1),v.shape)))
    if name.startswith("attention"):
        q, k, v = values(4, 5, 16), values(2, 5, 16), values(2, 5, 16)
        scores = _bf(q @ k.repeat(2, axis=0).transpose(0, 2, 1)) / 4
        p = np.tril(np.exp(scores))
        out = _bf(_bf(p / p.sum(-1, keepdims=True)) @ v.repeat(2, axis=0))
        return dict(q=q, k=k, v=v, num_heads=4, num_kv_heads=2, tokens=5,
                    head_dim=16, aligned_head_dim=16), dict(output=out)
    if name.startswith("audio_transformer"):
        # Position zero, one self token and one encoder token. Attention has
        # probability one, so both residual contributions and caches are exact.
        x = rng.choice([-1, 1], (1, 32)).astype("f4")
        enc = rng.choice([-1, 1], (1, 32)).astype("f4")
        given = dict(input=x, encoder=enc, tokens=1, encoder_frames=1, hidden_size=32,
                     intermediate_size=32, heads=1, kv_heads=1, head_dim=32,
                     rms_norm_epsilon=1e-6, rope_theta=10000., position_offset=0, self_capacity=1)
        for layer in ("self", "cross", "ffn"):
            given[layer+"_norm_weight"] = _bits(np.ones(32))
        for layer in ("self", "cross"):
            for key in ("q", "k", "v", "out"):
                given[f"{layer}_{key}_weight"] = _bits(np.eye(32))
            for key in ("q", "k"):
                given[f"{layer}_{key}_norm_weight"] = _bits(np.ones(32))
        for key in ("gate", "up", "down"):
            given[f"ffn_{key}_weight"] = _bits(np.eye(32) * (key != "gate"))
        return given, dict(output=2*x + enc, self_key=x, self_value=x, cross_key=enc, cross_value=enc)
    x = values(4, 32)
    given = dict(hidden=x, rows=4, hidden_dim=32, intermediate_dim=32)
    shared = name.startswith("farskip")
    prefix = "shared" if shared else "expert"
    projections = []
    for key in ("gate", "up", "down"):
        w = values(1 if shared else 2, 32, 32)
        given[prefix+"_"+key] = _bits(w)
        projections.append(w)
    gate, up, down = projections
    g = _bf(x @ gate.transpose(0, 2, 1))
    u = _bf(x @ up.transpose(0, 2, 1))
    act = _bf(_bf(g / (1 + np.exp(-g))) * u)
    out = _bf(act @ down.transpose(0, 2, 1))
    if shared:
        residual, routed = values(4, 32), values(4, 32)
        given.update(post_attn_residual=residual, routed=routed)
        return given, dict(main_output=_bf(residual + _bf(out[0]+routed)),
                           routed_free_output=_bf(residual + out[0]))
    given.update(n_experts=2, top_k=2, indices=np.tile(np.array([0, 1], "i4"), (4, 1)),
                 routing_weights=np.tile(np.array([.25, .75], "f4"), (4, 1)))
    return given, dict(output=_bf(_bf(out[0]*.25) + _bf(out[1]*.75)))


@pytest.mark.parametrize("provider", [
    "attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage",
    "attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage_token_output",
    "attention_forward_causal_head_major_gqa_prefill_full_bf16cache_pytorch_contract",
    "linear_rows_bf16_interleaved64_checked",
    "mrope_qk_vision_bf16_pytorch_storage",
    "qsa_attention_bf16",
    "recurrent_dt_gate_forward_pytorch_fp32",
    "gelu_pytorch_erf_sleef_bf16_storage",
    "attention_forward_causal_head_major_gqa_pytorch_eager_bf16_storage_workspace",
    "farskip_swiglu_shared_combine_pytorch_onednn_3_12_bf16_storage_workspace",
    "moe_swiglu_expert_forward_pytorch_onednn_3_12_bf16_storage_workspace",
    "audio_conv1d_channel_major_pytorch_onednn_3_12_bf16_storage_workspace",
    "audio_conv2d_nchw_pytorch_onednn_3_12_bf16_storage_workspace",
    "audio_transformer_decoder_block_pytorch_bf16_storage_cached_workspace",
    "ck_gemm_bf16_fp32out_amx_raw",
    "gemm_nt_bf16_amx_bf16_storage_native",
    "gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_native",
    "patch_projection_bf16_pytorch_onednn_conv3d_storage",
])
def test_bfserve_leaf(tmp_path, provider):
    _run_leaf(tmp_path, provider, *_case(provider))


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("selector", [4, 11], ids=["math", "flash"])
def test_bf16_cache_selector(tmp_path, phase, selector):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    # Exercise paired 16-lane accumulators. Force the reference backend so
    # a fallback to math SDPA cannot certify a flash selector.
    tokens = 64
    rng = np.random.default_rng(47)
    q, k, v = [rng.integers(-8, 9, (heads, tokens, 64)).astype("f4") / 16
               for heads in (4, 2, 2)]
    tensors = [torch.from_numpy(x).bfloat16().unsqueeze(0) for x in
               (q if phase == "prefill" else q[:, -1:], k.repeat(2, 0), v.repeat(2, 0))]

    def reference(backend):
        with sdpa_kernel(backend):
            result = torch.nn.functional.scaled_dot_product_attention(
                *tensors, is_causal=phase == "prefill")
        return result[0].float().numpy()

    math = reference(SDPBackend.MATH)
    flash = reference(SDPBackend.FLASH_ATTENTION)
    assert np.any(math[:, -1] != flash[:, -1])
    ref = {4: math, 11: flash}[selector]
    given = dict(k_cache=_bits(k), v_cache=_bits(v), num_heads=4, num_kv_heads=2,
                 cache_capacity=tokens, head_dim=64, aligned_head_dim=64, reduction=selector)
    if phase == "decode":
        provider = "attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract"
        given.update(q_token=q[:, -1], kv_tokens=tokens)
        expected = dict(out_token=ref[:, -1])
    else:
        provider = "attention_forward_causal_head_major_gqa_prefill_full_bf16cache_pytorch_contract"
        given.update(q=q, q_tokens=tokens, past_tokens=0)
        expected = dict(output=ref)
    _run_leaf(tmp_path, provider, given, expected, phase)


def _run_leaf(tmp_path, provider, given, expected, mode="prefill"):
    from tests.test_v8_decision_provider_replay import MAPS, _provider_call
    from tests.cross_provider_replay_v8 import replay_cross

    spec = json.loads((MAPS / (provider + ".json")).read_text())
    from scripts.check_kernel_source_abi import signature
    impl = spec["impl"]
    exact_types = {p["name"]: p["type"] for p in signature(impl["function"], impl["c_declaration"])[1]}
    given.update(workspace=np.zeros(65536, "u1"), workspace_bytes=65536)
    inputs, outputs, params = {}, [], []
    for arg in spec["call_abi"]["params"]:
        key = arg["name"]
        typ = arg.get("cast", "size_t" if key == "workspace_bytes" else
                      "float" if key in ("rms_norm_epsilon", "rope_theta") else "int")
        if impl.get("replay_target") == "sapphirerapids" or "reduction" in given:
            typ = exact_types[key]
        if key in expected:
            outputs.append(expected[key])
            value = given.get(key, np.full_like(expected[key], -99 if expected[key].dtype.kind == "f" else 0xffff)).tobytes()
        else:
            value = given[key].tobytes() if "*" in typ else given[key]
            if key in ("workspace","score_scratch"):
                outputs.append(None)
        inputs[key] = typ, value
    call, args = _provider_call("bf", provider, inputs, params)
    if impl["c_declaration"].startswith(("ck_attention_status_t ", "int ")):
        call["returns_status"]=True
    scalar = spec["call_abi"].get("scalar_result")
    if scalar:
        call["returns_status"] = False
        params.append(dict(name="result", c_type="int *"))
        args.append(bytes(4))
    data = replay_cross(tmp_path, dict(function="ck_bf_leaf", params=params), call,
                        {p["name"]: a for p, a in zip(params, args)}, "sapphirerapids", mode=mode)
    for ref in outputs:
        if ref is None:
            data = data[65536:]
            continue
        got = np.frombuffer(data, ref.dtype, count=ref.size)
        np.testing.assert_array_equal(got, ref.ravel())
        data = data[got.nbytes:]
    assert data == ((1).to_bytes(4, "little") if scalar else b"")


def _dispatch_case(name, params):
    rng = np.random.default_rng(358)
    x = rng.choice([-1, 1], (2, 32)).astype("f4")
    identity = _bits(np.eye(32))
    if name.startswith("attention"):
        q = rng.integers(-4, 5, (4, 5, 16)).astype("f4") / 16
        k, v = rng.integers(-4, 5, (2, 2, 5, 16)).astype("f4") / 16
        start = 4 if "decode" in name else 2 if "append" in name else 0
        window = 3 if "sliding" in name else 0
        scores = _bf(q[:, start:] @ k.repeat(2, axis=0).transpose(0, 2, 1)) / 4
        p = np.exp(scores)
        if "cross" not in name:
            p = np.tril(p, start)
            if window:
                p = np.triu(p, start-window+1)
        out = _bf(_bf(p / p.sum(-1, keepdims=True)) @ v.repeat(2, axis=0))
        given = dict(q=q[:, start:], k=k, v=v, k_new=k[:, start:], v_new=v[:, start:],
                     q_token=q[:, -1], k_cache=k, v_cache=v, num_heads=4, num_kv_heads=2,
                     kv_stride_tokens=5, cache_capacity=5, num_tokens=5, q_tokens=5, kv_tokens=5,
                     query_tokens=5-start, past_tokens=start, head_dim=16, aligned_head_dim=16,
                     sliding_window=window)
        return given, {"out_token" if "decode" in name else "output": out}
    if "finalize" in name:
        return dict(input=x, norm_weight=_bits(np.ones(32)), projection_weight=identity,
                    frames=2, hidden_size=32, output_size=32, rms_norm_epsilon=1e-6), dict(output=x)
    if "fastconformer_block" in name:
        # Zero projections isolate the residual path through all four sublayers.
        given = dict(input=x, frames=2, hidden_size=32, intermediate_size=32,
                     heads=1, head_dim=32, conv_kernel_size=3,
                     rms_norm_epsilon=1e-6, batch_norm_epsilon=1e-5)
        for arg in params:
            if arg["type"] == "const void *":
                key = arg["name"]
                given[key] = _bits(np.full(2048, int("norm_weight" in key or "variance" in key)))
        return given, dict(output=x)
    if "subsampling" in name:
        bias = np.arange(32, dtype="f4") / 32
        given = dict(features=x, feature_frames=2, live_frames=2, feature_channels=32,
                     conv_channels=32, hidden_size=32, kernel_size=3, stride=2,
                     output_capacity_frames=1)
        for arg in params:
            if arg["type"] == "const void *":
                given[arg["name"]] = _bits(np.zeros(8192))
        given["linear_bias"] = _bits(bias)
        return given, dict(output=bias, output_frames=np.array([1], "i4"))
    if name.startswith("patch"):
        image = rng.integers(-4, 5, (2, 8, 8)).astype("f4") / 16
        w = rng.integers(-4, 5, (2, 32, 2, 4, 4)).astype("f4") / 16
        patches = image.reshape(2, 2, 4, 2, 4).transpose(1, 3, 0, 2, 4).reshape(4, 32)
        return dict(image=image, weights_t0=_bits(w[0]), weights_t1=_bits(w[1]),
                    bias=x[0], channels=2, image_h=8, image_w=8, patch_size=4,
                    out_channels=32, merge_size=2), dict(output=_bf(patches @ w.sum(0).reshape(32, 32).T+x[0]))
    given, expected = _case(name)
    if name.startswith("audio_transformer"):
        expected = dict(output=expected["output"])
    return given, expected


@pytest.mark.parametrize("provider", [
    "attention_forward_causal_head_major_gqa_muse_eager_bf16_storage",
    "attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_append",
    "attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_sliding",
    "attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_sliding_append",
    "attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace",
    "attention_forward_decode_head_major_gqa_muse_eager_bf16_storage",
    "attention_forward_decode_head_major_gqa_muse_eager_bf16_storage_sliding",
    "audio_encoder_finalize_pytorch_bf16_storage_workspace",
    "audio_fastconformer_block_pytorch_bf16_storage_workspace",
    "audio_fastconformer_subsampling_pytorch_bf16_storage_workspace",
    "audio_transformer_decoder_block_pytorch_bf16_storage_workspace",
    "audio_transformer_decoder_finalize_pytorch_bf16_storage_workspace",
    "farskip_swiglu_shared_combine_pytorch_onednn_3_12_bf16_storage",
    "gemm_nt_bf16_amx_bf16_storage",
    "gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage",
    "gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage",
    "moe_swiglu_expert_forward_pytorch_onednn_3_12_bf16_storage",
    "patch_projection_image_bf16_native_storage",
    "patch_projection_image_bf16_pytorch_onednn_conv3d_storage",
])
def test_bfserve_dispatch(tmp_path, provider):
    from scripts.check_kernel_source_abi import signature
    from tests.test_v8_decision_provider_replay import MAPS, _provider_call
    from tests.cross_provider_replay_v8 import replay_cross

    spec = json.loads((MAPS / (provider + ".json")).read_text())
    impl = spec["impl"]
    args = signature(impl["function"], impl["c_declaration"])[1]
    given, expected = _dispatch_case(provider, args)
    inputs, outputs, params = {}, [], []
    for arg in args:
        key, typ = arg["name"], arg["type"]
        if key in expected:
            ref = expected[key]
            value = np.full(ref.size, -99, dtype=ref.dtype).tobytes()
            outputs.append((len(value), ref))
        elif key in given:
            value = given[key].tobytes() if "*" in typ else given[key]
        elif key.endswith("_bytes"):
            value = 524288
        else:
            assert "*" in typ and not typ.startswith("const")
            value = bytes(524288)
            outputs.append((len(value), None))
        inputs[key] = typ, value
    call, values = _provider_call("dispatch", provider, inputs, params)
    data = replay_cross(tmp_path, dict(function="ck_bf_dispatch", params=params), call,
                        {p["name"]: a for p, a in zip(params, values)}, "sapphirerapids")
    for size, ref in outputs:
        if ref is not None:
            np.testing.assert_array_equal(np.frombuffer(data[:size], ref.dtype), ref.ravel())
        data = data[size:]
    assert not data
