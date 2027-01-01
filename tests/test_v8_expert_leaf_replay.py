"""Check routing, shared gates, storage stages and caller-owned expert scratch."""
import ctypes

import numpy as np
import pytest

from tests.test_v8_dense_leaf_replay import _bf16, _rounded
from tests.test_v8_quantized_leaf_replay import _weights


def _quantize(values, block):
    x = values.reshape(-1, block)
    maximum = np.abs(x).max(axis=-1, keepdims=True)
    multiplier = np.divide(127, maximum, out=np.zeros_like(maximum), where=maximum != 0)
    scale = maximum / 127
    if block == 32:
        scale = scale.astype("f2").astype("f4")
    return (np.rint(x * multiplier) * scale).reshape(values.shape)


@pytest.mark.parametrize("provider", [
    "farskip_swiglu_shared_combine_bf16",
    "farskip_swiglu_shared_combine_pytorch_bf16_storage",
    "moe_relu2_expert_forward_q5_0_q5_0",
    "moe_relu2_expert_forward_q5_0_q8_0",
    "moe_relu2_shared_forward_q5_1_q8_0",
    "moe_swiglu_expert_forward_bf16",
    "moe_swiglu_expert_forward_bf16_stages_f32_accum",
    "moe_swiglu_expert_forward_pytorch_bf16_storage",
    "moe_swiglu_expert_forward_q4k_q4k",
    "moe_swiglu_expert_forward_q4k_q5_0",
    "moe_swiglu_expert_forward_q4k_q5_0_reuse",
    "moe_swiglu_expert_forward_q4k_q5k",
    "moe_swiglu_expert_forward_q4k_q5k_bucketed",
    "moe_swiglu_expert_forward_q4k_q6k",
    "moe_swiglu_expert_forward_q4k_q8_0",
    "moe_swiglu_packed_expert_forward_bf16",
    "moe_swiglu_shared_forward_bf16",
    "moe_swiglu_shared_forward_bf16_gated",
    "moe_swiglu_shared_forward_q4k_q4k",
    "moe_swiglu_shared_forward_q4k_q4k_gated",
    "moe_swiglu_shared_forward_q4k_q5_0_gated",
    "moe_swiglu_shared_forward_q4k_q6k",
    "moe_swiglu_shared_forward_q4k_q6k_gated",
    "moe_swiglu_shared_forward_q4k_q8_0_gated",
    "moe_swiglu_shared_forward_q8_0_gated",
    "farskip_swiglu_shared_combine_bf16_native",
    "farskip_swiglu_shared_combine_bf16_row_range",
    "farskip_swiglu_shared_combine_pytorch_bf16_storage_native",
    "farskip_swiglu_shared_combine_pytorch_bf16_storage_row_range",
    "moe_swiglu_expert_forward_bf16_native",
    "moe_swiglu_expert_forward_bf16_row_range",
    "moe_swiglu_expert_forward_q4k_q4k_workspace",
    "moe_swiglu_expert_forward_q4k_q5_0_workspace",
    "moe_swiglu_expert_forward_q4k_q5k_auto_workspace",
    "moe_swiglu_expert_forward_q4k_q5k_bucketed_prepared_workspace",
    "moe_swiglu_expert_forward_q4k_q5k_bucketed_workspace",
    "moe_swiglu_expert_forward_q4k_q5k_workspace",
    "moe_swiglu_expert_forward_q4k_q6k_workspace",
    "moe_swiglu_expert_forward_q4k_q8_0_workspace",
    "moe_swiglu_shared_forward_bf16_native",
    "moe_swiglu_shared_forward_bf16_gated_native",
    "moe_swiglu_shared_forward_bf16_gated_row_range",
    "moe_swiglu_shared_forward_bf16_row_range",
    "moe_swiglu_shared_forward_q4k_q4k_workspace",
    "moe_swiglu_shared_forward_q4k_q5_0_gated_workspace",
    "moe_swiglu_shared_forward_q4k_q6k_workspace",
    "moe_swiglu_shared_forward_q4k_q8_0_gated_workspace",
    "moe_swiglu_shared_forward_q8_0_gated_workspace",
])
def test_expert_leaf(tmp_path, monkeypatch, provider):
    for phase in (("prefill", "decode") if provider == "farskip_swiglu_shared_combine_bf16" else ("prefill",)):
        work = tmp_path / phase
        work.mkdir()
        _expert_leaf_phase(work, monkeypatch, provider, phase)


def _expert_leaf_phase(tmp_path, monkeypatch, provider, phase):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    monkeypatch.setenv("CK_NUM_THREADS", "2")
    rng = np.random.default_rng(923)
    relu = "relu2" in provider
    bf = "bf16" in provider
    expert = "expert" in provider
    residual = provider.startswith("farskip")
    gated = "gated" in provider
    rows, h, size, count = 5, 11 if bf else 256, 7 if bf else 256, 3 if expert else 1
    prepared = "bucketed_prepared" in provider
    if prepared:
        h = 512
    dims = dict(rows=rows, hidden_dim=h, intermediate_dim=size, n_experts=count,
                top_k=2, row_begin=1, row_end=rows-1)
    inputs = {key: ("int", value) for key, value in dims.items()}

    def data(*shape):
        return rng.integers(-20, 21, shape).astype("f4") / 32

    hidden, route, post = (data(rows, h) for _ in range(3))
    if not bf:
        hidden[:, ::32] = 127 / 128
    router = data(h)
    inputs.update(hidden=("const float *", hidden), routed=("const float *", route),
                  post_attn_residual=("const float *", post), shared_gate_input=("const float *", router),
                  shared_router=("const uint16_t *", _bf16(router)))
    indices = np.array([[2, 0], [1, 2], [0, 1], [2, 1], [1, 0]], dtype="i4")
    mix = np.array([[.25, .75], [.5, .5], [.875, .125], [.375, .625], [.75, .25]], dtype="f4")
    inputs.update(indices=("const int *", indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int))),
                  routing_weights=("const float *", mix))
    prefix = "expert_" if expert else "shared_"
    matrices, buffers = {}, {}
    for key in ("gate", "up", "down"):
        shape = (count, h, size) if key == "down" else (count, size, h)
        if bf:
            matrices[key] = data(*shape)
            inputs[prefix+key] = ("const uint16_t *", _bf16(matrices[key]))
            continue
        dtype = "q4_k" if "q4k" in provider else "q8_0"
        if relu:
            dtype = "q5_0" if expert else "q5_1"
        if key == "down":
            dtype = next((value for token, value in [
                ("q5k", "q5_k"), ("q6k", "q6_k"), ("q5_0", "q5_0"), ("q8_0", "q8_0")
            ] if token in (provider[-4:] if relu else provider)), "q4_k")
        width = 256 if dtype.endswith("_k") else 32
        if prepared and key != "down":
            from tests.test_v8_tiles_leaf_replay import _weights_and_tiles
            raw, packed, decoded = _weights_and_tiles(rng, count*size, 8, True)
            buffers[key+"_packed"] = packed
            inputs[prefix+key+"_packed"] = ("const void *", packed.ctypes.data)
        else:
            raw, decoded = _weights(rng, dtype, np.prod(shape) // width)
        matrices[key] = decoded.reshape(shape).astype("f4")
        buffers[key] = raw
        inputs[prefix+key] = ("const void *", raw.ctypes.data)

    if "packed_expert" in provider:
        packed = np.concatenate([matrices["gate"], matrices["up"]], axis=1)
        inputs["expert_gate_up"] = ("const uint16_t *", _bf16(packed))
    staged = any(token in provider for token in ("pytorch", "packed_expert", "bf16_stages"))
    store = _rounded if bf and (gated or staged) else np.asarray
    x = store(hidden)
    projections = []
    for e in range(count):
        gate = store(x @ matrices["gate"][e].T)
        up = store(x @ matrices["up"][e].T)
        active = store(store(gate / (1 + np.exp(-gate))) * up)
        if relu:
            active = np.maximum(0, up)**2
        elif not bf:
            active = _quantize(active, width)
        projections.append(store(active @ matrices["down"][e].T))
    if expert:
        chosen = np.stack(projections)[indices, np.arange(rows)[:, None]]
        weighted = chosen * mix[..., None]
        if staged and "f32_accum" not in provider:
            weighted = store(weighted)
        expected = {"output": store(weighted.sum(axis=1))}
    else:
        shared = projections[0]
        if gated:
            scale = store(1 / (1 + np.exp(-store(x @ router))))
            shared = store(shared * scale[:, None])
        total = store(store(route) + shared)
        if relu:
            # The residual is the initial accumulator of each down projection.
            total = route.copy()
            for j in range(size):
                total += active[:, j:j+1] * matrices["down"][0, :, j]
        expected = (dict(main_output=store(store(post) + total),
                         routed_free_output=store(store(post) + shared))
                    if residual else dict(output=total))
    for key, reference in expected.items():
        if "row_range" in provider:
            reference[[0, -1]] = np.nan
        inputs[key] = ("float *", np.full_like(reference, np.nan))
    if not bf:
        raw_scratch = np.full(2**21 + 128, 0xca, dtype="u1")
        offset = 64 - raw_scratch.ctypes.data % 64
        inputs.update(workspace=("void *", raw_scratch.ctypes.data + offset),
                      workspace_bytes=("size_t", 2**21))
    params = []
    call, args = _provider_call("expert", provider, inputs, params)
    entry = {"function": "ck_expert_leaf", "params": params}
    if prepared:
        from tests.cross_provider_replay_v8 import replay_vnni
        arrays = {"expert_" + k: v for k, v in buffers.items()}
        arrays.update(hidden=hidden, indices=indices, routing_weights=mix,
                      output=inputs["output"][1], workspace=raw_scratch[offset:offset+2**21])
        replay_vnni(tmp_path, entry, call, args, arrays, mode=phase, reject_short_workspace=True)
    else:
        *_, run = compile_checked_provider_replay(
            tmp_path, entry, [call], mode=phase, provider_warnings="report",
            target_isa="portable")
        if not bf and not relu:
            assert run(*args[:-1], 1) != 0
            assert all(np.isnan(inputs[key][1]).all() for key in expected)
        assert run(*args) == 0
    if not bf:
        assert (raw_scratch[:offset] == 0xca).all() and (raw_scratch[offset+2**21:] == 0xca).all()
    for key, reference in expected.items():
        np.testing.assert_allclose(inputs[key][1], reference, atol=1e-6, rtol=1e-5)
