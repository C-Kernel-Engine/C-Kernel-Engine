"""Replay AVX-512 capacity functions against independent aligned layouts."""
import pytest

from tests.test_v8_workspace_leaf_replay import _aligned, _layout


def _attention(q, k, d):
    return _layout(2*k*d, 2*k*d, 2*q*max(k, d), 2*q*max(k, d), 4*q*k)


def _case(name):
    if name.startswith("attention"):
        return dict(q_tokens=7, kv_tokens=41, head_dim=16), _attention(7, 41, 16)
    if name.startswith("moe"):
        dims = dict(rows=19, hidden_dim=512, intermediate_dim=768, n_experts=17, top_k=3)
        routing = sum(map(_aligned, (19*3*4, 3*18*4, 17*4, 17*4)))
        packed = _aligned(768*2*149)
        worker = sum(map(_aligned, (8*768, 24*34, 512*4))) + 2*packed
        return dims, 19*_aligned(2*292) + routing + 64*worker
    t, h, f, d = 7, 64, 128, 16
    dims = dict(hidden_size=h, intermediate_size=f, heads=4, head_dim=d)
    ff = [4*t*f, 4*t*f, 8*t*f]
    if "fastconformer" in name:
        dims.update(frames=t, conv_kernel_size=3)
        conv = _layout(4*t*h, 8*t*h, 2*t*h, 4*t*h, 4*h)
        return dims, _layout(*([4*t*h]*6 + ff + [2*t*f]*2), 2*f, _attention(t, t, d),
                             conv, 4*(15*h + 4*f + 2*d))
    e = 23
    dims.update(tokens=t, encoder_frames=e, kv_heads=2)
    return dims, _layout(*([4*t*h]*5 + [4*e*h]*3 + ff + [2*e*h]*2),
                         _attention(t, e, d), 4*(3*h + 4*d))


@pytest.mark.parametrize("provider", [
    "attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes",
    "moe_swiglu_expert_q4k_q8_0_reuse_workspace_bytes",
    "audio_fastconformer_block_pytorch_bf16_storage_workspace_bytes",
    "audio_transformer_decoder_block_pytorch_bf16_storage_workspace_bytes",
])
def test_capacity_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.cross_provider_replay_v8 import replay_cross

    dims, expected = _case(provider)
    params = []
    call, args = _provider_call("cap", provider, {k: ("int", v) for k, v in dims.items()}, params)
    params.append(dict(name="result", c_type="size_t *"))
    values = {p["name"]: a for p, a in zip(params, args)}
    values["result"] = bytes(8)
    data = replay_cross(tmp_path, dict(function="ck_capacity_leaf", params=params), call,
                        values, "sapphirerapids")
    assert int.from_bytes(data, "little") == expected > 0
