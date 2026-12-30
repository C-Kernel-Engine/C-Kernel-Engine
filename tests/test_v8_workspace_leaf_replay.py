"""Check physical byte counts against separately laid out workspace buffers."""
import ctypes
import json
from pathlib import Path

import pytest


def _aligned(n):
    return (n + 63) // 64 * 64


def _layout(*sizes):
    # Allow for arbitrary alignment of the caller's base pointer.
    return 64 + sum(map(_aligned, sizes[:-1])) + sizes[-1]


def _plan(name):
    if name.startswith("mega_"):
        # Two embedding buffers, Q/K/V, attention output and Q8_0 blocks.
        return dict(AE=513, H=4, KV=2, AD=64), 4*(2*513 + 12*64) + 17*34
    if name.startswith("attention_"):
        # Two lanes per group. Four jobs per group, two assigned to each lane.
        dims = dict(num_heads=4, num_kv_heads=2, head_dim=32, workers=4,
                    query_tile_size=7, concurrent_query_tiles=2)
        worker = sum(map(_aligned, (24, 14*32*4, 14*64*4, 14*32*4, 56, 56)))
        return dims, 64 + 2*2*32*64*4 + 2*128 + 4*worker
    if name.startswith("moe_"):
        dims = dict(rows=19, hidden_dim=512, intermediate_dim=768, n_experts=17, top_k=3)
        # Q8_K uses 292 bytes for 256 values. The bucket kernel groups four rows.
        worker = sum(map(_aligned, (8*768*4, 4*2*292, 4*3*292, 4*512*4)))
        routing = sum(map(_aligned, (19*3*4, 3*18*4, 17*4, 17*4)))
        return dims, 19*_aligned(2*292) + routing + 64*worker
    if name.startswith("audio_fastconformer_subsampling"):
        dims = dict(feature_frames=31, feature_channels=15, conv_channels=8,
                    hidden_size=64, kernel_size=3, stride=2)
        # The initial 16x8 projection dominates subsequent 8x4 and 4x2 stages.
        conv = _layout(128*9*4, 128*8*4, 128*9*2, 128*8*2, 8*2)
        stage = 128*8*4
        return dims, _layout(stage, stage, conv, 4*2*8*2, 4*64*2, 64*2, (40+64)*4)
    assert name == "audio_fastconformer_block_workspace_bytes"
    # Use the thread pool upper bound for heads so score storage is invariant.
    dims = dict(frames=11, hidden_size=128, intermediate_size=384, heads=64)
    return dims, (5*128 + 384 + 64)*11*4


@pytest.mark.parametrize("provider", [
    "attention_forward_causal_head_major_gqa_prefill_append_f16cache_gqa_reuse_workspace_bytes",
    "audio_fastconformer_block_workspace_bytes",
    "moe_swiglu_expert_q4k_q5k_bucketed_workspace_bytes",
    "mega_fused_attention_decode_scratch_size",
    "audio_fastconformer_subsampling_pytorch_bf16_storage_workspace_bytes",
])
def test_workspace_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    scalar = spec["call_abi"]["scalar_result"]
    dims, expected = _plan(name)
    bindings = {key: ("int", value) for key, value in dims.items()}
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    call["returns_status"] = False
    params.append({"name": "result", "c_type": scalar + " *"})
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_workspace_leaf", "params": params}, [call], provider_warnings="report")
    result = {"size_t": ctypes.c_size_t, "int": ctypes.c_int}[scalar]()
    assert run(*args, None) != 0
    assert run(*args, ctypes.byref(result)) == 0
    assert result.value == expected
    if scalar == "size_t":
        assert run(0, *args[1:], ctypes.byref(result)) == 0
        assert result.value == 0
