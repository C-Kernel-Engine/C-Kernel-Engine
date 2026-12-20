"""Check generated packed BF16 projection bias and storage boundaries."""

import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.reki_projection_layout_v8 import pack_weight
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def run_projection(root, torch, x, weight, bias, chunk):
    rows, width = x.shape
    channels = weight.shape[0]
    graph = projection_graph(rows, width, channels)
    node = graph["block_types"]["block"]["body"]["ops"][0]
    node.update(op="linear_rows_bias_bf16_checked", kernel="linear_rows_bias_bf16_packed_checked")
    node["weight_refs"]["bias"] = "projection.bias"
    node["params"]["call_constants"].update(pair_chunk=chunk, bias_elements=channels)
    config = {"num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": width, "intermediate_size": channels, "context_length": rows, "max_seq_len": rows,
              "activation_buffer_dtypes": {"input": "bf16", "output": "bf16"}}
    run, arena, view, _ = compile_checked_weight_graph(
        root, graph, {"projection.weight": pack_weight(weight.view(torch.uint16).numpy()),
                      "projection.bias": bias.view(torch.uint16).numpy()},
        {"projection.weight": ([channels, width], "BF16"), "projection.bias": ([channels], "BF16")},
        source_config=config,
    )
    view("input", np.uint16)[:] = x.view(torch.uint16).numpy()
    view("output", np.uint16).fill(0x4130)
    status = run(arena, len(arena))
    if status == -4:
        np.testing.assert_array_equal(view("output", np.uint16), 0x4130)
        print("Packed BF16 validation: unsupported ISA, output preserved")
        return None
    assert status == 0
    output = view("output", np.uint16).copy()
    view("input", np.uint16)[0, 0] = 0x7FC0
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(view("output", np.uint16), output)
    return torch.from_numpy(output).view(torch.bfloat16)


def test_packed_bias_before_final_rounding(tmp_path):
    torch = pytest.importorskip("torch")
    x = torch.ones((2, 8), dtype=torch.bfloat16)
    weights = torch.zeros((16, 8), dtype=torch.bfloat16)
    weights[:, 0] = 1
    weights[:, 1] = 1 / 256
    bias = torch.full((16,), 1 / 256, dtype=torch.bfloat16)
    actual = run_projection(tmp_path, torch, x, weights, bias, chunk=2)
    if actual is None:
        return
    expected = torch.nn.functional.linear(x.float(), weights.float(), bias.float()).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.all(actual != (torch.nn.functional.linear(x, weights) + bias))


@pytest.mark.parametrize("layer", [0, 1, 8])
def test_pinned_zaya_router_projection(tmp_path, layer):
    model_dir = os.environ.get("CK_ZAYA_PACKED_BIAS_CHECKPOINT")
    fixture = os.environ.get(f"CK_ZAYA_PACKED_BIAS_LAYER{layer}")
    if not model_dir or not fixture:
        pytest.skip("released shard and its router-input capture are required")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    with np.load(fixture, allow_pickle=False) as source:
        x = torch.from_numpy(source["oracle_router_input"].copy()).bfloat16()
    shard = Path(model_dir) / f"model-{layer + 1:05d}-of-00041.safetensors"
    with safe_open(shard, framework="pt", device="cpu") as source:
        prefix = f"model.layers.{layer}.mlp.gate.down_proj."
        w, b = source.get_tensor(prefix + "weight"), source.get_tensor(prefix + "bias")
    expected = torch.nn.functional.linear(x, w, b)
    actual = run_projection(tmp_path, torch, x, w, b, chunk=512)
    if actual is None:
        pytest.skip("AVX-512 BF16 is unavailable")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_packed_high_half_precedes_low_half(tmp_path):
    """The unit term survives only if the second pair cancels high first."""
    torch = pytest.importorskip("torch")
    x = torch.ones((7, 4), dtype=torch.bfloat16)
    w = torch.tensor([[2**25, 0, 1, -(2**25)]], dtype=torch.bfloat16).repeat(32, 1)
    actual = run_projection(tmp_path, torch, x, w, torch.zeros(32, dtype=torch.bfloat16), chunk=2)
    if actual is None:
        flags = set(Path("/proc/cpuinfo").read_text().split()) if Path("/proc/cpuinfo").exists() else set()
        assert not ({"avx2", "fma"} <= flags or "avx512_bf16" in flags)
        pytest.skip("packed BF16 unavailable")
    assert torch.all(actual == 1)
