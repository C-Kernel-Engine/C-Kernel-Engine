"""Generated packed group convolution with explicit tap-major weight preparation."""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_zaya_cca_ingress import PROJECTION_STEM
from version.v8.scripts.bf16_grouped_conv_layout_v8 import pack_grouped_conv_weight
from version.v8.scripts.build_zaya_cca_ingress_v8 import _valid_conv
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def check_conv(root, torch, x, weight, bias, groups, expected, *, packed=True, expected_mismatches=0, block=16):
    _, channels = x.shape
    outputs, inner, taps = weight.shape
    rows = expected.shape[0]
    assert taps == 2 and outputs == channels
    graph = projection_graph(rows, channels, outputs)
    graph["activation_buffers"]["input"]["shape"][0] = rows + 1
    op = _valid_conv("output", "external:input", rows, channels, groups, "filters")
    if packed:
        op["kernel"] = "conv1d_token_major_bf16_packed_checked"
        scratch = rows * (outputs + 2 * outputs // groups + inner * taps)
        constants = op["params"]["call_constants"]
        del constants["staged_elements"]
        constants.update(workspace_elements=scratch, input_block=block, pair_chunk=inner * taps // 2)
        op["params"]["P"] = scratch
    graph["block_types"]["block"]["body"]["ops"] = [op]
    config = {"num_layers": 1, "embed_dim": channels, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": channels, "intermediate_size": outputs, "context_length": rows, "max_seq_len": rows,
              "activation_buffer_dtypes": {"input": "bf16", "output": "bf16"}}

    def bits(tensor):
        return tensor.contiguous().view(torch.uint16).numpy()

    root.mkdir(exist_ok=True)
    filter_bits = pack_grouped_conv_weight(bits(weight), groups, block) if packed else bits(weight)
    run, arena, view, _ = compile_checked_weight_graph(
        root, graph, {"filters.weight": filter_bits,
                      "filters.bias": bits(bias)},
        {"filters.weight": (list(weight.shape), "BF16"), "filters.bias": ([outputs], "BF16")},
        source_config=config,
    )
    view("input", np.uint16)[:] = bits(x)
    view("output", np.uint16).fill(0x4130)
    status = run(arena, len(arena))
    if status == -4:
        np.testing.assert_array_equal(view("output", np.uint16), 0x4130)
        print("Packed grouped convolution: unsupported ISA, output preserved")
        return False
    assert status == 0
    actual = view("output", np.uint16).copy()
    assert np.count_nonzero(actual != bits(expected)) == expected_mismatches
    # Corrupt the last group so earlier writes can only have reached scratch.
    view("input", np.uint16)[-1, -1] = 0x7FC0
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(view("output", np.uint16), actual)
    return True


def test_grouped_conv_weight_layout():
    weight = np.arange(32 * 8 * 3, dtype=np.uint16).reshape(32, 8, 3)
    packed = pack_grouped_conv_weight(weight, groups=2, input_block=4)
    expected = [
        weight[output, channel, tap]
        for tile in (0, 16)
        for block in (0, 4)
        for tap in range(3)
        for pair in (0, 2)
        for output in range(tile, tile + 16)
        for channel in range(block + pair, block + pair + 2)
    ]
    assert packed.shape == weight.shape
    assert packed.flags.c_contiguous
    np.testing.assert_array_equal(packed.ravel(), expected)


def test_generated_packed_grouped_conv(tmp_path):
    torch = pytest.importorskip("torch")
    channels, groups, rows = 32, 2, 3
    idx = torch.arange((rows + 1) * channels).reshape(rows + 1, channels)
    x = ((idx % 13 - 6) / 8).bfloat16()
    indices = torch.arange(channels * 16 * 2).reshape(channels, 16, 2)
    weight = ((indices % 5 - 2) / 8).bfloat16()
    bias = ((torch.arange(channels) % 7 - 3) / 8).bfloat16()
    expected = torch.nn.functional.conv1d(x.T[None], weight, bias, groups=groups)[0].T
    with pytest.raises(ValueError, match="input block"):
        pack_grouped_conv_weight(weight.view(torch.uint16).numpy(), groups, 3)
    check_conv(tmp_path, torch, x, weight, bias, groups, expected, block=4)


@pytest.mark.parametrize("layer", [1, 2])
def test_released_packed_grouped_conv(tmp_path, layer):
    shard = os.environ.get(f"CK_ZAYA_LAYER{layer}_SHARD")
    capture = os.environ.get(f"CK_ZAYA_LAYER{layer}_CONV_CAPTURE")
    if not shard or not capture:
        pytest.skip("released ZAYA shard and convolution operands are required")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    with np.load(capture, allow_pickle=False) as data:
        x = torch.from_numpy(data["oracle_qk_depthwise"].copy()).bfloat16()
        reference = torch.from_numpy(data["oracle_qk_mixed"].copy()).bfloat16()
    with safe_open(Path(shard), framework="pt", device="cpu") as data:
        stem = f"model.layers.{layer}." + PROJECTION_STEM + "conv_qk_grouped."
        weight, bias = data.get_tensor(stem + "weight"), data.get_tensor(stem + "bias")
    if not check_conv(tmp_path / "packed", torch, x, weight, bias, 10, reference):
        pytest.skip("AVX-512 BF16 is unavailable")
    check_conv(tmp_path / "baseline", torch, x, weight, bias, 10, reference,
               packed=False, expected_mismatches=layer)
    computed = torch.nn.functional.conv1d(x.T[None], weight, bias, groups=10)[0].T
    torch.testing.assert_close(reference, computed, rtol=0, atol=0)
