"""Generated reference arithmetic with the portable provider preserved."""

import os

import numpy as np
import pytest

from tests.test_v8_attention_ranges_checked import build_runtime, put_request
from version.v8.scripts.build_zaya_decoder_v8 import build_decoder
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def run_gelu(folder, values):
    rows, channels = values.shape
    elements = rows * channels
    graph = projection_graph(rows, channels, channels)
    provider = "gelu_rows_erf_piecewise_checked_f32"
    graph["activation_buffers"] = {key: {"shape": [rows, channels]} for key in ("input", "output")}
    graph["activation_bindings"] = {key: key for key in ("input", "output")}
    graph["block_types"]["block"]["body"]["ops"] = [{
        "id": "gelu", "op": "gelu", "kernel": provider, "returns_status": True,
        "graph_slots": {"inputs": {"input": "external:input"}, "outputs": {"output": "output"}},
        "params": {"M": rows, "C": channels, "Q": elements, "call_constants": {
            "gelu_input_elements": elements, "gelu_input_stride": channels,
            "gelu_output_elements": elements, "gelu_output_stride": channels,
            "gelu_scratch_elements": elements, "gelu_rows": rows, "gelu_channels": channels,
        }},
    }]
    config = {"num_layers": 1, "embed_dim": channels, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": channels, "intermediate_size": channels, "context_length": rows,
              "max_seq_len": rows, "activation_buffer_dtypes": {"input": "fp32", "output": "fp32"}}
    run, arena, view, _ = compile_checked_weight_graph(folder, graph, {}, {}, source_config=config)
    view("input", np.float32)[:] = values
    assert run(arena, len(arena)) == 0
    actual = view("output", np.float32).copy()
    view("input", np.float32)[-1, -1] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output", np.float32), actual)
    return actual


def test_generated_reference_gelu(tmp_path):
    torch = pytest.importorskip("torch")
    smallest = np.float32(np.finfo(np.float32).tiny)
    values = np.array([[-8, -3, -1, -0.0, -smallest, smallest, 1, 8]], dtype=np.float32)
    actual = run_gelu(tmp_path, values)
    expected = torch.nn.functional.gelu(torch.from_numpy(values)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-6)
    assert actual[0, 4] == actual[0, 5] == 0 and np.signbit(actual[0, 4])


def test_generated_reference_attention(tmp_path):
    torch = pytest.importorskip("torch")
    runtime = build_runtime(tmp_path, 1, 17, heads=1, kv_heads=1, head_dim=16,
                            bf16=True, lanes_and_pairs=True)
    arena, arrays, invoke = put_request(runtime, bf16=True)
    arrays["query"].fill(0)
    arrays["key"].fill(0)
    value = torch.zeros(17, dtype=torch.bfloat16)
    value[0], value[2], value[3] = 2 ** 20, 2 ** -8, -(2 ** 20)
    arrays["value"][:] = value[:, None].view(torch.uint16).numpy()
    arrays["ranges"][:] = [0, 17, 17, 17]
    assert invoke(arena, len(arena)) == 0
    expected = (torch.tensor(1 / 17, dtype=torch.bfloat16).float() *
                value[2].float()).bfloat16().view(torch.uint16).item()
    np.testing.assert_array_equal(arrays["output"], expected)
    arrays["ranges"][:] = [0, 3, 3, 17]
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(arrays["output"], expected)
    arrays["ranges"][:] = [0, 3, 2, 17]
    assert invoke(arena, len(arena)) != 0
    np.testing.assert_array_equal(arrays["output"], expected)


def test_released_reference_arithmetic(tmp_path):
    gelu = os.environ.get("CK_ZAYA_CHAT_GELU_CAPTURE")
    attention = os.environ.get("CK_ZAYA_CHAT_ATTENTION_CAPTURE")
    if not gelu or not attention:
        pytest.skip("released chat GELU and attention operands are required")
    torch = pytest.importorskip("torch")
    gelu_dir, attention_dir = tmp_path / "gelu", tmp_path / "attention"
    gelu_dir.mkdir()
    attention_dir.mkdir()
    with np.load(gelu, allow_pickle=False) as packet:
        values = packet["oracle_moe_fc1"]
        expected = torch.from_numpy(packet["oracle_moe_gelu1"]).bfloat16()
    actual = torch.from_numpy(run_gelu(gelu_dir, values)).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    runtime = build_runtime(attention_dir, 25, 25, heads=8, kv_heads=2, head_dim=128,
                            scale=128 ** -0.5, bf16=True, lanes_and_pairs=True)
    arena, arrays, invoke = put_request(runtime, bf16=True)
    with np.load(attention, allow_pickle=False) as packet:
        for name, key in (("query", "query_rotary"), ("key", "key_rotary"), ("value", "v_mixed")):
            arrays[name][:] = torch.from_numpy(packet[f"oracle_{key}"]).bfloat16().view(torch.uint16).numpy()
        expected = torch.from_numpy(packet["oracle_context"]).bfloat16().view(torch.uint16).numpy()
    for row in range(25):
        arrays["ranges"][row] = 0, row + 1, row + 1, row + 1
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(arrays["output"], expected)


def test_reference_profile_declares_optional_providers():
    graph, _, _ = build_decoder(25, layers=1, packed=True, reference_arithmetic=True)
    providers = {node["id"]: node["kernel"] for node in graph["block_types"]["block"]["body"]["ops"]}
    assert providers["layer_0__context"] == "attention_ranges_checked_bf16_softmax_lanes_pv_pairs"
    assert providers["layer_0__moe_gelu1_fp32"] == "gelu_rows_erf_piecewise_checked_f32"
    assert providers["layer_0__moe_fc2"] == "linear_rows_bias_bf16_packed_checked"
    with pytest.raises(ValueError, match="requires checked packed"):
        build_decoder(25, layers=1, reference_arithmetic=True)
    with pytest.raises(ValueError, match="requires packed router tiles"):
        build_decoder(25, layers=1, router_width=15, packed=True, reference_arithmetic=True)
