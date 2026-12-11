"""Generated BF16 storage at input, weights and output of a checked projection."""
from copy import deepcopy

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.replay_bf16_projection_bundle_v8 import CONTRACT, PROVIDER, projection_graph, replay
from version.v8.scripts.xray_operation_bundle_v8 import BundleError, verify_edge, write_bundle


def test_generated_bf16_projection_and_rejection(tmp_path):
    torch = pytest.importorskip("torch")
    t, width, channels = 3, 5, 7
    graph = projection_graph(t, width, channels)
    generator = torch.Generator().manual_seed(6)
    x = torch.randn(t, width, generator=generator).bfloat16()
    w = torch.randn(channels, width, generator=generator).bfloat16()
    params = {"projection.weight": w.view(torch.uint16).numpy()}
    declarations = {"projection.weight": ([channels, width], "BF16")}
    config = {"num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": width, "intermediate_size": channels, "context_length": t, "max_seq_len": t,
              "activation_buffer_dtypes": {"input": "bf16", "output": "bf16"}}
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, params, declarations, source_config=config)
    view("input", np.uint16)[:] = x.view(torch.uint16).numpy()
    expected = torch.nn.functional.linear(x, w).view(torch.uint16).numpy()
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output", np.uint16), expected)
    tensors = {
        "activation": (x.view(torch.uint16).numpy(), "bf16_bits", ("token", "feature")),
        "weight": (w.view(torch.uint16).numpy(), "bf16_bits", ("channel", "feature")),
        "cke": ((expected.astype(np.uint32) << 16).view(np.float32), "fp32", ("token", "channel")),
        "oracle": (torch.nn.functional.linear(x, w).float().numpy(), "fp32", ("token", "channel")),
    }
    packet = write_bundle(tmp_path / "packet", operation=PROVIDER, provider=PROVIDER,
                          contract=CONTRACT, runtime=tmp_path / "generated.so",
                          context={}, tensors=tensors)
    result = replay(packet, tmp_path / "replayed")
    assert result["capture_reproduced"]
    assert result["oracle_exact_count"] == result["output_count"]
    wrong = {**tensors, "activation": (tensors["activation"][0], "bf16_bits", ("feature", "token"))}
    packet = write_bundle(tmp_path / "wrong", operation=PROVIDER, provider=PROVIDER,
                          contract=CONTRACT, runtime=tmp_path / "generated.so",
                          context={}, tensors=wrong)
    with pytest.raises(BundleError, match="storage or layout"):
        replay(packet, tmp_path / "rejected")
    view("input", np.uint16)[-1, -1] = 0x7FC0
    view("output", np.uint16).fill(11)
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output", np.uint16), 11)

    invalid = tmp_path / "invalid"
    invalid.mkdir()
    with pytest.raises(RuntimeError, match="storage dtype disagrees with planned layout"):
        compile_checked_weight_graph(
            invalid, graph, params, declarations,
            source_config={**config, "activation_buffer_dtypes": {}},
        )


def test_xray_packed_projection_replay(tmp_path):
    torch = pytest.importorskip("torch")
    rows, width, channels = 2, 8, 16
    x = (torch.arange(rows * width).reshape(rows, width) / 8).bfloat16()
    w = ((torch.arange(channels * width).reshape(channels, width) % 17 - 8) / 8).bfloat16()
    expected = torch.nn.functional.linear(x, w).float().numpy()
    graph = projection_graph(rows, width, channels)
    layout = {"num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": width, "intermediate_size": channels, "context_length": rows, "max_seq_len": rows,
              "activation_buffer_dtypes": {"input": "bf16", "output": "bf16"}}
    compile_checked_weight_graph(
        tmp_path, graph, {"projection.weight": w.view(torch.uint16).numpy()},
        {"projection.weight": ([channels, width], "BF16")}, source_config=layout,
    )
    runtime = tmp_path / "generated.so"
    tensors = {
        "activation": (x.view(torch.uint16).numpy(), "bf16_bits", ("token", "feature")),
        "weight": (w.view(torch.uint16).numpy(), "bf16_bits", ("channel", "feature")),
        "cke": (expected, "fp32", ("token", "channel")),
        "oracle": (expected, "fp32", ("token", "channel")),
    }
    packet = write_bundle(tmp_path / "packet", operation=PROVIDER, provider=PROVIDER,
                          contract=CONTRACT, runtime=runtime, context={}, tensors=tensors)
    with pytest.raises(BundleError, match="invalid geometry or pair chunk"):
        replay(packet, tmp_path / "invalid", packed_chunks=(5,))
    result = replay(packet, tmp_path / "replayed", packed_chunks=(2, 4))
    assert result["capture_reproduced"]
    assert len(result["packed_candidates"]) == 2
    for candidate in result["packed_candidates"]:
        assert candidate["verdict"] in ("exact", "unsupported_isa")
        if candidate["status"] == 0:
            assert candidate["oracle_exact_count"] == expected.size
    tensors["cke"] = (expected + 1, "fp32", ("token", "channel"))
    wrong = write_bundle(tmp_path / "wrong", operation=PROVIDER, provider=PROVIDER,
                         contract=CONTRACT, runtime=runtime, context={}, tensors=tensors)
    result = replay(wrong, tmp_path / "unreproduced", packed_chunks=(2,))
    assert not result["capture_reproduced"]
    assert result["packed_candidates"] == []


@pytest.mark.parametrize("wrong_edge", [False, True])
def test_generated_projection_consumer_edge(tmp_path, wrong_edge):
    rows, width = 3, 5
    graph = projection_graph(rows, width, width)
    ops = graph["block_types"]["block"]["body"]["ops"]
    consumer = deepcopy(ops[0])
    ops[0]["graph_slots"]["outputs"]["output"] = "hidden"
    consumer["id"] = "readout"
    consumer["weight_refs"]["weight"] = "readout.weight"
    consumer["graph_slots"]["inputs"]["input"] = "external:input" if wrong_edge else "hidden"
    ops.append(consumer)
    graph["activation_buffers"]["hidden"] = {"shape": [rows, width]}
    graph["activation_bindings"]["hidden"] = "hidden"
    config = {"num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": width, "intermediate_size": width, "context_length": rows,
              "max_seq_len": rows, "activation_buffer_dtypes": dict.fromkeys(("input", "hidden", "output"), "bf16")}

    def round_bf16(values):
        bits = values.view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

    def unpack(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32)

    rng = np.random.default_rng(83)
    x, up, down = [round_bf16(rng.normal(size=shape).astype(np.float32))
                   for shape in ((rows, width), (width, width), (width, width))]
    params = {"projection.weight": up, "readout.weight": down}
    declarations = {name: ([width, width], "BF16") for name in params}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, params, declarations, source_config=config)
    view("input", np.uint16)[:] = x
    assert run(arena, len(arena)) == 0
    projected = unpack(x) @ unpack(up).T
    hidden = round_bf16(projected)
    verify_edge("projection.output", hidden, view("hidden", np.uint16))
    expected = round_bf16(unpack(hidden) @ unpack(down).T)
    assert np.any(expected != round_bf16(projected @ unpack(down).T))
    if wrong_edge:
        with pytest.raises(BundleError, match="readout.output.*index="):
            verify_edge("readout.output", expected, view("output", np.uint16))
    else:
        verify_edge("readout.output", expected, view("output", np.uint16))
