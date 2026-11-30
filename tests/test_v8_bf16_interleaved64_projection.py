"""Generated and direct ABI checks for the checked interleaved64 projection."""

import ctypes
import json

import numpy as np
import pytest

from version.v8.scripts.bf16_interleaved64_projection_v8 import PROVIDER, pack_weight, select_provider
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def bf16(value):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


@pytest.mark.parametrize("rows,width,channels,chunk", [(1, 6, 64, 2), (2, 70, 128, 16)])
def test_generated_interleaved64_projection(tmp_path, rows, width, channels, chunk):
    rng = np.random.default_rng(537)
    x = rng.integers(-19, 20, size=(rows, width)).astype(np.float32) / 8
    w = rng.integers(-15, 16, size=(channels, width)).astype(np.float32) / 16
    expected = bf16(x @ w.T)
    packed = pack_weight(bf16(w))
    graph = projection_graph(rows, width, channels)
    op = graph["block_types"]["block"]["body"]["ops"][0]
    select_provider(op, pair_chunk=chunk)
    config = {
        "num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
        "head_dim": width, "intermediate_size": channels, "context_length": rows,
        "max_seq_len": rows, "activation_buffer_dtypes": {"input": "bf16", "output": "bf16"},
    }
    symbol = "ck_" + PROVIDER
    run, arena, view, library = compile_checked_weight_graph(
        tmp_path, graph, {"projection.weight": packed},
        {"projection.weight": ([channels, width], "BF16")},
        source_config=config, extra_exports=(symbol,),
    )
    op_call = json.loads((tmp_path / "call.json").read_text())["operations"][0]
    assert op_call["call_abi"]["kernel_id"] == PROVIDER
    source = view("input", np.uint16)
    output = view("output", np.uint16)
    output.fill(0x1234)
    source[:] = bf16(x)
    status = run(arena, len(arena))
    if status == -4:
        np.testing.assert_array_equal(output, 0x1234)
        pytest.skip("native arithmetic requires AVX-512 BF16 and AVX-512BW")
    assert status == 0
    np.testing.assert_array_equal(output, expected)

    project = getattr(library, symbol)
    project.argtypes = [ctypes.c_void_p, ctypes.c_size_t] * 4 + [ctypes.c_size_t] * 4
    project.restype = ctypes.c_int
    staged = np.empty_like(output)
    args = [source.ctypes.data, source.size, packed.ctypes.data, packed.size,
            output.ctypes.data, output.size, staged.ctypes.data, staged.size,
            rows, width, channels, chunk]
    for index, invalid in [(0, 0), (0, source.ctypes.data + 1), (1, source.size - 1),
                           (3, packed.size - 1), (5, output.size - 1), (6, output.ctypes.data),
                           (7, staged.size - 1), (8, 3), (9, width - 1), (10, channels + 1), (11, 0)]:
        bad = args.copy()
        bad[index] = invalid
        assert project(*bad) == -2
        np.testing.assert_array_equal(output, expected)
    for index in (0, packed.size - 1):
        original = packed.flat[index]
        for invalid in (0x7F80, 0xFF80, 0x7FC1):
            packed.flat[index] = invalid
            assert project(*args) == -3
            np.testing.assert_array_equal(output, expected)
        packed.flat[index] = original
    source[-1, -1] = 0x7FC1
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(output, expected)
    source[:] = bf16(x + 1)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, bf16((x + 1) @ w.T))


def test_interleaved64_packing_contract():
    matrix = np.arange(64 * 6, dtype=np.uint16).reshape(64, 6)
    packed = pack_weight(matrix).reshape(3, 64, 2)
    for pair in range(3):
        np.testing.assert_array_equal(packed[pair], matrix[:, 2 * pair:2 * pair + 2])
    for wrong in (matrix[:, :3], matrix[:16], matrix.astype(np.float32)):
        with pytest.raises(ValueError):
            pack_weight(wrong)
    for rows, chunk in ((3, 2), (2, 0), (2, 4)):
        graph = projection_graph(rows, 6, 64)
        with pytest.raises(ValueError):
            select_provider(graph["block_types"]["block"]["body"]["ops"][0], pair_chunk=chunk)
