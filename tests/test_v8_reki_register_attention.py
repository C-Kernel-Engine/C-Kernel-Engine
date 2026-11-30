"""Replay the action expert's register visibility boundaries through generated C."""

import numpy as np
import pytest

from version.v8.scripts.build_reki_register_attention_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.parametrize("history", [0, 1, 2])
def test_generated_register_attention(tmp_path, history):
    torch = pytest.importorskip("torch")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    registers, actions, heads, dim = 3, 2, 2, 4
    rows, prefix, width = registers + actions, 2 * registers, heads * dim
    graph, config, ranges = build_circuit(registers, actions, heads, dim, history_frames=history)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, {}, {}, source_config=config)

    def bind(name, tensor):
        view(name, np.uint16)[:] = tensor.view(torch.uint16).numpy()

    rng = torch.Generator().manual_seed(307)
    q, k, v = [
        torch.randn((count, width), generator=rng).bfloat16()
        for count in (rows, prefix + rows, prefix + rows)
    ]
    bind("query", q)
    bind("prior_key", k[:prefix])
    bind("prior_value", v[:prefix])
    bind("current_key", k[prefix:])
    bind("current_value", v[prefix:])
    visibility = view("ranges", np.int32)
    visibility[:] = ranges
    assert run(arena, len(arena)) == 0
    out = view("output", np.uint16)
    baseline = out.copy()

    # Construct the oracle mask from the publisher's layout independently of ranges.
    mask = torch.zeros((rows, prefix + rows), dtype=torch.bool)
    if history:
        mask[:, prefix - history * registers:prefix] = True
    mask[:, prefix:prefix + registers] = True
    mask[registers:, prefix + registers:] = True

    def heads_first(x):
        return x.reshape(-1, heads, dim).transpose(0, 1)

    with sdpa_kernel(SDPBackend.MATH):
        y = torch.nn.functional.scaled_dot_product_attention(
            heads_first(q), heads_first(k), heads_first(v), attn_mask=mask,
        ).transpose(0, 1).reshape(rows, width)
    actual = (out.astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_allclose(actual, y.float().numpy(), rtol=0.008, atol=1e-5)

    stale = prefix - history * registers
    if stale:
        view("prior_value", np.uint16)[:stale] = 0x41A0
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(out, baseline)

    view("current_value", np.uint16)[registers:] = 0x41A0
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(out[:registers], baseline[:registers])
    assert np.any(out[registers:] != baseline[registers:])

    before_rejection = out.copy()
    visibility[0, 1] = prefix + rows + 1
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(out, before_rejection)

    visibility[:] = ranges
    bind("current_value", v[prefix:])
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(out, baseline)

    visibility[:registers] = ranges[registers]
    assert run(arena, len(arena)) == 0
    assert np.any(out[:registers] != baseline[:registers])
