"""Check that padded action channels stay zero at every generated step."""

import numpy as np
import pytest

from version.v8.scripts.build_cosmos_action_loop_v8 import build_circuit
from version.v8.scripts.build_flow_unipc_v8 import fixed_schedule
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def test_generated_action_width_masks_every_solver_step(tmp_path):
    torch = pytest.importorskip("torch")
    from tests.test_v8_cosmos_generator_block import bits, fixture_positions

    model_width, raw_width, rows, banks, prefix = 7, 3, 4, 2, 2
    geometry = dict(width=18, heads=4, kv_heads=2, dim=6, inner=19, prefix_rows=prefix, axis_pairs=(1, 1))
    sigmas, _ = fixed_schedule(4, 5.0)
    graph, config, schema = build_circuit(
        1, rows, sigmas, action_width=model_width, raw_action_width=raw_width, banks=banks, **geometry,
    )
    rng = torch.Generator().manual_seed(478)

    def random(shape):
        return (torch.randn(shape, generator=rng) * 0.15).bfloat16()

    weights = {name: random(shape) for name, (shape, dtype) in schema.items() if dtype == "BF16"}
    weights["readout.weight"].zero_()
    weights["readout.bias"][:, raw_width:] = torch.tensor(0.25, dtype=torch.bfloat16)
    raw = {n: bits(torch, w) for n, w in weights.items()}
    raw["inv_freq"] = np.array([1.0, 0.01, 0.0001], np.float32)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)
    noise = torch.randn(rows, raw_width, generator=rng).numpy()
    ids = torch.arange(rows, dtype=torch.int32) % banks
    view("initial")[:] = noise
    view("domains", np.int32)[:] = ids.numpy()
    view("positions", np.int32)[:] = fixture_positions(torch, prefix, rows, True).numpy()
    view("ranges", np.int32)[:] = [0, prefix + rows, prefix + rows, prefix + rows]
    for name in ("prefix_key", "prefix_value"):
        view(name, np.uint16)[:] = bits(torch, random((prefix, 12)))
    for step in range(4):
        view(f"denoise_{step}.timestep_embedding", np.uint16)[:] = bits(torch, random((rows, 18)))
    assert run(arena, len(arena)) == 0
    velocity = weights["readout.bias"][ids].float().numpy()
    np.testing.assert_array_equal(view("initial_padded")[:, raw_width:], 0)
    for step in range(4):
        namespace = f"denoise_{step}."
        np.testing.assert_array_equal(view(namespace + "unmasked_velocity"), velocity)
        padded = view(f"step_{step}_velocity").reshape(rows, model_width)
        np.testing.assert_array_equal(padded[:, :raw_width], velocity[:, :raw_width])
        np.testing.assert_array_equal(padded[:, raw_width:], 0)
        np.testing.assert_array_equal(view(namespace + "actions", np.uint16)[:, raw_width:], 0)
        state = view(f"step_{step}_next_latent").reshape(rows, model_width)
        expected = noise + (sigmas[step + 1] - sigmas[0]) * velocity[:, :raw_width]
        np.testing.assert_allclose(state[:, :raw_width], expected, atol=3e-7, rtol=2e-6)
        np.testing.assert_array_equal(state[:, raw_width:], 0)
    final = view("action_output")
    np.testing.assert_array_equal(final, state[:, :raw_width])
    original = final.copy()
    view("initial")[-1, -1] = np.nan
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(final, original)
    view("initial")[:] = noise
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(final, original)
    with pytest.raises(ValueError, match="raw action width"):
        build_circuit(1, rows, sigmas, action_width=model_width, raw_action_width=model_width + 1, **geometry)
