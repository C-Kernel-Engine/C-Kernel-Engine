"""Compare a generated CCA projection boundary to independent CPU arithmetic."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_zaya_cca_ingress_v8 import NORM_WEIGHT, PROJECTION_STEM, build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


SHARD_SHA256 = "9665f50da06817d4780822ba4336bcbc789b6af1710e7c3e899dd582d0d18a66"
ROWS = 7


def replay(folder, torch, geometry, load_weights=None):
    rng = torch.Generator().manual_seed(1247)
    graph, config, schema = build_circuit(ROWS, **geometry)
    weights = (load_weights(schema) if load_weights else
               {name: torch.randn(shape, generator=rng).bfloat16() for name, (shape, _) in schema.items()})
    inputs = torch.randn((ROWS, config["embed_dim"]), generator=rng).bfloat16()

    def bits(value):
        return value.contiguous().view(torch.uint16).numpy()

    run, arena, view, _ = compile_checked_weight_graph(
        folder, graph, {name: bits(value) for name, value in weights.items()}, schema, source_config=config,
    )
    view("input", np.uint16)[:] = bits(inputs)
    view("qk_history", np.uint16).fill(0)
    view("v_history", np.uint16).fill(0)
    assert run(arena, len(arena)) == 0
    fp32 = inputs.float()
    normalized = (fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + 1e-5)).bfloat16() * weights[NORM_WEIGHT]
    np.testing.assert_array_equal(view("normalized", np.uint16), bits(normalized))
    results = {}
    for node in graph["block_types"]["block"]["body"]["ops"][1:5]:
        name = node["id"]
        weight = weights[node["weight_refs"]["weight"]]
        oracle = torch.nn.functional.linear(normalized, weight)
        result = view(name, np.uint16).copy()
        results[name] = result
        actual = torch.from_numpy(result).view(torch.bfloat16)
        torch.testing.assert_close(actual.float(), oracle.float(), atol=1e-4, rtol=0.008)
        print(f"{name} exact={np.count_nonzero(result == bits(oracle))}/{result.size} "
              f"max_abs={float((actual.float() - oracle.float()).abs().max()):.9g}")
    def native(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    def conv(input_rows, role, groups):
        name = PROJECTION_STEM + role
        return torch.nn.functional.conv1d(
            input_rows.double().T.unsqueeze(0), weights[name + ".weight"].double(),
            weights[name + ".bias"].double(), groups=groups,
        )[0].T.float().bfloat16()

    joined = torch.cat((native("q"), native("k")), dim=-1)
    padded = torch.nn.functional.pad(joined, (0, 0, 2, 0))
    np.testing.assert_array_equal(view("qk_padded", np.uint16), bits(padded))
    depthwise = conv(padded, "conv_qk_depthwise", padded.shape[-1])
    mixed = conv(depthwise, "conv_qk_grouped", config["num_heads"] + config["num_kv_heads"])
    np.testing.assert_array_equal(view("qk_depthwise", np.uint16), bits(depthwise))
    np.testing.assert_array_equal(view("qk_mixed", np.uint16), bits(mixed))
    delayed = torch.nn.functional.pad(native("v_delayed")[:-1], (0, 0, 1, 0))
    np.testing.assert_array_equal(view("v_mixed", np.uint16), bits(torch.cat((native("v_current"), delayed), dim=-1)))
    np.testing.assert_array_equal(view("qk_next_history", np.uint16), bits(joined[-2:]))
    np.testing.assert_array_equal(view("v_next_history", np.uint16), bits(native("v_delayed")[-1:]))

    # Compile one continuation entry of the same size for both tiles.
    # Its first call consumes a zero prefix; the second consumes the two
    # projected Q/K rows and delayed V exported by the preceding call.
    chunk_graph, chunk_config, chunk_schema = build_circuit(3, **geometry)
    chunk_folder = folder / "continuation"
    chunk_folder.mkdir()
    step, small_arena, small, _ = compile_checked_weight_graph(
        chunk_folder, chunk_graph, {name: bits(value) for name, value in weights.items()},
        chunk_schema, source_config=chunk_config,
    )
    small("qk_history", np.uint16).fill(0)
    small("v_history", np.uint16).fill(0)
    for start in (0, 3):
        stop = start + 3
        small("input", np.uint16)[:] = bits(inputs[start:stop])
        assert step(small_arena, len(small_arena)) == 0
        for name in ("qk_mixed", "v_mixed"):
            np.testing.assert_array_equal(small(name, np.uint16), view(name, np.uint16)[start:stop])
        small("qk_history", np.uint16)[:] = small("qk_next_history", np.uint16)
        small("v_history", np.uint16)[:] = small("v_next_history", np.uint16)

    for name in ("qk_mixed", "v_mixed", "qk_next_history", "v_next_history"):
        results[name] = view(name, np.uint16).copy()
    view("qk_history", np.uint16)[0, -1] = 0x7FC0
    assert run(arena, len(arena)) == -3
    for name in ("qk_mixed", "v_mixed", "qk_next_history", "v_next_history"):
        np.testing.assert_array_equal(view(name, np.uint16), results[name])
    view("qk_history", np.uint16).fill(0)
    view("input", np.uint16)[-1, -1] = 0x7FC0
    assert run(arena, len(arena)) != 0
    for name, before in results.items():
        np.testing.assert_array_equal(view(name, np.uint16), before)
    view("input", np.uint16)[:] = bits(inputs)
    assert run(arena, len(arena)) == 0
    for name, before in results.items():
        np.testing.assert_array_equal(view(name, np.uint16), before)


def test_generated_zaya_cca_ingress(tmp_path):
    torch = pytest.importorskip("torch")
    replay(tmp_path, torch, {"width": 13, "heads": 4, "kv_heads": 2, "head_dim": 6})


def test_released_zaya_cca_layer_zero(tmp_path):
    source = os.environ.get("CK_ZAYA_LAYER0_SHARD")
    if not source:
        pytest.skip("pinned ZAYA base shard is required")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    path = Path(source)
    with path.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == SHARD_SHA256

    def weights(schema):
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            return {name: checkpoint.get_tensor(f"model.layers.0.{name}") for name in schema}

    replay(tmp_path, torch, {}, weights)
