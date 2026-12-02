"""Generated connector projection checks for the pinned Granite Docling V2 500M."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_unlimited_ocr_clip import bits, fp32
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.granite_docling_connector_v8 import granite_docling_connector_projection_circuit


ROUTES = (("coarse", 4), ("fine", 2))
ASSET_HASH = {
    "coarse": "7f9d089fd4a0c805236fc5254fc3be2913989ecda14a81db6b16505712cc5974",
    "fine": "66caeaacfd00b674526fd64d45381a44a700531128f4c55c26c4a5850bc9c7c0",
}


def build(folder, route, shape, weight):
    graph = granite_docling_connector_projection_circuit(route, *shape)
    output_width, k = weight.shape
    rows = graph["activation_buffers"]["projected"]["shape"][0]
    name = f"model.vision_model.connector.{route}.projection.weight"
    return compile_checked_weight_graph(
        folder, graph, {name: weight}, {name: ([output_width, k], "BF16")},
        source_config={"num_layers": 1, "embed_dim": output_width, "head_dim": output_width,
                       "intermediate_size": k, "num_heads": 1, "num_kv_heads": 1,
                       "context_length": rows, "max_seq_len": rows,
                       "activation_buffer_dtypes": dict.fromkeys(graph["activation_buffers"], "bf16")},
    )


@pytest.mark.parametrize("route,factor", ROUTES)
def test_generated_connector_projection_preserves_publisher_order(tmp_path, route, factor):
    h, w, c = 4, 8, 2
    src = np.arange(h*w*c).reshape(h, w, c)
    packed = np.array([src[y:y+factor, x:x+factor].ravel()
                       for y in range(0, h, factor) for x in range(0, w, factor)])
    weight = np.zeros((2, factor*factor*c))
    weight[0, c] = 1
    weight[1, factor*c] = 1
    fn, arena, view, _ = build(tmp_path, route, (h, w, c, 2), bits(weight))
    view("normalized", np.uint16)[:] = bits(src.reshape(-1, c))
    assert fn(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("packed", np.uint16), bits(packed))
    expected = bits(packed @ weight.T)
    np.testing.assert_array_equal(view("projected", np.uint16), expected)
    view("normalized", np.uint16)[-1, -1] = 0x7f80
    assert fn(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("projected", np.uint16), expected)


@pytest.mark.parametrize("route,factor", ROUTES)
def test_released_connector_projection(tmp_path, route, factor):
    directory = os.environ.get("CK_GRANITE_DOCLING_CONNECTOR_ASSETS")
    if not directory:
        pytest.skip("optional pinned connector projection weights not configured")
    torch = pytest.importorskip("torch")
    raw = (Path(directory) / f"{route}.bf16").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ASSET_HASH[route]
    k = 768 * factor * factor
    weights = np.frombuffer(raw, dtype="<u2").astype(np.uint16).reshape(1024, k)
    gen = torch.Generator().manual_seed(1383)
    x = (torch.randint(-16, 17, (1, 32, 32, 768), generator=gen) / 16).bfloat16()
    # GraniteDoclingConnectorPath.pixel_shuffle in transformers e742ccf13.
    packed = x.view(1, 32, 32//factor, 768*factor).permute(0, 2, 1, 3)
    packed = packed.reshape(1, 32//factor, 32//factor, k).permute(0, 2, 1, 3).reshape(-1, k)
    expected = torch.nn.functional.linear(packed, torch.from_numpy(weights).view(torch.bfloat16))
    fn, arena, view, _ = build(tmp_path, route, (32, 32, 768, 1024), weights)
    view("normalized", np.uint16)[:] = x.reshape(-1, 768).view(torch.uint16).numpy()
    assert fn(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("packed", np.uint16), packed.view(torch.uint16).numpy())
    actual = fp32(view("projected", np.uint16))
    oracle = expected.float().numpy()
    delta = actual.astype(np.float64) - oracle
    print(f"{route}: {len(actual)} rows, max_abs={np.abs(delta).max():.9g}, rmse={np.sqrt(np.mean(delta**2)):.9g}")
    np.testing.assert_allclose(actual, oracle, rtol=0.01, atol=0.001)


def test_connector_rejects_unresolved_or_partial_tiles():
    with pytest.raises(ValueError, match="coarse or fine"):
        granite_docling_connector_projection_circuit("auto")
    with pytest.raises(ValueError, match="tile geometry"):
        granite_docling_connector_projection_circuit("coarse", 30)
