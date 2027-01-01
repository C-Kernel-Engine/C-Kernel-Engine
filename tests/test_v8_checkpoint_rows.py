"""Opt-in actual packed rows, a generated projection and an independent GGML oracle."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_q3_k_projection import graph_for, ggml_decode
from version.v8.scripts import convert_gguf_to_bump_v8 as gguf
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

PINS = Path(__file__).parents[1] / "version/v8/reports/low_bit_row_sources.json"
FORMATS = {gguf.GGML_TYPE_IQ1_S: "iq1_s", gguf.GGML_TYPE_IQ1_M: "iq1_m",
           gguf.GGML_TYPE_IQ2_XXS: "iq2_xxs"}


@pytest.mark.parametrize("source", json.loads(PINS.read_bytes()), ids=lambda s: s["file"])
def test_checkpoint_rows(source, ggml_decode, tmp_path):
    root = os.environ.get("CK_GGUF_ROW_DIR")
    if not root:
        pytest.skip("point CK_GGUF_ROW_DIR at pinned GGUF files or their verified slices")
    directory = Path(root)
    cached = directory / source["sha256"]
    if cached.is_file():
        data = cached.read_bytes()
    else:
        with (directory / source["file"]).open("rb") as f:
            f.seek(source["offset"])
            data = f.read(source["nbytes"])
    assert hashlib.sha256(data).hexdigest() == source["sha256"]
    dtype = FORMATS[source["ggml_type"]]
    rows, width = source["rows"], source["dimensions"][0]
    assert len(data) == rows * gguf.ggml_row_bytes(source["ggml_type"], width)
    packed = np.frombuffer(data, dtype=np.uint8).copy()
    graph, config, schema = graph_for(3, width, rows)
    op, = graph["block_types"]["block"]["body"]["ops"]
    op["op"] = f"linear_rows_{dtype}_checked"
    op["kernel"] = op["op"] + "_f32"
    op["params"]["call_constants"]["weight_bytes"] = len(data)
    schema["projection.weight"] = ([rows, width], dtype.upper())
    run, arena, view, loaded = compile_checked_weight_graph(
        tmp_path, graph, {"projection.weight": packed}, schema, source_config=config)
    x = np.random.default_rng(744).integers(-128, 128, (3, width)).astype(np.float32) / 128
    dense = ggml_decode(packed, (rows, width), dtype)
    expected = (x.astype(np.float64) @ dense.astype(np.float64).T).astype(np.float32)
    view("input")[:] = x
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), expected)
