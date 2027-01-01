"""Independent byte-level checks for the generated masked replacement tile."""
import ctypes
import json
from pathlib import Path
import subprocess

import numpy as np

from tests.masked_rgba_oracle import reference
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

ROOT = Path(__file__).resolve().parents[1]


def test_generated_masked_rgba(tmp_path):
    graph = json.loads((ROOT / "version/v8/circuits/masked_rgba8.json").read_text())
    run, arena, view, library = compile_checked_weight_graph(
        tmp_path, graph, {}, {}, source_config=graph["config"])
    a, b, mask, output = (view(key, np.uint8) for key in ("original", "candidate", "mask", "output"))
    # One tile plus the shared planner scratch reserve. Pixels are not tokens.
    assert len(arena) <= 1280 * 1024
    rng = np.random.default_rng(35)
    for tile in (a, b):
        tile[:] = rng.integers(256, size=tile.shape, dtype=np.uint8)
    mask[:] = np.arange(mask.size) % 256
    a[:256, 3] = 0
    b[128:512, 3] = 0
    # Equal contributions at unequal opacity. A half integer rounds up.
    a[513], b[513], mask[513] = [0, 2, 254, 1], [1, 3, 255, 254], 1
    expected = reference(a, b, mask)
    output.fill(71)
    assert run(arena, len(arena) - 1) != 0
    assert np.all(output == 71)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, expected)
    protected = a[mask == 0].copy()
    for _ in range(100):
        a[:] = output
        assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output[mask == 0], protected)
    np.testing.assert_array_equal(output[mask == 255], b[mask == 255])
    a[:] = b
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, b)

    # All 2**24 combinations of both alpha bytes and mask coverage.
    a[:, :3] = 255 - b[:, :3]
    a[:, 3], b[:, 3] = np.indices((256, 256), dtype=np.uint8).reshape(2, -1)
    for coverage in range(256):
        mask.fill(coverage)
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(output, reference(a, b, mask), err_msg=f"mask={coverage}")


def test_invalid_spans_fail_before_write(tmp_path):
    so = tmp_path / "checked.so"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                    ROOT / "src/kernels/image_masked_replace_rgba8_checked.c", "-o", so], check=True)
    fn = ctypes.CDLL(str(so)).ck_image_masked_replace_rgba8_checked
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 5
    data = np.arange(26, dtype=np.uint8)
    before = data.copy()
    args = [data.ctypes.data + offset for offset in (0, 8, 16, 18)] + [8, 8, 2, 8, 2]
    for i in range(9):
        for bad in (0, -1, args[3] - 1) if i < 4 else (0, -1, args[i] + 1, args[i] - 1):
            invalid = args.copy()
            invalid[i] = bad
            assert fn(*invalid) != 0
            np.testing.assert_array_equal(data, before)
    assert fn(*args) == 0
    np.testing.assert_array_equal(data[18:].reshape(2, 4),
                                  reference(before[:8].reshape(2, 4), before[8:16].reshape(2, 4), before[16:18]))
