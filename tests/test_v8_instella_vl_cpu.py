"""Geometry and prefix ordering for the bounded Instella CPU host."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "version/v8/scripts"))
from run_instella_vl_cpu_v8 import GRID, MEAN, STD, WIDTH, bridge, image_tiles


class InstellaHostTests(unittest.TestCase):
    def test_overview_and_centered_tile_are_distinct(self):
        image = Image.new("RGB", (224, 112), (255, 0, 0))
        pixels, grid = image_tiles(image, [(336, 336), (672, 336)])
        self.assertEqual(grid, (1, 1))
        self.assertEqual(pixels.shape, (2, 3, 336, 336))
        red = (np.array([1, 0, 0], dtype=np.float32) - MEAN) / STD
        black = -MEAN / STD
        np.testing.assert_array_equal(pixels[0, :, 0, 0], red)
        np.testing.assert_array_equal(pixels[1, :, 0, 0], black)
        np.testing.assert_array_equal(pixels[1, :, 168, 0], red)

    def test_bridge_reorders_tiles_and_inserts_row_separator(self):
        projected = np.empty((3, GRID * GRID, WIDTH), np.float32)
        projected[0] = -1
        for tile in range(2):
            for row in range(GRID):
                projected[tile + 1, row * GRID:(row + 1) * GRID] = tile * 100 + row
        newline = np.full(WIDTH, -2, dtype=np.float32)
        actual = bridge(projected, newline, (672, 336), (2, 1))
        self.assertEqual(actual.shape, (GRID * GRID + GRID * (2 * GRID + 1), WIDTH))
        self.assertTrue((actual[:GRID * GRID] == -1).all())
        rows = actual[GRID * GRID:].reshape(GRID, 2 * GRID + 1, WIDTH)
        for row in range(GRID):
            self.assertTrue((rows[row, :GRID] == row).all())
            self.assertTrue((rows[row, GRID:2 * GRID] == 100 + row).all())
            np.testing.assert_array_equal(rows[row, -1], newline)

    def test_bridge_unpads_and_rejects_missing_tile(self):
        projected = np.zeros((2, GRID * GRID, WIDTH), np.float32)
        projected[1] = np.repeat(np.arange(GRID), GRID)[:, None]
        newline = np.ones(WIDTH, np.float32)
        out = bridge(projected, newline, (224, 112), (1, 1))
        self.assertEqual(out.shape, (876, WIDTH))
        self.assertEqual(out[576, 0], 6)
        self.assertEqual(out[-2, 0], 17)
        with self.assertRaisesRegex(ValueError, "tile/newline shape"):
            bridge(projected[:1], newline, (224, 112), (1, 1))

    @unittest.skipUnless(
        os.getenv("CK_INSTELLA_VL_CHECKPOINT"), "requires Instella-VL-1B weights"
    )
    def test_standalone_color_replay(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            image = folder / "red.png"
            Image.new("RGB", (224, 224), "red").save(image)
            for name in ("host", "native"):
                subprocess.run(
                    [
                        sys.executable,
                        str(root / "version/v8/scripts/run_instella_vl_cpu_v8.py"),
                        "--checkpoint",
                        os.environ["CK_INSTELLA_VL_CHECKPOINT"],
                        "--engine",
                        str(root / "build/libckernel_engine.so"),
                        "--image",
                        str(image),
                        "--prompt",
                        "What color is the image? Answer in one word.",
                        "--threads",
                        "4",
                        "--max-tokens",
                        "5",
                        "--expect-answer",
                        "red",
                        "--report",
                        str(folder / (name + ".json")),
                        "--generated-vision-dir",
                        str(folder / name),
                        *(
                            ["--standalone"]
                            if name == "native"
                            else ["--prefix-out", str(folder / "prefix.npy")]
                        ),
                    ],
                    check=True,
                )
            host, native = [
                json.loads((folder / (name + ".json")).read_text())
                for name in ("host", "native")
            ]
            self.assertEqual(host["tokens"], [10252, 50279])
            self.assertEqual(native["tokens"], host["tokens"])
            self.assertTrue(native["stopped"])
            prefix = np.load(folder / "prefix.npy")
            self.assertEqual(prefix.shape, (1176, WIDTH))
            self.assertEqual(
                (folder / "native/prefix.f32").read_bytes(), prefix.tobytes()
            )
            # Reject a truncated bundle before running the first stage.
            (folder / "native/request.bin").write_bytes(b"")
            result = subprocess.run(["./instella"], cwd=folder / "native")
            self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
