"""Independent scalar reference for native position encoding."""
import subprocess
from pathlib import Path

import numpy as np

V8 = Path(__file__).resolve().parents[1] / "version/v8"


def test_position_angle_rounding(tmp_path):
    """An ARM atanf rounding difference moved an INT8 emission by one frame."""
    import ctypes
    import math

    lib = tmp_path / "position.so"
    subprocess.run(["cc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-Iinclude",
                    "src/kernels/sequence_tensor_kernels.c", "-o", str(lib), "-lm"],
                   check=True, cwd=V8.parents[1])
    position = ctypes.CDLL(str(lib)).tensor_log_position_f32_checked
    position.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    rows = np.empty((255, 48), dtype=np.float32)
    assert position(rows.ctypes.data, rows.size, rows.shape[1]) == 0
    f = np.float32
    root = f(math.sqrt(48))
    for offset in (-124, -51, 51, 124):
        x = root * (f(math.log(f(abs(offset) + root))) - f(math.log(root)))
        ratio = f(math.copysign(x, offset)) / (f(48) / f(math.tau))
        angle = f(math.atan(ratio))
        expected = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
        np.testing.assert_array_equal(rows[offset + 127, :2], expected)
