"""Check the entire Q8_K activation ABI, including signed ties and block sums."""
import ctypes as ct
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np


def test_vector_pack():
    default = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"
    lib = ct.CDLL(str(os.environ.get("CK_Q4_BATCH_LIB", default)))
    rng = np.random.default_rng(12)
    with patch.dict(os.environ, CK_ENABLE_Q8K_VECTOR_PACK="1"):
        for case in range(8):
            x = rng.uniform(-1, 1, (8192, 256)).astype(np.float32)
            if case == 1:
                x[:, :2] = [1, -1]
            elif case == 2:
                x[:, 20:22] = [-1, 1]
            elif case == 3:
                x = np.ldexp(x, rng.integers(-145, 127, (len(x), 1))).astype(np.float32)
            elif case == 4:
                x[:] = rng.integers(-126, 126, x.shape) + .5
                x[:, 0] = 127
            elif case == 5:
                x[:] = 0
            elif case == 6:
                x.view(np.uint32)[:] = rng.integers(0, 2**32, x.shape, dtype=np.uint32)
            elif case == 7:
                x[:, 16:18] = [np.inf, np.nan]
            outputs = []
            for fn in [lib.quantize_row_q8_k_ref, lib.quantize_row_q8_k_avx512]:
                out = np.empty((len(x), 292), dtype=np.uint8)
                fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
                fn.restype = None
                fn(x.ctypes.data, out.ctypes.data, x.size)
                outputs.append(out)
            np.testing.assert_array_equal(*outputs, err_msg=f"case {case}")


if __name__ == "__main__":
    test_vector_pack()
