"""Compare the two serial prefill providers in separate, single-worker processes."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def emit_outputs():
    default = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"
    lib = ct.CDLL(str(os.environ.get("CK_Q4_BATCH_LIB", default)))
    gemm = lib.gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch
    gemm.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
    gemm.restype = None
    rng = np.random.default_rng(1902)
    # The packed weight cache identifies immutable buffers by their address.
    weights = []
    for rows, cols, depth in [(16, 16, 256), (32, 1024, 1024), (64, 80, 512),
                              (128, 32, 5120), (20, 48, 768), (17, 64, 512),
                              (132, 32, 256), (32, 24, 512)]:
        blocks = depth // 256
        w = rng.integers(256, size=(cols, blocks, 144), dtype=np.uint8)
        weights.append(w)
        w[:, :, :4].view(np.float16)[:] = rng.uniform(-1, 1, (cols, blocks, 2))
        x = rng.integers(256, size=(rows, blocks, 292), dtype=np.uint8)
        x[:, :, :4].view(np.float32)[:] = rng.uniform(-1, 1, (rows, blocks, 1))
        # Force sums above INT16_MAX and below INT16_MIN in adjacent groups.
        w[0, :, 4:] = 255
        qs = x[:, :, 4:260].view(np.int8).reshape(rows, blocks, 16, 16)
        qs[0, :, :2] = 127
        qs[0, :, 2:4] = -128
        x[:, :, 260:].view(np.int16)[:] = qs.sum(axis=-1)
        for bias in (None, rng.standard_normal(cols).astype(np.float32)):
            buf = np.full(rows * cols + 2, np.nan, dtype=np.float32)
            y = buf[1:-1]
            gemm(x.ctypes.data, w.ctypes.data, None if bias is None else bias.ctypes.data,
                 y.ctypes.data, rows, cols, depth)
            assert np.isnan(buf[[0, -1]]).all() and np.isfinite(y).all()
            sys.stdout.buffer.write(y.tobytes())


def test_serial_dispatch():
    def run(enabled, disabled="0"):
        env = dict(os.environ, CK_NUM_THREADS="1", CK_ENABLE_Q4K_SERIAL_PANEL16=enabled,
                   CK_DEBUG_Q4K_PREFILL_DISPATCH="1", CK_ENABLE_Q4K_Q8K_VNNI_FAST="1",
                   CK_DISABLE_Q4K_AVX512_X16_PREFILL=disabled)
        return subprocess.run([sys.executable, __file__], env=env, check=True, capture_output=True)

    original = run("0")
    panel = run("1")
    fallback = run("1", "1")
    assert panel.stdout == original.stdout == fallback.stdout
    marker = b"path=pairwise_serial_panel16 "
    assert marker not in original.stderr and marker not in fallback.stderr
    if os.environ.get("CK_REQUIRE_Q4_SERIAL_PANEL") == "1":
        assert panel.stderr.count(marker) == 10


if __name__ == "__main__":
    emit_outputs()
