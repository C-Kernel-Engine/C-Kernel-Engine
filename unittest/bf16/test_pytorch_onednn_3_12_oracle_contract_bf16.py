"""Exercise the pinned provider in a subprocess because unavailable builds abort."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def run():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lib = ct.CDLL(
        str(ROOT / os.getenv("CK_BUILD_DIR", "build") / "libckernel_engine.so")
    )
    fn = lib.gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_workspace
    fn.restype = None
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3 + [ct.c_void_p, ct.c_size_t] * 3
    m, n, k = 1, 256, 6144
    rng = np.random.default_rng(513)
    # Integer inputs keep the products and sums exactly representable before BF16 storage.
    a = rng.integers(-3, 4, (m, k)).astype(np.float32)
    w = rng.integers(-3, 4, (n, k)).astype(np.float32)
    bias = rng.integers(-7, 8, n).astype(np.float32)
    packed = (w.view(np.uint32) >> 16).astype(np.uint16)
    out = np.full((m, n), np.nan, np.float32)
    work = [np.zeros(count, np.uint16) for count in (m * k, m * n, n)]
    fn(
        a.ctypes.data,
        packed.ctypes.data,
        bias.ctypes.data,
        out.ctypes.data,
        m,
        n,
        k,
        *[p for buf in work for p in (buf.ctypes.data, buf.nbytes)],
    )
    bits = (a @ w.T + bias).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    np.testing.assert_array_equal(out, rounded.view(np.float32))
    print("BF16 oneDNN 3.12 numerical replay passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect-unavailable", action="store_true")
    if parser.parse_args().expect_unavailable:
        result = subprocess.run(
            [sys.executable, __file__], capture_output=True, text=True
        )
        if (
            result.returncode != -6
            or "selected without USE_ONEDNN=1" not in result.stderr
        ):
            raise SystemExit(
                "expected rejection of missing oneDNN backend: " + result.stderr
            )
        print("Unsupported provider rejected. Numerical replay unverified.")
    else:
        run()
