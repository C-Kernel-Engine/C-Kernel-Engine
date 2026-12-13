"""Input gradients through frozen FP16 and Q4_K projections against autograd."""
import ctypes as ct
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from q4_k_quantize import quantize_q4_k_row


def main():
    ck = ct.CDLL(str((ROOT / os.getenv("CK_BUILD_DIR", "build") / "libckernel_engine.so").resolve()))
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    for m, k, tokens in ((17, 256, 1), (65, 512, 7), (32, 768, 16)):
        weights = rng.standard_normal((m, k), dtype=np.float32) / np.float32(k ** .5)
        dy = rng.standard_normal((tokens, m), dtype=np.float32)
        for fmt in ("f16", "q4_k"):
            if fmt == "f16":
                packed = weights.astype(np.float16)
                decoded = packed.astype(np.float32)
                fn = ck.gemm_f16_backward
            else:
                packed = np.frombuffer(quantize_q4_k_row(weights), dtype=np.uint8)
                decoded = np.full_like(weights, np.nan)
                ck.dequant_q4_k_row.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
                ck.dequant_q4_k_row.restype = None
                ck.dequant_q4_k_row(packed.ctypes.data, decoded.ctypes.data, weights.size)
                fn = ck.gemv_q4_k_backward
            x = torch.zeros((tokens, k), dtype=torch.float64, requires_grad=True)
            (x @ torch.from_numpy(decoded).double().T).backward(torch.from_numpy(dy).double())
            expected = x.grad.numpy()
            fn.restype = None
            fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * (3 if fmt == "f16" else 2)
            actual = np.full((tokens, k), np.nan, dtype=np.float32)
            for repeat in range(2):
                actual.fill(np.nan)
                if fmt == "f16":
                    fn(actual.ctypes.data, packed.ctypes.data, dy.ctypes.data, m, tokens, k)
                else:
                    for row in range(tokens):
                        fn(actual[row].ctypes.data, packed.ctypes.data, dy[row].ctypes.data, m, k)
                if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                    raise ValueError(f"nonfinite {fmt} input gradient")
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
                if repeat:
                    np.testing.assert_array_equal(actual.view(np.uint32), first)
                else:
                    first = actual.view(np.uint32).copy()
            print(f"{fmt} M={m} K={k} tokens={tokens} dX max_abs={np.max(np.abs(actual-expected)):.3g}")


if __name__ == "__main__":
    main()
