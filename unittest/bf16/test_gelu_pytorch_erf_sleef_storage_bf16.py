#!/usr/bin/env python3
"""Exact PyTorch x86 oracle for BF16 GELU (approximate='none')."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
LIB = ctypes.CDLL(os.environ.get("CK_ENGINE_SO", str(ROOT / "build" / "libckernel_engine.so")))
KERNEL = LIB.gelu_pytorch_erf_sleef_bf16_storage
KERNEL.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]


def main() -> int:
    torch_version = torch.__version__.split("+", 1)[0]
    if not (
        torch_version == "2.8"
        or torch_version.startswith("2.8.")
    ):
        print(
            "SKIP: gelu_pytorch_erf_sleef_bf16_storage is certified "
            f"against PyTorch 2.8 FTZ semantics; installed={torch.__version__}"
        )
        return 0

    if not os.environ.get("CK_SLEEF_LIBRARY"):
        candidate = Path(torch.__file__).resolve().parent / "lib" / "libtorch_cpu.so"
        if not candidate.is_file():
            raise RuntimeError("CK_SLEEF_LIBRARY must identify a library exporting Sleef_expf16_u10")
        os.environ["CK_SLEEF_LIBRARY"] = str(candidate)

    # MXCSR is thread-local. Keep the reference on this thread and build
    # the complete input set with gradual underflow, including subnormals.
    torch.set_num_threads(1)
    if not torch.set_flush_denormal(False):
        raise RuntimeError("cannot control x86 denormal handling")
    rng = np.random.default_rng(29)
    codes = np.arange(1 << 16, dtype=np.uint16)
    exhaustive = (codes.astype(np.uint32) << 16).view(np.float32)
    exhaustive = exhaustive[np.isfinite(exhaustive)]
    if exhaustive.size != 65280:
        raise AssertionError("incomplete finite BF16 input set")
    cases = [
        ("all_finite_bf16", exhaustive),
        ("vision_projector_width", rng.standard_normal((3, 4608), dtype=np.float32) * 3.0),
    ]
    for name, values in cases:
        source = torch.from_numpy(values).to(torch.bfloat16).float().numpy()
        actual = source.copy()
        KERNEL(actual.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), actual.size)
        # Only the independent oracle gets the declared PyTorch 2.8 FTZ
        # mode. The native provider must handle the original bits itself.
        reference = torch.from_numpy(source).to(torch.bfloat16)
        if not torch.set_flush_denormal(True):
            raise RuntimeError("cannot enable the required FTZ mode")
        try:
            expected = torch.nn.functional.gelu(reference).float().numpy()
        finally:
            torch.set_flush_denormal(False)
        mismatch = np.flatnonzero(actual.view(np.uint32) != expected.view(np.uint32))
        if mismatch.size:
            i = int(mismatch[0])
            raise AssertionError(
                f"{name}: {mismatch.size}/{actual.size} mismatches; first={i} "
                f"input={source[i]!r} actual={actual[i]!r} expected={expected[i]!r}"
            )
        print(f"{name}: {actual.size}/{actual.size} byte-exact")
    print("BF16 PyTorch-erf SLEEF GELU storage parity: 2/2 exact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
