"""Compare the serial Q8_0 experiment bit for bit with the existing x4 route."""
import ctypes as ct
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def test_serial_panel():
    default = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"
    lib = ct.CDLL(str(os.environ.get("CK_Q8_PANEL_LIB", default)))
    gemm = lib.gemm_nt_q8_0_q8_0
    gemv = lib.gemv_q8_0_q8_0_x4
    gemm.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
    gemv.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2
    gemm.restype = gemv.restype = None
    panel = getattr(lib, "ck_q8_try_serial_panel", None)
    if os.environ.get("CK_REQUIRE_Q8_PANEL") == "1":
        # The panel is private to GEMM. Exercise it directly via the same
        # implementation in a test-only library without adding a public ABI.
        symbols = subprocess.check_output(["nm", "--defined-only", lib._name], text=True)
        assert any(line.split()[-1].split(".")[0] == "ck_q8_try_serial_panel"
                   for line in symbols.splitlines() if line.strip()), "expected an unstripped panel build"
        root = default.parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "panel.so"
            subprocess.run(["cc", "-O3", "-march=native", "-shared", "-fPIC",
                            "-I" + str(root / "include"), str(root / "tests/q8_serial_panel_probe.c"),
                            "-o", str(so)], check=True)
            panel = ct.CDLL(str(so)).probe_q8_serial_panel
    if panel:
        panel.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3
        panel.restype = ct.c_int

    rng = np.random.default_rng(1913)
    for m, n, k in [(4, 8, 32), (16, 8, 32), (20, 24, 96), (32, 64, 1024),
                    (128, 64, 2048), (17, 16, 512), (32, 17, 512), (16, 8, 2080),
                    (32, 48, 3072), (16, 8, 3104)]:
        def blocks(rows):
            data = rng.integers(-127, 128, (rows, k // 32, 34), dtype=np.int8)
            data[:, :, :2].view(np.float16)[:] = rng.uniform(-1, 1, (rows, k // 32, 1))
            return data

        a, w = blocks(m), blocks(n)
        w[0, 0, 2] = -128
        for last in (127, -128):
            a[-1, -1, -1] = last
            expected = np.empty((m, n), dtype=np.float32)
            for dst, src in zip(expected, a):
                gemv(dst.ctypes.data, w.ctypes.data, src.ctypes.data, n, k)
            guarded = np.full(m * n + 2, np.nan, dtype=np.float32)
            out = guarded[1:-1].reshape(m, n)
            if panel:
                taken = panel(a.ctypes.data, w.ctypes.data, out.ctypes.data, m, n, k)
                debug = os.environ.get("CK_DEBUG_Q8_0_Q8_0_REF") == "1"
                assert taken == (m >= 16 and m % 4 == n % 8 == 0 and k <= 3072
                                 and last != -128 and not debug)
                if taken:
                    np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
                else:
                    assert np.isnan(guarded).all()
            for bias in (None, rng.standard_normal(n).astype(np.float32)):
                out.fill(np.nan)
                gemm(a.ctypes.data, w.ctypes.data, None if bias is None else bias.ctypes.data,
                     out.ctypes.data, m, n, k)
                assert np.isnan(guarded[[0, -1]]).all()
                ref = expected if bias is None else expected + bias
                np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))


if __name__ == "__main__":
    test_serial_panel()
