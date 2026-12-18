"""Execute table GELU with disjoint workers, preserving serial stored bits."""
import ctypes
import os
import platform
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class GGMLGeluParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc"):
            print("TEST SKIPPED: requires GCC")
            raise unittest.SkipTest("requires GCC")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.threads = min(4, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                          else (os.cpu_count() or 1))
        cls.output = Path(cls.tmp.name) / "gelu.so"
        source = '#include "' + str(ROOT / 'src/kernels/gelu_kernels.c') + '"\n' + r'''
#include <stdatomic.h>
#define EXPORT __attribute__((visibility("default")))
static int width = 1;
int ck_get_num_threads(void) { return width; }
int ck_get_physical_cores(void) { return 4; }
EXPORT void configure(int n) {
    ck_threadpool_global_destroy();
    width = n;
    setenv("CK_NUM_THREADS", "4", 1);
    setenv("CK_THREADPOOL_CAPACITY", "4", 1);
}
EXPORT void reference(float *data, size_t n) { gelu_ggml_serial(data, n); }
EXPORT void backend(int external) {
    pthread_once(&ck_gelu_ggml_runtime_once, ck_gelu_ggml_runtime_init);
    pthread_once(&ck_gelu_ggml_table_once, ck_gelu_ggml_table_init);
    /* Exercise the bound-table branch without depending on an installed oracle. */
    ck_gelu_runtime_table_f16 = ck_gelu_ggml_table_f16;
    ck_gelu_runtime_fp32_to_fp16 = ggml_fp32_to_fp16;
    ck_gelu_runtime_fp16_to_fp32 = ggml_fp16_to_fp32;
    ck_gelu_runtime_ready = external;
}
EXPORT uint64_t execute(float *data, size_t n) {
    ck_threadpool_t *pool = ck_threadpool_global();
    ck_threadpool_profile_reset(pool);
    gelu_ggml_inplace(data, n);
    ck_threadpool_profile_t profile;
    ck_threadpool_profile_snapshot(pool, &profile);
    return profile.dispatch_count;
}
EXPORT void reference_geglu(const float *input, float *out, int rows, int dim) {
    for (int t = 0; t < rows; ++t) {
        const float *row = input + (size_t)t * dim * 2;
        for (int d = 0; d < dim; ++d) {
            const float gate = row[d], up = row[dim + d];
            float value = gate;
            gelu_ggml_native_inplace(&value, 1);
            out[(size_t)t * dim + d] = gate <= -10.0f ? 0.0f : value * up;
        }
    }
}
EXPORT uint64_t execute_geglu(const float *input, float *out, int rows, int dim) {
    ck_threadpool_t *pool = ck_threadpool_global();
    ck_threadpool_profile_reset(pool);
    geglu_forward_ggml_native(input, out, rows, dim);
    ck_threadpool_profile_t profile;
    ck_threadpool_profile_snapshot(pool, &profile);
    return profile.dispatch_count;
}
typedef struct { float *data; size_t n; atomic_int bad; } outer_args;
static void outer(int ith, int nth, void *opaque) {
    outer_args *args = opaque;
    if (!ck_threadpool_in_dispatch(ck_threadpool_global()))
        atomic_store(&args->bad, 1);
    gelu_ggml_inplace(args->data + (size_t)ith * args->n, args->n);
}
EXPORT int nested(float *data, size_t n) {
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_threadpool_in_dispatch(pool)) return 2;
    outer_args args = {.data = data, .n = n};
    atomic_init(&args.bad, 0);
    ck_threadpool_profile_reset(pool);
    ck_threadpool_dispatch_n(pool, width, outer, &args);
    ck_threadpool_profile_t p;
    ck_threadpool_profile_snapshot(pool, &p);
    return atomic_load(&args.bad) || p.dispatch_count != 1 || ck_threadpool_in_dispatch(pool);
}
'''
        subprocess.run([
            "gcc", "-x", "c", "-", str(ROOT / "src/ck_threadpool.c"),
            "-shared", "-fPIC", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-ffunction-sections", "-fdata-sections", "-fvisibility=hidden",
            "-Wl,--gc-sections", "-I" + str(ROOT / "include"),
            "-pthread", "-lm", "-ldl", "-o", str(cls.output),
        ], input=source, text=True, capture_output=True, check=True, timeout=120)
        cls.lib = ctypes.CDLL(str(cls.output))
        cls.lib.configure.argtypes = [ctypes.c_int]
        cls.lib.backend.argtypes = [ctypes.c_int]
        cls.lib.reference.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        cls.lib.execute.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        cls.lib.execute.restype = ctypes.c_uint64
        for name in ("reference_geglu", "execute_geglu"):
            getattr(cls.lib, name).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        cls.lib.execute_geglu.restype = ctypes.c_uint64
        cls.addClassCleanup(cls.lib.configure, 1)

    @unittest.skipUnless(platform.machine().lower() in ("x86_64", "amd64"), "requires x86 GCC")
    def test_compile_avx512f_without_dq(self):
        # A compile-only probe also works on hosts that cannot execute AVX-512.
        subprocess.run([
            "gcc", "-O2", "-mavx512f", "-mno-avx512dq", "-I", str(ROOT / "include"),
            "-I", str(ROOT / "src"), "-c", str(ROOT / "src/kernels/gelu_kernels.c"),
            "-o", str(Path(self.tmp.name) / "gelu_avx512f.o"),
        ], check=True)

    def test_bits_guards_tails_and_dispatch(self):
        self.lib.backend(0)
        rng = np.random.default_rng(1127)
        special = np.array([-np.inf, -10, -0., 0., 10, np.inf, np.nan,
                            -1.00048828125, 1.00048828125], dtype=np.float32)
        for threads in range(1, self.threads + 1):
            self.lib.configure(threads)
            for n in (0, 1, 19, 65535, 65536, 65537, 131079):
                with self.subTest(threads=threads, n=n):
                    storage = np.full(n + 32, -9182.25, dtype=np.float32)
                    data = storage[16:-16]
                    data[:] = rng.uniform(-11, 11, n).astype(np.float32)
                    data[:min(n, len(special))] = special[:min(n, len(special))]
                    expected = data.copy()
                    self.lib.reference(expected.ctypes.data, n)
                    calls = self.lib.execute(data.ctypes.data, n)
                    np.testing.assert_array_equal(data.view(np.uint32), expected.view(np.uint32))
                    self.assertEqual(calls, int(threads > 1 and n >= 65536))
                    self.assertTrue(np.all(storage[:16] == -9182.25))
                    self.assertTrue(np.all(storage[-16:] == -9182.25))
        self.assertEqual(self.lib.execute(None, 65536), 0)

    def test_all_fp16_inputs_and_repeated_calls(self):
        self.lib.backend(0)
        original = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
        expected = original.copy()
        self.lib.reference(expected.ctypes.data, expected.size)
        self.lib.configure(self.threads)
        for _ in range(3):
            actual = original.copy()
            self.assertEqual(self.lib.execute(actual.ctypes.data, actual.size), int(self.threads > 1))
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_bound_table_backend_uses_identical_bytes(self):
        self.lib.backend(1)
        self.lib.configure(self.threads)
        try:
            data = np.linspace(-12, 12, 131079, dtype=np.float32)
            expected = data.copy()
            self.lib.reference(expected.ctypes.data, expected.size)
            self.assertEqual(self.lib.execute(data.ctypes.data, data.size), int(self.threads > 1))
            np.testing.assert_array_equal(data.view(np.uint32), expected.view(np.uint32))
        finally:
            self.lib.backend(0)

    def test_native_geglu_dispatch_and_compaction_match_legacy(self):
        self.lib.configure(self.threads)
        rng = np.random.default_rng(1223)
        for rows, dim in ((1, 10240), (7, 1024), (17, 3977), (128, 10240)):
            with self.subTest(rows=rows, dim=dim):
                x = rng.uniform(-12, 12, (rows, 2 * dim)).astype(np.float32)
                x[0, :7] = [-np.inf, -10.0, -0.0, 0.0, 10.0, np.inf, np.nan]
                x[0, dim:dim+4] = [np.nan, -np.inf, -1.0, np.nan]
                expected = np.empty((rows, dim), dtype=np.float32)
                actual = np.empty_like(expected)
                self.lib.reference_geglu(x.ctypes.data, expected.ctypes.data, rows, dim)
                calls = self.lib.execute_geglu(x.ctypes.data, actual.ctypes.data, rows, dim)
                expected_calls = int(self.threads > 1 and rows > 1 and rows * dim >= 65536)
                self.assertEqual(calls, expected_calls)
                self.assertEqual(actual.tobytes(), expected.tobytes())

                for offset in (0, 1):
                    a, b = x.ravel().copy(), x.ravel().copy()
                    self.lib.reference_geglu(a.ctypes.data, a.ctypes.data + offset * 4, rows, dim)
                    self.assertEqual(self.lib.execute_geglu(
                        b.ctypes.data, b.ctypes.data + offset * 4, rows, dim), 0)
                    self.assertEqual(a.tobytes(), b.tobytes())

    def test_nested_main_and_worker_callbacks_do_not_redispatch(self):
        code = r'''
import ctypes, sys, os
import numpy as np
lib = ctypes.CDLL(sys.argv[1])
threads = min(4, len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1))
lib.configure(threads)
for name in ('nested', 'reference'):
    getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_size_t]
n = 65539
x = np.linspace(-11, 11, threads*n, dtype=np.float32)
expected = x.copy()
lib.reference(expected.ctypes.data, expected.size)
assert lib.nested(x.ctypes.data, n) == 0
np.testing.assert_array_equal(x.view(np.uint32), expected.view(np.uint32))
'''
        import sys
        subprocess.run([sys.executable, "-c", code, str(self.output)], check=True,
                       capture_output=True, timeout=30, cwd=self.tmp.name)


if __name__ == "__main__":
    unittest.main()
