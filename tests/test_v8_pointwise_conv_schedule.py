import ctypes as C
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags


ROOT = Path(__file__).resolve().parents[1]


class Profile(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in ('calls', 'total', 'main', 'wait')]


class PointwiseConvTests(unittest.TestCase):
    @patch("platform.machine", return_value="x86_64")
    def test_checked_avx2_fma_target_requires_both_features(self, _machine):
        with patch.object(Path, 'read_text', return_value='flags : avx2 fma\nflags : avx2\n'):
            self.assertEqual(checked_target_flags('avx2'), ('-march=x86-64', '-mavx2'))
            with self.assertRaisesRegex(ValueError, 'AVX2_FMA'):
                checked_target_flags('avx2_fma')
        with patch.object(Path, 'read_text', return_value='flags : avx2 fma\n'):
            self.assertEqual(checked_target_flags('avx2_fma'), ('-march=x86-64', '-mavx2', '-mfma'))

    def test_grouped_tails_and_thread_override(self):
        targets = [()]
        for target in ('avx2_fma', 'avx512_vnni'):
            try:
                targets.append(checked_target_flags(target))
            except ValueError:
                pass
        threads = 2 if not hasattr(os, 'sched_getaffinity') or len(os.sched_getaffinity(0)) >= 2 else 1
        for flags in targets:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                symbols = ('audio_conv2d_whc_grouped_f32', 'ck_set_num_threads', 'ck_threadpool_global',
                           'ck_threadpool_profile_reset', 'ck_threadpool_profile_snapshot',
                           'ck_threadpool_global_destroy', 'leaky_relu_strided_f32_checked')
                exports = root/'exports.map'
                exports.write_text('{ global: ' + '; '.join(symbols) + '; local: *; };')
                so = root/'conv.so'
                subprocess.run(['cc', '-std=gnu11', '-O2', '-ffp-contract=off', *flags, '-shared', '-fPIC',
                    '-ffunction-sections', '-Wl,--gc-sections', '-Wl,--no-undefined',
                    f'-Wl,--version-script={exports}', '-I', str(ROOT/'include'),
                    *[str(ROOT/name) for name in ('src/kernels/audio_kernels.c', 'src/kernels/strided_unary_checked.c',
                                                  'src/ck_threadpool.c',
                                                  'src/ckernel_strict.c')],
                    '-lm', '-lpthread', '-ldl', '-o', str(so)], check=True, capture_output=True)
                lib = C.CDLL(str(so))
                conv = lib.audio_conv2d_whc_grouped_f32
                pointer = C.POINTER(C.c_float)
                self.check_relu(lib, pointer)
                conv.argtypes = [pointer]*4 + [C.c_int]*11
                lib.ck_set_num_threads.argtypes = [C.c_int]
                lib.ck_threadpool_global.restype = C.c_void_p
                lib.ck_threadpool_profile_reset.argtypes = [C.c_void_p]
                lib.ck_threadpool_profile_snapshot.argtypes = [C.c_void_p, C.POINTER(Profile)]
                lib.ck_set_num_threads(threads)
                try:
                    with patch.dict(os.environ, CK_THREADPOOL_CAPACITY=str(threads)):
                        pool = lib.ck_threadpool_global()
                    geometries = [(5, 3, 1, 1, False), (17, 3, 1, 1, True), (43, 3, 1, 1, False)]
                    geometries += [(w, 7, 3, 2, w % 2 == 0) for w in (17, 18, 19, 33, 34)]
                    cases = [(*g, 14, 18, 2, g[2]//2) for g in geometries]
                    cases += [(w, h, 3, stride, True, ic, oc, ic, pad)
                              for w, h in ((17,7),(18,7),(33,1),(34,2),(35,9),(66,5),(129,7))
                              for stride in (1,2) for ic,oc in ((1,3),(3,3),(3,6))
                              for pad in (0,1) if min(w,h)+2*pad >= 3]
                    for width, height, kernel, stride, biased, ic, oc, groups, padding in cases:
                        ow = (width + 2*padding - kernel)//stride + 1
                        oh = (height + 2*padding - kernel)//stride + 1
                        plane, out_plane = width*height, ow*oh
                        pixels = (C.c_float*(ic*plane))(*((i % 47 - 23)/81 for i in range(ic*plane)))
                        count = oc*(ic//groups)*kernel*kernel
                        weights = (C.c_float*count)(*((i % 19 - 9)/29 for i in range(count)))
                        bias = (C.c_float*oc)(*(i/123 for i in range(oc))) if biased else None
                        expected, actual = (C.c_float*(oc*out_plane))(), (C.c_float*(oc*out_plane))()
                        dims = (width, height, ic, oc, kernel, kernel, stride, stride, padding, padding, groups, ow, oh)
                        with patch.dict(os.environ, CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD='1'):
                            self.assertEqual(conv(pixels, weights, bias, expected, *dims), 0)
                        with patch.dict(os.environ, CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD='0'):
                            lib.ck_set_num_threads(1)
                            lib.ck_threadpool_profile_reset(pool)
                            self.assertEqual(conv(pixels, weights, bias, actual, *dims), 0)
                            stats = Profile()
                            lib.ck_threadpool_profile_snapshot(pool, C.byref(stats))
                            self.assertEqual(stats.calls, 0)
                            self.assertEqual(bytes(expected), bytes(actual))
                            if threads == 2:
                                lib.ck_set_num_threads(2)
                                self.assertEqual(conv(pixels, weights, bias, actual, *dims), 0)
                                lib.ck_threadpool_profile_snapshot(pool, C.byref(stats))
                                self.assertGreater(stats.calls, 0)
                                self.assertEqual(bytes(expected), bytes(actual))
                finally:
                    lib.ck_threadpool_global_destroy()

    def check_relu(self, lib, pointer):
        relu = lib.leaky_relu_strided_f32_checked
        relu.argtypes = [pointer, C.c_size_t, C.c_size_t, pointer,
                         C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t, C.c_float]
        src = (C.c_float*38)(*([2.0, -1.0, -0.0, 0.0] * 4 + [-2.0, float('nan'), float('inf')])*2)
        dst = (C.c_float*40)(*([-7.0]*40))
        before = bytes(dst)
        for late in (19 + 9, 19 + 16):
            saved = src[late]
            src[late] = float('nan')
            self.assertEqual(relu(src, 38, 19, dst, 40, 20, 2, 17, 0.0), -3)
            self.assertEqual(bytes(dst), before)
            src[late] = saved
        self.assertEqual(relu(src, 38, 19, dst, 40, 20, 2, 17, 0.0), 0)
        expect = (C.c_float*40)(*([2.0, -0.0, -0.0, 0.0] * 4 + [-0.0, -7.0, -7.0, -7.0])*2)
        self.assertEqual(bytes(dst), bytes(expect))
        # Negative zero takes the established scalar path and has a different result.
        self.assertEqual(relu(src, 38, 19, dst, 40, 20, 2, 17, -0.0), 0)
        expect = (C.c_float*40)(*([2.0, 0.0, -0.0, 0.0] * 4 + [0.0, -7.0, -7.0, -7.0])*2)
        self.assertEqual(bytes(dst), bytes(expect))


if __name__ == '__main__':
    unittest.main()
