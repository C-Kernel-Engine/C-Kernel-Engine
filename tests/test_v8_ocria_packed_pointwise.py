import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit
from version.v8.scripts.ocria_generated_latin_v8 import LATIN_CONFIG, pack_pointwise


ROOT = Path(__file__).resolve().parents[1]


class PackedPointwiseTest(unittest.TestCase):
    @patch("platform.machine", return_value="x86_64")
    def test_avx_vnni_requires_vex_dot_product_on_each_cpu(self, _machine):
        with patch.object(Path,'read_text',return_value='flags : avx2 fma avx_vnni\nflags : avx2 fma\n'):
            with self.assertRaisesRegex(ValueError,'AVX_VNNI'):
                checked_target_flags('avx_vnni')
        with patch.object(Path,'read_text',return_value='flags : avx2 fma avx_vnni\n'):
            self.assertEqual(checked_target_flags('avx_vnni'),
                             ('-march=x86-64', '-mavx2', '-mfma', '-mavxvnni'))

    def test_generated_storage_and_span_checks(self):
        k, o, p = 4, 2, 5
        weights = np.array([[1, 2, -1, 0], [0, 1, 1, -2]], dtype=np.int8)
        scale = np.ones(o, dtype=np.float32)
        panel, bias, scales = pack_pointwise(weights, scale, np.array([1, -2], np.int32),
                                              scale, np.float32(1), 5, np.float32(1))
        stored = {'panel': panel, 'bias': bias, 'scale': scales}
        declarations = {role: (list(value.shape), dtype) for (role, value), dtype in
                        zip(stored.items(), ('I8', 'I32', 'F32'), strict=True)}
        buffers = {'pixels': {'shape': [k,p]}, 'packed': {'shape': [p,k]}, 'answer': {'shape': [o,p]}}
        sizes = {'input_elements': k*p, 'weight_bytes': k*16, 'bias_elements': 16,
                 'scale_elements': 16, 'workspace_bytes': k*p, 'output_elements': o*p,
                 'channels': k, 'outputs': o, 'positions': p, 'blocks': 1,
                 'input_zero': 5, 'output_zero': 128}
        call = {'id': 'pointwise', 'op': 'affine_pointwise_u8_i8_checked',
                'kernel': 'affine_pointwise_u8_i8_f32', 'returns_status': True,
                'weight_refs': {'weights': 'panel', 'corrected_bias': 'bias', 'scales': 'scale'},
                'graph_slots': {'inputs': {'input': 'external:pixels'},
                                'outputs': {'output': 'answer', 'workspace': 'packed'}},
                'params': {'K': k, 'O': o, 'P': p, 'B': 1, 'input_scale': 1.0, 'output_scale': 1.0,
                           'call_constants': sizes}}
        graph = checked_circuit('pointwise_fixture', buffers, [call])
        config = {**LATIN_CONFIG, 'activation_buffer_dtypes': {'packed': 'u8'}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            fn, arena, view, _ = compile_checked_weight_graph(path, graph, stored, declarations,
                                                              source_config=config, c_standard='gnu11')
            data = np.arange(k*p, dtype=np.float32).reshape(k,p) - 4
            view('pixels')[:] = data
            self.assertEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view('answer'), weights @ data + np.array([[1],[-2]]))
            np.testing.assert_array_equal(view('packed', np.uint8), data.T + 5)
            sizes['workspace_bytes'] -= 1
            with self.assertRaisesRegex(RuntimeError, 'CALL CONSTANT FAULT'):
                compile_checked_weight_graph(path, graph, stored, declarations, source_config=config,
                                             c_standard='gnu11')

    def test_requires_vnni_on_all_cpus(self):
        flags = 'avx2 fma avx512f avx512_vnni'
        with patch.object(Path, 'read_text', return_value=f'flags : {flags}\nflags : avx2 fma avx512f\n'):
            with self.assertRaisesRegex(ValueError, 'AVX512_VNNI'):
                checked_target_flags('avx512_vnni')
        with patch.object(Path, 'read_text', return_value=f'flags : {flags}\n'):
            self.assertIn('-mavx512vnni', checked_target_flags('avx512_vnni'))

    def test_packed_tail_dot_and_failure_does_not_write(self):
        choices = ['portable']
        try:
            checked_target_flags('avx512_vnni')
        except ValueError:
            pass
        else:
            choices.append('avx512_vnni')
        rng = np.random.default_rng(919)
        k, o, p = 12, 19, 19
        xz, yz = 133, 128
        xs, ys = np.float32(0.125), np.float32(0.25)
        weights = rng.integers(-128, 128, (o, k), dtype=np.int8)
        ws = np.linspace(0.005, 0.02, o, dtype=np.float32)
        biases = rng.integers(-256, 256, o, dtype=np.int32)
        panel, bias, mult = pack_pointwise(weights, ws, biases, xs*ws, xs, xz, ys)
        self.assertIsNone(pack_pointwise(weights, ws, biases, ws, xs, xz, ys))
        x = rng.integers(-256, 255, (k, p)).astype(np.float32)*xs*0.5
        quant = np.clip(np.rint(x/xs)+xz, 0, 255).astype(np.int64)
        accum = weights.astype(np.int64) @ (quant-xz) + biases[:, None]
        y = (np.clip(np.rint(accum.astype(np.float32)*mult.ravel()[:o,None])+yz, 0, 255)-yz)*ys
        for isa in choices:
            with self.subTest(isa=isa), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'pointwise.so'
                subprocess.run(['cc', '-std=c11', '-O2', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror',
                    '-fPIC', '-shared', *checked_target_flags(isa),
                    '-I', str(ROOT/'include'), str(ROOT/'src/kernels/affine_pointwise_checked.c'),
                    str(ROOT/'src/ck_threadpool.c'), str(ROOT/'src/ckernel_strict.c'),
                    '-lm', '-ldl', '-lpthread', '-o', str(path)],
                    check=True, capture_output=True)
                fn = ctypes.CDLL(str(path)).affine_pointwise_u8_i8_f32
                ptr, size, flt = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float
                fn.argtypes = [ptr,size]*6 + [size]*4 + [flt,size,flt,size]
                output = np.full(o*p+2, -19, dtype=np.float32)
                work = np.full(k*p+2, 17, dtype=np.uint8)
                args = (x.ctypes.data, x.size, panel.ctypes.data, panel.nbytes,
                        bias.ctypes.data, bias.size, mult.ctypes.data, mult.size,
                        work[1:].ctypes.data, k*p, output[1:].ctypes.data, o*p,
                        k,o,p,2,xs,xz,ys,yz)
                self.assertEqual(fn(*args), 0)
                np.testing.assert_array_equal(output[1:-1].view(np.uint32), y.ravel().view(np.uint32))
                np.testing.assert_array_equal(work[1:-1], quant.T.ravel())
                np.testing.assert_array_equal(output[[0,-1]], [-19,-19])
                np.testing.assert_array_equal(work[[0,-1]], [17,17])
                previous = output.copy(), work.copy()
                original = x[-1,-1]
                x[-1,-1] = np.nan
                self.assertNotEqual(fn(*args), 0)
                x[-1,-1] = original
                np.testing.assert_array_equal(output, previous[0])
                np.testing.assert_array_equal(work, previous[1])


if __name__ == '__main__':
    unittest.main()
