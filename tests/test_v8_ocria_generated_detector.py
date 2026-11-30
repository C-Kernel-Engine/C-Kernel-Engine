import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ImagePlaneTests(unittest.TestCase):
    def test_generated_resize_then_sigmoid(self):
        import numpy as np

        from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

        buffers = {name: {'shape': [1, count]} for name, count in
                   (('pixels', 6), ('upsampled', 24), ('probability', 24))}

        def op(name, kind, kernel, source, **sizes):
            return {'id': name, 'op': kind, 'kernel': kernel, 'returns_status': True,
                    'graph_slots': {'inputs': {'input': source}, 'outputs': {'output': name}},
                    'params': {'call_constants': sizes}}
        operations = [
            op('upsampled', 'image_nearest2x_chw_checked', 'image_nearest2x_chw_f32',
               'external:pixels', input_elements=6, output_elements=24, rows=2, columns=3),
            op('probability', 'image_sigmoid_checked', 'image_sigmoid_f32',
               'upsampled', input_elements=24, output_elements=24, elements=24),
        ]
        graph = {'version': 3, 'name': 'plane_ops_test', 'family': 'bounded_graph',
                 'checked_native_entry': True, 'activation_buffers': buffers,
                 'activation_bindings': {name: name for name in buffers},
                 'contract': {'runtime_invariants': {'inference_only': True, 'tokens': 1,
                              'width': 1, 'heads': 1, 'inner': 1, 'mult': 1}},
                 'sequence': ['block'], 'block_types': {'block': {'sequence': ['header', 'body', 'footer'],
                    'header': [], 'body': {'type': 'dense', 'ops': operations}, 'footer': []}},
                 'native_entry': {'function': 'ck_plane_ops_test', 'params': [
                     {'c_type': 'uint8_t *', 'name': 'arena'}, {'c_type': 'size_t', 'name': 'arena_bytes'}],
                     'arena': {'pointer': 'arena', 'bytes': 'arena_bytes'}}}
        with tempfile.TemporaryDirectory() as directory:
            fn, arena, view, _ = compile_checked_weight_graph(Path(directory), graph, {}, {})
            pixels = np.array([[-4, -2, 0], [1, 2, 3]], dtype=np.float32)
            view('pixels')[:] = pixels.reshape(1, -1)
            self.assertEqual(fn(arena, len(arena)), 0)
            expected = pixels.repeat(2, axis=0).repeat(2, axis=1)
            np.testing.assert_array_equal(view('upsampled'), expected.reshape(1, -1))
            np.testing.assert_allclose(view('probability'), (1/(1 + np.exp(-expected))).reshape(1, -1),
                                       atol=2e-7, rtol=0)

    def test_dense_resize_sigmoid_and_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'image_ops.so'
            subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                            str(ROOT/'src/kernels/image_plane_ops_checked.c'), '-lm', '-o', str(target)],
                           check=True, capture_output=True)
            lib = C.CDLL(str(target))
            resize, sigmoid = lib.image_nearest2x_chw_f32, lib.image_sigmoid_f32
            ptr = C.POINTER(C.c_float)
            resize.argtypes = [ptr, C.c_size_t, ptr, C.c_size_t, C.c_size_t, C.c_size_t]
            sigmoid.argtypes = resize.argtypes[:-1]
            values = (C.c_float * 6)(-4, -2, 0, 1, 2, 3)
            output = (C.c_float * 26)(*([-77]*26))
            inner = C.cast(C.byref(output, 4), ptr)
            self.assertNotEqual(resize(values, 6, inner, 23, 2, 3), 0)
            self.assertEqual(list(output), [-77]*26)
            self.assertNotEqual(resize(values, 6, values, 24, 2, 3), 0)
            self.assertEqual(resize(values, 6, inner, 24, 2, 3), 0)
            self.assertEqual(list(output), [-77, *[-4, -4, -2, -2, 0, 0]*2,
                                            *[1, 1, 2, 2, 3, 3]*2, -77])
            self.assertNotEqual(sigmoid(values, 6, inner, 6, 7), 0)
            self.assertEqual(sigmoid(values, 6, inner, 6, 6), 0)
            self.assertAlmostEqual(output[1], 0.01798621, places=7)
            self.assertEqual(output[3], 0.5)
            self.assertAlmostEqual(output[6], 0.95257413, places=7)


if __name__ == '__main__':
    unittest.main()
