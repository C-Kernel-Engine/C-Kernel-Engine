import ctypes
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit, checked_graph_builder
from version.v8.scripts.ocria_generated_latin_v8 import LATIN_CONFIG
from version.v8.scripts.run_ocria_generated_v8 import NativeStage, choose_rec_width, decode_ctc, pack, run, score_facts
from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
from version.v8.scripts.xray_operation_bundle_v8 import BundleError, write_bundle
from version.v8.scripts.xray_onnx_qdq_v8 import compare_packet


ROOT = Path(__file__).resolve().parents[1]


class GeneratedLatinTest(unittest.TestCase):
    def test_width_selection_preserves_used_ctc_right_context(self):
        buckets, guard = (320, 160, 224), (4, 79)
        for actual, expected in ((16,160),(84,160),(87,160),(88,224),(147,224),(148,224),
                                 (152,320),(184,320),(424,512),(480,512),(512,512)):
            with self.subTest(actual=actual):
                self.assertEqual(choose_rec_width(actual,512,buckets,guard),expected)
        with self.assertRaisesRegex(ValueError, 'crop exceeds'):
            choose_rec_width(513,512,buckets,guard)

    def test_oracle_only_bypasses_native_libraries(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            (bundle/'ocria.json').write_text(json.dumps({
                'version': 1, 'detector': {'ports': {'pixels': {'shape': [1, 3, 96, 128]}}},
                'latin': {'ports': {'pixels': {'shape': [1, 1, 32, 512]}}}}))
            sample = {'text': '42', 'boxes': [()], 'ids': [[1, 2]], 'timing': {},
                      'busy_core_equivalents': 2.5}
            module = 'version.v8.scripts.run_ocria_generated_v8'
            with (patch(f'{module}.read_pinned', return_value=b'[]'),
                  patch(f'{module}.oracle_pair', return_value=(('det', 'rec'), {'onnxruntime_version': 'test'})),
                  patch(f'{module}.benchmark', return_value=sample) as bench,
                  patch(f'{module}.NativeStage', side_effect=AssertionError('unexpected native load'))):
                evidence = run(bundle, Path('image.png'), 4, 3, ['42'], bundle, oracle_only=True)
            bench.assert_called_once_with(('det', 'rec'), Path('image.png'), (128, 96), 512, [], 3)
            self.assertNotIn('native', evidence)
            self.assertEqual(evidence['oracle']['busy_core_equivalents'], 2.5)
            self.assertEqual(evidence['oracle']['facts']['matched'], 1)

    def test_qdq_scalar_simd_and_tail_rejection(self):
        targets = [()]
        try:
            targets.append(checked_target_flags('avx2'))
        except ValueError:
            pass
        rng = np.random.default_rng(171)
        for flags in targets:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                library = self.build_qdq(Path(tmp), flags)
                for scale in (np.float32(0.5), np.float32(0.0173)):
                    for zp in (0, 3, 128, 255):
                        ties = (np.arange(-250, 251, dtype=np.float32)+0.5)*scale
                        values = np.concatenate((ties, np.nextafter(ties, -np.inf),
                            np.nextafter(ties, np.inf), rng.normal(size=983).astype(np.float32),
                            np.array([-0.0, 0.0, -1000, 1000, -1e-8], dtype=np.float32)))
                        expected = (np.clip(np.rint(values/scale)+zp, 0, 255)-zp)*scale
                        status, out = self.eval_qdq(library, values, scale, zp)
                        self.assertEqual(status, 0)
                        np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
                        values[-1] = np.inf
                        status, out = self.eval_qdq(library, values, scale, zp)
                        self.assertNotEqual(status, 0)
                        np.testing.assert_array_equal(out, np.full_like(out, -77))

    @staticmethod
    def build_qdq(folder, flags=()):
        library = folder/'qdq.so'
        subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                         *flags, str(ROOT/'src/kernels/image_plane_ops_checked.c'), '-lm', '-o', str(library)],
                       check=True, capture_output=True)
        return library

    @staticmethod
    def eval_qdq(library, values, scale, zp):
        fn = ctypes.CDLL(str(library)).affine_qdq_u8_f32
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                       ctypes.c_size_t, ctypes.c_float, ctypes.c_size_t]
        out = np.full_like(values, -77)
        return fn(values.ctypes.data, values.size, out.ctypes.data, out.size, values.size, scale, zp), out

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('onnx', 'onnxruntime')),
                         'optional ONNX oracle dependencies are unavailable')
    def test_onnx_oracle_reports_same_input_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = self.build_qdq(root)
            values = np.array([-20, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 200], dtype=np.float32)
            status, out = self.eval_qdq(library, values, 0.5, 3)
            self.assertEqual(status, 0)
            for change in (False, True):
                if change:
                    out[4] = 0.5
                packet = write_bundle(root/str(change), operation='affine_qdq_u8_checked',
                    provider='affine_qdq_u8_f32', contract='affine_u8_per_tensor_nearest_even_fp32',
                    runtime=library, context={'scale': 0.5, 'zero_point': 3},
                    tensors={'input': (values, 'fp32', ('channel',)), 'output': (out, 'fp32', ('channel',))})
                result = compare_packet(packet)
                self.assertEqual(result['mismatched_elements'], int(change))
                if change:
                    self.assertEqual(result['first_mismatch']['index'], [4])
            library.unlink()
            library.write_bytes(b'stale')
            with self.assertRaisesRegex(BundleError, 'runtime library identity changed'):
                compare_packet(packet)

    def test_native_quantization_and_ctc(self):
        buffers = {'pixels': {'shape': [1, 3, 4]}, 'ids': {'shape': [4]},
                   'confidence': {'shape': [4]}}
        op, conv, ops, weights, declarations = checked_graph_builder(buffers)
        input_slot = conv('external:pixels', (3, 1, 4), (3, 1, 4), np.ones((3, 1, 1, 1), np.float32),
                          np.zeros(3, np.float32), 1, 1, 0, 0, 3)
        quantized = op('affine_qdq_u8_checked', 'affine_qdq_u8_f32', {'input': input_slot},
                       (3, 1, 4), {'input_elements': 12, 'output_elements': 12,
                                   'elements': 12, 'zero_point': 3}, N=12, scale=0.5)
        ops.append({'id': 'top1', 'op': 'ctc_top1_confidence_checked', 'kernel': 'ctc_top1_confidence_f32',
                    'returns_status': True, 'graph_slots': {'inputs': {'input': quantized},
                         'outputs': {'ids': 'ids', 'confidence': 'confidence'}},
                    'params': {'C': 3, 'T': 4, 'call_constants': {'input_elements': 12, 'ids_elements': 4,
                        'confidence_elements': 4, 'classes': 3, 'steps': 4}}})
        graph = checked_circuit('ocria_latin', buffers, ops)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'latin'
            spec = pack(folder, graph, weights, declarations, [
                ('pixels', [1, 3, 4], 'fp32'), ('ids', [4], 'i32'), ('confidence', [4], 'fp32')],
                'portable', LATIN_CONFIG)
            ports = {'pixels': ((1, 3, 4), 'fp32'), 'ids': ((4,), 'i32'), 'confidence': ((4,), 'fp32')}
            stage = NativeStage(folder, spec, 'ck_ocria_latin', ports)
            values = np.array([[[-0.75, -1.25, -9999, 0.75],
                                [-1, -0.75, 2000, 1.24],
                                [-1.25, -0.25, 200, 0.25]]], dtype=np.float32)
            ids, confidence = stage.run(values)
            qdq = (np.clip(np.rint(values[0]/0.5)+3, 0, 255)-3)*0.5
            maxima = qdq.max(axis=0)
            np.testing.assert_array_equal(ids, [0, 2, 1, 0])
            np.testing.assert_allclose(confidence, 1/np.exp(qdq-maxima).sum(axis=0), rtol=2e-6)
            self.assertEqual(decode_ctc([0, 2, 2, 0, 2, 1, 0], ['A', 'B']), 'BBA')
            self.assertEqual(score_facts('AMOUNT $127.50', ['AMOUNT $27.50'])['matched'], 0)
            previous = confidence.copy()
            values[0, 0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, 'stage failed'):
                stage.run(values)
            np.testing.assert_array_equal(confidence, previous)
            payload = folder/'weights.bin'
            raw = payload.read_bytes()
            payload.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
            with self.assertRaisesRegex(ValueError, 'weights disagree'):
                NativeStage(folder, spec, 'ck_ocria_latin', ports)
            payload.write_bytes(raw)
            spec['ports']['ids']['offset'] = spec['ports']['confidence']['offset']
            with self.assertRaisesRegex(ValueError, 'overlapping'):
                NativeStage(folder, spec, 'ck_ocria_latin', ports)


if __name__ == '__main__':
    unittest.main()
