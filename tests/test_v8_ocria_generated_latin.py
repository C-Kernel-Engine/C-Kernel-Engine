from pathlib import Path
import tempfile
import unittest

import numpy as np

from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit, checked_graph_builder
from version.v8.scripts.ocria_generated_latin_v8 import LATIN_CONFIG
from version.v8.scripts.run_ocria_generated_v8 import NativeStage, decode_ctc, pack, score_facts


class GeneratedLatinTest(unittest.TestCase):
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
