import tempfile
import unittest
from pathlib import Path

from version.v8.scripts.run_ocria_latin_hybrid_v8 import decode_ctc, read_assets, read_rows, score_facts


class OCRiaLatinTests(unittest.TestCase):
    def test_ctc_blank_separates_repeat_and_invalid_id_is_rejected(self):
        self.assertEqual(decode_ctc([0, 1, 1, 0, 1, 2, 2, 0], ['a', 'b']), 'aab')
        for index in (-1, 3):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, 'outside its charset'):
                decode_ctc([index], ['a', 'b'])

    def test_read_rows_does_not_confuse_detector_order_with_reading_order(self):
        regions = [
            {'box': (30, 3, 40, 8), 'text': '4.25'},
            {'box': (0, 4, 25, 9), 'text': 'MILK'},
            {'box': (30, 11, 40, 16), 'text': '13.39'},
            {'box': (0, 11, 25, 16), 'text': 'TOTAL'},
        ]
        self.assertEqual(read_rows(regions), ['MILK 4.25', 'TOTAL 13.39'])
        self.assertEqual(score_facts('SUBTOTAL 13.39\nTOTAL 13.390\nPAY TOMIRA CHEN',
                                     ['TOTAL 13.39', 'MIRA CHEN'])['matched'], 0)

    def test_unpinned_detector_rejected_before_any_runtime_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'det.onnx').write_bytes(b'unpinned')
            with self.assertRaisesRegex(ValueError, 'wrong OCRia'):
                read_assets(path)


if __name__ == '__main__':
    unittest.main()
