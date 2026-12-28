import unittest
import numpy as np
from tests.kokoro_waveform_diagnostics import phase_report, waveform_report


class Diagnostics(unittest.TestCase):
    def test_limit_and_first_worst_sample(self):
        ref = np.zeros(3)
        self.assertEqual(waveform_report(np.array([0, 0.0002, 0]), ref)['status'], 'pass')
        result = waveform_report(np.array([0, -0.000201, 0.000201]), ref)
        self.assertEqual((result['status'], result['worst_index']), ('fail', 1))

    def test_invalid_inputs_never_pass(self):
        for values in ([], [0], [np.nan, 0], [0, np.inf]):
            with self.assertRaises(ValueError):
                waveform_report(np.array(values), np.zeros(2))

    def test_cut_does_not_hide_raw_phase(self):
        actual = np.array([[0, -np.pi], [0, 0.25]])
        reference = np.array([[0, np.pi], [0, 0]])
        result = phase_report(actual, reference)
        self.assertEqual(result['across_cut'], 1)
        self.assertEqual((result['worst_bin'], result['worst_frame']), (0, 1))
        self.assertEqual(result['raw_max_abs'], 2 * np.pi)
        self.assertAlmostEqual(result['wrapped_max_abs'], 0.25)
