"""Advisory serial dispatch decisions require clean, non-overlapping repeats."""
from pathlib import Path
import unittest

from benchmarks.qualify_q4_dispatch import decide, qualify


class DispatchDecisionTests(unittest.TestCase):
    def setUp(self):
        self.control = [dict(id=str(i), seconds=2., forecast=2., qualified=False, ratio=2., clear=True)
                        for i in range(3)]
        self.panel = [dict(id=str(i + 3), seconds=1., forecast=1., qualified=True, ratio=1., clear=True)
                      for i in range(3)]

    def test_trial_cohort_must_match_the_adapter(self):
        from benchmarks.runtime_ledger import require_trial_metadata

        require_trial_metadata({"family": "q4-dispatch-0"}, family="q4-dispatch-0")
        for trial in ({}, {"family": "q4-dispatch-1"}):
            with self.assertRaisesRegex(ValueError, "family"):
                require_trial_metadata(trial, family="q4-dispatch-0")

    def test_order_independent(self):
        result = decide(self.control, self.panel)
        self.assertEqual(result['status'], 'panel_candidate')
        self.assertEqual(result['median_speedup'], 2.)
        self.assertEqual(result, decide(self.control[::-1], self.panel[::-1]))

    def test_ranking_error(self):
        for row in self.control:
            row['forecast'] = .9
        result = decide(self.control, self.panel)
        self.assertEqual(result['predicted'], 'control')
        self.assertEqual(result['fastest'], 'panel')
        self.assertEqual(result['regret'], 1.)

    def test_contended_baseline(self):
        self.control[0]['clear'] = False
        self.assertEqual(decide(self.control, self.panel)['status'], 'scheduler_ineligible')

    def test_unstable_forecast_vetoes_fast_candidate(self):
        self.panel[0]['qualified'] = False
        self.assertEqual(decide(self.control, self.panel)['status'], 'candidate_unqualified')

    def test_overlap(self):
        self.control[1]['seconds'] = 1.
        self.assertEqual(decide(self.control, self.panel)['status'], 'no_separation')

    def test_incomplete_or_duplicate(self):
        with self.assertRaises(ValueError):
            decide(self.control[:2], self.panel[:2])
        with self.assertRaises(ValueError):
            qualify(Path('unused'), ['repeat', 'repeat'], ['a', 'b'])
        with self.assertRaises(ValueError):
            qualify(Path('unused'), ['record'], ['same', 'same'])
