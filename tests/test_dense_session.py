import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks import runtime_ledger as ledger
from benchmarks.report_dense_session import report


class DenseSession(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / 'ledger.db'
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.groups = [[self.row(engine, i) for i in range(3)] for engine in ledger.RIVALS]

    def row(self, engine, i, values=(1, 2), **kwargs):
        out = np.tile(np.array(values, dtype=np.float32), (5, 1))
        digest = hashlib.sha256(out).hexdigest()
        out.tofile(self.root / digest)
        ctx = dict(cpu='ryzen', affinity=[8], workers=1, gguf='pin', engine=engine,
                   index=i, stream='test', vocab=2, prompt=128, context=16384)
        ctx.update(kwargs)
        return ledger.save('qwen3.8-27b', 'serialized_session', ctx,
                           {'steps': [i or 30, 1, 2, 3, 4]}, dict(logits=digest), path=self.path)

    def test_excludes_first_request(self):
        result = report(self.db, self.root, self.groups)
        self.assertEqual(result['verdict'], 'unscored')
        self.assertEqual(result['warm_medians']['cke'], dict(prefill=1.5, decode4=10, total=11.5))

    def test_quality_failure_hides_ratio(self):
        self.groups[1] = [self.row('llama.cpp', i, (2, 1)) for i in range(3)]
        result = report(self.db, self.root, self.groups)
        self.assertNotIn('llama.cpp', result['diagnostic_ratios'])
        self.assertEqual(result['quality']['llama.cpp']['top1'], 0)

    def test_reject_mismatch(self):
        for override in (dict(gguf='other'), dict(values=(2, 1)), dict(build='different')):
            self.groups[0][-1] = self.row('cke', 2, **override)
            with self.assertRaises(ValueError):
                report(self.db, self.root, self.groups)

    def test_reject_corrupt_output(self):
        for path in self.root.iterdir():
            if len(path.name) == 64:
                path.write_bytes(b'bad')
        with self.assertRaises(ValueError):
            report(self.db, self.root, self.groups)

    def test_pin(self):
        from unittest.mock import patch
        from benchmarks.measure_dense_session import pinned
        target = self.root / 'model'
        target.write_bytes(b'test')
        with patch.dict('os.environ', CK_SESSION_BUMP_SHA=ledger.fingerprint(target)):
            self.assertEqual(pinned(target, 'CK_SESSION_BUMP_SHA'), ledger.fingerprint(target))
            target.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                pinned(target, 'CK_SESSION_BUMP_SHA')
