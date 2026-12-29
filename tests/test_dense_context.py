import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import dense_context as dc, report_dense_context as replay, runtime_ledger as ledger


class ContinuousSession(unittest.TestCase):
    def test_schedule(self):
        end = 0
        for target in dc.CHECKPOINTS:
            steps = [(pos, n) for t, pos, n in dc.schedule() if t == target]
            for pos, n in steps:
                self.assertEqual(pos, end)
                self.assertLessEqual(n, 512)
                self.assertEqual(n == 1, pos >= target)
                end += n
            self.assertEqual(end, target+32)
        self.assertEqual(end, dc.WINDOW)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(replay, 'VOCAB', 2), \
                patch.object(replay, 'CHECKPOINTS', (512,)), \
                patch.object(replay, 'schedule', lambda: [(512, 0, 512), (512, 512, 1)]):
            root = Path(tmp)
            path = root / 'test.db'
            def row(name, pos, values=(1, 2), gguf='model'):
                out = np.asarray(values, np.float32)
                digest = hashlib.sha256(out).hexdigest()
                out.tofile(root / digest)
                ctx = dict(cpu='cpu', affinity=[8], workers=1, engine=name, target=512, pos=pos,
                           n=1 if pos else 512, vocab=2, context=dc.WINDOW, gguf=gguf,
                           stream='continuous-100-mod97-v1')
                return ledger.save('qwen3.8-27b', 'dense_context', ctx, {'elapsed': [1.]},
                                   dict(logits=digest, scheduler=None), path=path)
            a, b = [[row(name, p) for p in (0, 512)] for name in ('cke', 'llama.cpp')]
            db = sqlite3.connect(path)
            try:
                result = replay.report(db, root, a, b)
                self.assertEqual(result['verdict'], 'unscored')
                self.assertEqual(result['stages'][512]['append']['times']['cke']['tokens_per_second'], 512)
                self.assertEqual(result['stages'][512]['decode']['bitwise'], 1)
                for bad in (a[:1], a[::-1], a + a, [a[0], row('cke', 512, gguf='other')]):
                    with self.assertRaises(ValueError):
                        replay.report(db, root, bad, b)
                a[1] = row('cke', 512, values=(1, 2.1))
                decode = replay.report(db, root, a, b)['stages'][512]['decode']
                self.assertEqual(decode['top1'], 1)
                self.assertIsNone(decode['diagnostic_ratio'])
                for f in root.iterdir():
                    if len(f.name) == 64:
                        f.write_bytes(b'broken')
                with self.assertRaises(ValueError):
                    replay.report(db, root, a, b)
            finally:
                db.close()
