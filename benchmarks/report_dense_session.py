"""Replay serialized large-model trials. Ratios are diagnostic, always unscored."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.compare_generated_session import quality
from benchmarks.rebuild_q8_plan import read


def report(db, directory, groups):
    if len(groups) != 3 or len(set(map(len, groups))) != 1 or len(groups[0]) < 2:
        raise ValueError('require equal cohorts including cold and warm requests')
    excluded = set()
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
        excluded = {r[0] for r in db.execute('SELECT invalid_id FROM runtime_trial_corrections_v1')}
    common = None
    outputs, timings, cold = {}, {}, {}
    for engine, ids in zip(ledger.RIVALS, groups):
        rows = []
        for index, key in enumerate(ids):
            trial = read(db, key, 'serialized_session', excluded)
            ctx = trial['context'].copy()
            if (trial['family'] != 'qwen3.8-27b' or ctx.pop('index') != index
                    or ctx['engine'] != engine):
                raise ValueError('unexpected engine or request order')
            digest = trial['evidence']['logits']
            if index == 0:
                initial, expected = ctx, digest
                match = {k: ctx[k] for k in ('cpu', 'affinity', 'workers', 'gguf', 'prompt',
                                             'vocab', 'context', 'stream')}
                if common is not None and match != common:
                    raise ValueError('incompatible measurements')
                common = match
                if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                    raise ValueError('invalid digest')
                path = directory / digest
                if ledger.fingerprint(path) != digest:
                    raise ValueError('corrupt logits')
                outputs[engine] = np.fromfile(path, dtype=np.float32).reshape(5, ctx['vocab'])
            if ctx != initial or digest != expected:
                raise ValueError('changed session identity or unstable logits')
            steps = trial['samples_seconds']['steps']
            ledger.summarize({'steps': steps}, False)
            if len(steps) != 5:
                raise ValueError('expected five steps')
            if index:
                rows.append(steps)
            else:
                cold[engine] = steps
        timings[engine] = dict(prefill=median(t[0] for t in rows),
                               decode4=median(sum(t[1:]) for t in rows),
                               total=median(sum(t) for t in rows))
    checks = {k: quality(outputs['cke'], outputs[k]) for k in ledger.RIVALS[1:]}
    ratios = {k: {p: v / timings[k][p] for p, v in timings['cke'].items()}
              for k, q in checks.items() if q['passed']}
    return dict(verdict='unscored', context=common, cold_seconds=cold, warm_medians=timings,
                quality=checks, diagnostic_ratios=ratios, ids=groups)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('logs', type=Path, nargs=3, help='JSONL logs in CKE, llama.cpp, ik order')
    args = parser.parse_args()
    groups = [[json.loads(line)['id'] for line in log.read_text().splitlines()] for log in args.logs]
    with closing(sqlite3.connect(ledger.database().resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        print(json.dumps(report(db, args.directory, groups), indent=2))
