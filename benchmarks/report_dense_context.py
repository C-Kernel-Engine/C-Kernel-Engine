"""Validate the continuous token history and replay per-depth measurements from SQLite."""
import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.dense_context import CHECKPOINTS, VOCAB, WINDOW, schedule
from benchmarks.rebuild_q8_plan import read


def load_session(db, directory, ids, name, excluded):
    session = None
    for key, step in zip(ids, schedule(), strict=True):
        trial = read(db, key, 'dense_context', excluded)
        ctx = trial['context'].copy()
        if (trial['family'] != 'qwen3.8-27b' or ctx['engine'] != name
                or tuple(ctx.pop(k) for k in ('target', 'pos', 'n')) != step
                or ctx['vocab'] != VOCAB or ctx['context'] != WINDOW
                or ctx['stream'] != 'continuous-100-mod97-v1'):
            raise ValueError('wrong model, token position or geometry')
        if session is not None and ctx != session:
            raise ValueError('mixed sessions')
        session = ctx
        seconds, = trial['samples_seconds']['elapsed']
        ledger.summarize({'elapsed': [seconds]}, False)
        digest = trial['evidence']['logits']
        if not re.fullmatch('[a-f0-9]{64}', digest):
            raise ValueError('invalid logits digest')
        path = directory / digest
        if path.stat().st_size != 4*VOCAB or ledger.fingerprint(path) != digest:
            raise ValueError('corrupt logits')
        logits = np.fromfile(path, dtype=np.float32)
        if not np.isfinite(logits).all():
            raise ValueError('nonfinite logits')
        yield ctx, step, seconds, logits, trial['evidence']['scheduler']


@dataclass
class Comparison:
    tokens: int
    seconds: tuple
    scheduler: tuple
    exact: bool
    matched: bool
    error: float


def metrics(rows):
    result = {}
    for i, name in enumerate(('cke', 'llama.cpp')):
        seconds = sum(row.seconds[i] for row in rows)
        counters = [row.scheduler[i] for row in rows]
        result[name] = dict(seconds=seconds, tokens_per_second=sum(row.tokens for row in rows)/seconds,
                            worker_wait_seconds=(sum(c['wait_ns'] for c in counters)*1e-9
                                                 if all(counters) else None))
    same = sum(row.exact for row in rows)
    top = sum(row.matched for row in rows)
    error = max(row.error for row in rows)
    valid = top == len(rows) and error <= .01
    return dict(times=result, vectors=len(rows), bitwise=same, top1=top, max_relative_l2=error,
                diagnostic_ratio=(result['cke']['seconds']/result['llama.cpp']['seconds']
                                  if valid else None))


def report(db, directory, cke, llama):
    excluded = set()
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
        excluded = {r[0] for r in db.execute('SELECT invalid_id FROM runtime_trial_corrections_v1')}
    streams = (load_session(db, directory, ids, name, excluded)
               for ids, name in ((cke, 'cke'), (llama, 'llama.cpp')))
    stages = {target: {'append': [], 'decode': []} for target in CHECKPOINTS}
    for a, b in zip(*streams, strict=True):
        if any(a[0][k] != b[0][k] for k in ('cpu', 'affinity', 'workers', 'gguf')):
            raise ValueError('incompatible hosts or model pins')
        target, _, n = a[1]
        x, y = a[3], b[3]
        norm = np.linalg.norm(y.astype(float))
        if not norm:
            raise ValueError('zero reference vector')
        error = float(np.linalg.norm(x.astype(float)-y)/norm)
        stages[target]['decode' if n == 1 else 'append'].append(
            Comparison(n, (a[2], b[2]), (a[4], b[4]), x.tobytes() == y.tobytes(),
                       bool(x.argmax() == y.argmax()), error))
    return dict(verdict='unscored', stages={target: {name: metrics(rows) for name, rows in groups.items()}
                                            for target, groups in stages.items()},
                ids={'cke': cke, 'llama.cpp': llama})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    groups = [[json.loads(line)['id'] for line in (args.directory / name).read_text().splitlines()]
              for name in ('cke.jsonl', 'llama.jsonl')]
    with closing(sqlite3.connect(ledger.database().resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        print(json.dumps(report(db, args.directory, *groups), indent=2))
