"""Freeze disjoint eight-chunk forecasts before observing the next block."""
import argparse
import hashlib
import sqlite3
from contextlib import closing
import json
from pathlib import Path
import sys
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from version.v8.scripts.performance_planner_v8 import mixed_ring_work, ring_chunk_forecast


def update(root):
    ctx = json.loads((root/'series/plan.json').read_text())['context']
    block = ctx['chunk']
    data = []
    for line in (root/'series.log').read_text().splitlines():
        if not line.endswith('}') or not line.startswith('{"task": "shared"'):
            continue
        item = json.loads(line)
        if item['tokens'] != (len(data)+1)*block:
            raise ValueError('missing or repeated prefill chunk')
        data.append(item['seconds'])
    samples = [b-a for a,b in zip([0.]+data, data)]
    # The 1.5 decoder checks this exact 52-layer pattern at load.
    pattern = [True, True, True, False]*13
    capacity = max(json.loads((root/'series/plan.json').read_text())['lengths'].values()) + ctx['limit']-1

    def geometry(i):
        return i*block, mixed_ring_work(block, i*block, capacity, 2048, pattern, 32, 2, 128)

    step = 8
    for path in sorted(root.glob('forecast-*.json')):
        prediction = json.loads(path.read_text())
        i = prediction['start']
        if prediction['context'] != ctx:
            raise ValueError('different run')
        with closing(sqlite3.connect(ledger.database())) as db:
            row = db.execute("SELECT payload FROM runtime_trials_v1 WHERE id=? AND phase='svg_prefix_prediction'",
                             (prediction['id'],)).fetchone()
        if not row or hashlib.sha256(row[0].encode()).hexdigest() != prediction['id']:
            raise ValueError('missing or corrupt prediction')
        record = json.loads(row[0])
        frozen = dict(record['evidence'])
        frozen.pop('geometry')
        if (record['context'] != dict(ctx, start_chunk=i)
                or record['samples_seconds']['history'] != samples[i-step:i]
                or prediction != dict(context=ctx, id=prediction['id'], start=i, **frozen)):
            raise ValueError('forecast or history changed')
        if i+step <= len(data):
            actual = samples[i:i+step]
            errors = [abs(a-b)/a for a,b in zip(actual,prediction['forecast_seconds'],strict=True)]
            ledger.save('muse-glimmer-1.5','svg_prefix_holdout',dict(ctx,start_chunk=i),
                        {'chunks':actual},dict(prediction=prediction, errors=errors,
                        median_error=median(errors), within_5pct=sum(x<=.05 for x in errors)))
    if (len(samples) >= 16 and len(samples)%step == 0 and (len(samples)+step)*block <= ctx['shared']):
        i = len(samples)
        path = root/f'forecast-{i:04}.json'
        if not path.exists():
            history = [(*geometry(j), samples[j]) for j in range(i-step, i)]
            forecast = ring_chunk_forecast(history, [geometry(j) for j in range(i,i+step)])
            key = ledger.save('muse-glimmer-1.5','svg_prefix_prediction',dict(ctx,start_chunk=i),
                              {'history':samples[-step:]},dict(geometry=geometry(i)[1], **forecast))
            with path.open('x') as f:
                json.dump(dict(context=ctx, id=key, start=i, **forecast), f)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    update(p.parse_args().directory)
