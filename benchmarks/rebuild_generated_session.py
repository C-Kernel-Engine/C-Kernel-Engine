"""Reconstruct a generated session forecast solely from the SQLite trial graph."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.plan_generated_session import PHASES
from version.v8.scripts import scheduler_cost_v8 as scheduler
from benchmarks.rebuild_q8_plan import read
from version.v8.scripts import projection_cost_v8 as model


def replay(path, key):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        excluded = set()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
            excluded = {r[0] for r in db.execute('SELECT invalid_id FROM runtime_trial_corrections_v1')}
        trial = read(db, key, 'generated_validation', excluded)
        ctx, result = trial['context'], trial['evidence']
        frozen = read(db, result['frozen'], 'generated_prediction', excluded)
        if (frozen['context'] != ctx or frozen['family'] != trial['family']
                or ctx['family'] != trial['family']):
            raise ValueError('forecast scope mismatch')

        pressure = {}
        if ctx.get('scheduler', scheduler.POLICY) != scheduler.POLICY:
            raise ValueError('unsupported scheduler policy')

        def sample(trial_id, prompt, forecast):
            record = read(db, trial_id, 'generated_session', excluded)
            evidence = record['evidence']
            if (record['context'] != dict(ctx, prompt=prompt, frozen=forecast)
                    or record['family'] != ctx['family'] or evidence['repeatable'] is not True
                    or len(evidence['logits']) != 12 or len(set(evidence['logits'])) != 1):
                raise ValueError('inconsistent generated session')
            times = evidence['times']
            if len(times) != 12 or any(len(t) != 5 for t in times):
                raise ValueError('expected twelve five-step requests')
            for t in times:
                ledger.summarize({'steps': t}, False)
            samples = dict(prefill=[v[0] for v in times], decode4=[sum(v[1:]) for v in times],
                           total=[sum(v) for v in times])
            if samples != record['samples_seconds']:
                raise ValueError('session totals changed')
            if 'scheduler' in ctx:
                pressure[str(prompt)] = scheduler.assess(evidence['scheduler'])
            return samples

        n, step = ctx['target'], ctx['step']
        anchors = model.widths(n, step)
        calibration = {w: sample(t, w, None) for w, t in
                       zip(anchors, frozen['evidence']['anchors'], strict=True)}
        prediction = (model.session_forecast(n, step, calibration, PHASES, ctx['alignment'])
                      if 'alignment' in ctx else model.forecast(n, step, calibration, PHASES))
        if 'scheduler' in ctx:
            if frozen['evidence']['scheduler'] != pressure:
                raise ValueError('scheduler evidence changed')
            baseline = scheduler.guard(pressure.values())
        validation = model.session_errors(prediction, sample(result['target'], n, result['frozen']))
        if 'scheduler' in ctx:
            validation = scheduler.apply(validation, baseline, pressure[str(n)]['status'], session=True)
        if (prediction != frozen['evidence']['prediction'] or result['prediction'] != prediction
                or result['validation'] != validation):
            raise ValueError('generated forecast changed')
        return dict(id=key, family=ctx['family'], **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ledger.database())
    parser.add_argument('ids', nargs='+')
    parser.add_argument('--require-accurate', action='store_true')
    args = parser.parse_args()
    accurate = True
    for trial in args.ids:
        report = replay(args.database, trial)
        print(json.dumps(report, sort_keys=True))
        accurate &= report['validation']['accurate']
    if args.require_accurate and not accurate:
        raise SystemExit(1)
