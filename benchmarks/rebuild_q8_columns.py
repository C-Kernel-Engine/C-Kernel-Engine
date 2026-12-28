"""Recover an opt-in Q8 column header from the planner database."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.rebuild_q8_plan import read
from version.v8.scripts.performance_planner_v8 import (
    q8_column_forecast, q8_column_header, q8_decision,
)


def rebuild(path, key):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        excluded = set()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
            excluded = {r[0] for r in db.execute('SELECT invalid_id FROM runtime_trial_corrections_v1')}
        plan = read(db, key, 'q8_columns_plan', excluded)
        ctx, result = plan['context'], plan['evidence']
        workers = ctx['workers']
        frozen = read(db, result['frozen'], 'q8_columns_prediction', excluded)
        if (frozen['context'] != ctx or frozen['family'] != plan['family']
                or frozen['evidence']['skipped'] != result['skipped']):
            raise ValueError('prediction mismatch')

        def timings(trial_id, phase, **extra):
            row = read(db, trial_id, 'q8_columns_'+phase, excluded)
            shape = row['context']['shape']
            samples = row['samples_seconds']
            if (row['context'] != dict(ctx, shape=shape, **extra)
                    or row['family'] != plan['family'] or row['verified'] is not True
                    or set(samples) != {'four', 'eight'} or any(len(v) != 12 for v in samples.values())):
                raise ValueError('invalid column comparison')
            return shape, samples, ledger.summarize(samples, True)['median_seconds']

        forecasts = frozen['evidence']['forecasts']
        heldout = {tuple(f['shape']) for f in forecasts}
        heldout.update(map(tuple, result['skipped']))
        if len(heldout) != len(forecasts) + len(result['skipped']):
            raise ValueError('duplicate shape')
        routes = []
        for forecast, report in zip(forecasts, result['reports'], strict=True):
            m, n, k = forecast['shape']
            calibration = {}
            for trial in forecast['calibration']:
                shape, _, costs = timings(trial, 'calibration')
                if tuple(shape) in heldout or shape[::2] != [m, k] or shape[1] in calibration:
                    raise ValueError('invalid calibration shape')
                calibration[shape[1]] = costs
            prediction = q8_column_forecast((m, n, k), workers, ctx['l3_bytes'], calibration)
            shape, samples, observed = timings(report['id'], 'validation', frozen=result['frozen'])
            decision = q8_decision(dict(pair=prediction['four'], wide=prediction['eight']),
                                   dict(pair=samples['four'], wide=samples['eight']), True)
            if (forecast['prediction'] != prediction or shape != forecast['shape']
                    or report != dict(**forecast, id=report['id'], observed=observed, **decision)):
                raise ValueError('result mismatch')
            if decision['selected'] == 'wide':
                routes.append([m, n, k, workers])
        header = q8_column_header(routes)
        if result['routes'] != routes or result['header'] != header:
            raise ValueError('column header mismatch')
        return header


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan')
    parser.add_argument('--database', type=Path, default=ledger.database())
    args = parser.parse_args()
    print(rebuild(args.database, args.plan), end='')
