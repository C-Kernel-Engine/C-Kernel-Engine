"""Reconstruct an exact Q8 dispatch header from immutable SQLite evidence only."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
from statistics import median
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.plan_q8_contract import CALIBRATION, TILES, VALIDATION
from version.v8.scripts.performance_planner_v8 import (
    q8_cache_band, q8_cache_fit, q8_decision, q8_estimate, q8_header, q8_work,
)


def read(db, key, phase, excluded):
    row = db.execute("SELECT payload FROM runtime_trials_v1 WHERE id=?", (key,)).fetchone()
    if key in excluded or not row or hashlib.sha256(row[0].encode()).hexdigest() != key:
        raise ValueError('missing, superseded or corrupt trial')
    trial = json.loads(row[0])
    if trial['phase'] != phase or (phase in ('calibration', 'prediction', 'validation')
                                    and trial['family'] != 'q8_0'):
        raise ValueError('unexpected trial type')
    if phase in ('calibration', 'validation', 'lowered_q8_measurement', 'q8_row_calibration'):
        if trial['verified'] is not True or set(trial['samples_seconds']) != set(TILES):
            raise ValueError('incomplete or unverified comparison')
        ledger.summarize(trial['samples_seconds'], True)
        if any(len(ts) != 12 for ts in trial['samples_seconds'].values()):
            raise ValueError('expected twelve rotations')
    return trial


def reconstruct(path, prediction_id):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        excluded = set()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
            excluded = {r[0] for r in db.execute('SELECT invalid_id FROM runtime_trial_corrections_v1')}
        prediction = read(db, prediction_id, 'prediction', excluded)
        ctx, evidence = prediction['context'], prediction['evidence']
        workers, cache = ctx['workers'], ctx['l3_bytes']
        if (ctx['planner'] != ledger.fingerprint(Path(__file__).resolve().parents[1] /
                                                'version/v8/scripts/performance_planner_v8.py')
                or ctx['runner'] != ledger.fingerprint(Path(__file__).with_name('plan_q8_contract.py'))):
            raise ValueError('use the recorded planner and benchmark versions')
        calibration = {name: [] for name in TILES}
        if len(evidence['ids']) != len(CALIBRATION):
            raise ValueError('incomplete calibration')
        for shape, key in zip(CALIBRATION, evidence['ids']):
            trial = read(db, key, 'calibration', excluded)
            if trial['context'] != dict(ctx, shape=list(shape)):
                raise ValueError('mixed calibration context')
            for name, tile in TILES.items():
                calibration[name].append((q8_work(*shape, workers, tile),
                                          median(trial['samples_seconds'][name])))
        rates = {name: q8_cache_fit(rows, cache) for name, rows in calibration.items()}
        if rates != evidence['rates']:
            raise ValueError('calibration drift')
        expected = {}
        for shape in VALIDATION:
            band = q8_cache_band(q8_work(*shape, workers, 2), cache)
            if all(band in r for r in rates.values()):
                estimates = {name: q8_estimate(q8_work(*shape, workers, tile), rates[name][band])
                             for name, tile in TILES.items()}
                expected[shape] = dict(shape=list(shape), band=band, estimates=estimates)
        if list(expected.values()) != evidence['predictions']:
            raise ValueError('prediction mismatch')
        ids = db.execute("""SELECT id FROM runtime_trials_v1
                            WHERE json_extract(payload, '$.context.prediction')=?""", (prediction_id,))
        routes = []
        for key, in ids:
            if key in excluded:
                continue
            trial = read(db, key, 'validation', excluded)
            shape = tuple(trial['context']['shape'])
            if shape not in expected or trial['context'] != dict(ctx, shape=list(shape), prediction=prediction_id):
                raise ValueError('unmatched or duplicate validation')
            forecast = expected.pop(shape)
            decision = q8_decision({k: v['seconds'] for k, v in forecast['estimates'].items()},
                                   trial['samples_seconds'], True)
            if trial['evidence'] != dict(**forecast, **decision):
                raise ValueError('route decision mismatch')
            if decision['selected'] == 'wide':
                routes.append((*shape, workers))
        if expected:
            raise ValueError('missing validation')
        return q8_header(routes)


def lowered_header(path, keys, *, check_native=False):
    """Merge plans only for the same graph, calibration and execution environment."""
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('unique nonempty plan IDs required')
    routes, seen = [], set()
    identity = None
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        excluded = set()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
            excluded = {r[0] for r in db.execute('SELECT invalid_id FROM runtime_trial_corrections_v1')}
        for key in keys:
            plan = read(db, key, 'lowered_q8_plan', excluded)
            ctx = dict(plan['context'])
            frozen = ctx.pop('forecast')
            current = {k: v for k, v in ctx.items()
                       if k not in ('rows', 'measured_utc', 'rates', 'row_calibration')}
            if identity is not None and current != identity:
                raise ValueError('mixed execution profiles')
            identity = current
            forecast = read(db, frozen, 'lowered_q8_forecast', excluded)
            if forecast['context'] != ctx or forecast['family'] != plan['family']:
                raise ValueError('forecast context mismatch')
            expected = forecast['evidence']
            reports = plan['evidence']['reports']
            if len(reports) != len(expected) or not reports:
                raise ValueError('incomplete plan')
            selected = []
            native_cost = plan_cost = 0.
            for row, report in zip(expected, reports):
                measurement = read(db, report['id'], 'lowered_q8_measurement', excluded)
                shape = tuple(row['shape'])
                if (shape in seen or shape[0] != ctx['rows'] or measurement['family'] != plan['family']
                        or measurement['context'] != dict(ctx, shape=list(shape), forecast=frozen)):
                    raise ValueError('duplicate or unmatched measurement')
                seen.add(shape)
                decision = q8_decision(row['seconds'], measurement['samples_seconds'], True)
                if (measurement['evidence'] != dict(**row, **decision)
                        or report['selected'] != decision['selected']):
                    raise ValueError('measurement decision mismatch')
                if type(row['calls']) is not int or row['calls'] < 1:
                    raise ValueError('invalid call multiplicity')
                native_cost += row['calls'] * median(measurement['samples_seconds']['wide'])
                plan_cost += row['calls'] * median(measurement['samples_seconds'][decision['selected']])
                if decision['selected'] == 'wide':
                    selected.append((*shape, ctx['workers']))
            if q8_header(selected) != plan['evidence']['header']:
                raise ValueError('header mismatch')
            if check_native and plan_cost > native_cost:
                raise ValueError(f'plan {key} costs {plan_cost/native_cost:.3f}x native Q8; keep native')
            routes.extend(selected)
    return q8_header(routes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', nargs='+')
    parser.add_argument('--lowered', action='store_true')
    parser.add_argument('--check-native', action='store_true',
                        help='Veto a lowered plan if weighted measured cost exceeds the native wide path')
    parser.add_argument('--database', type=Path, default=ledger.database())
    args = parser.parse_args()
    if args.check_native and not args.lowered:
        parser.error('--check-native requires --lowered')
    if args.lowered:
        sys.stdout.write(lowered_header(args.database, args.ids, check_native=args.check_native))
    elif len(args.ids) == 1:
        sys.stdout.write(reconstruct(args.database, args.ids[0]))
    else:
        parser.error('pass one prediction ID or use --lowered')
