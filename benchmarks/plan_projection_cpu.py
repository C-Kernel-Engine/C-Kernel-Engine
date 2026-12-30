"""Freeze CPU projection forecasts before executing the target. Replay without timing."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.compare_projection_cpu import FORMATS, adapter_identity, compare
from benchmarks.runtime_ledger import read_trial as read
from version.v8.scripts import projection_cost_v8 as model, scheduler_cost_v8 as scheduler


def predict(n, step, rows):
    if any(row['verified'] is not True for row in rows.values()):
        return {}
    return model.forecast(n, step, {w: r['samples_seconds'] for w, r in rows.items()}, ledger.RIVALS)


def run(args, directory):
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError('pin one core')
    os.environ.update(CK_NUM_THREADS='1', OMP_NUM_THREADS='1')
    adapters = dict(zip(ledger.RIVALS, (args.cke, args.llama, args.ik)))
    builds = {name: adapter_identity(path) for name, path in adapters.items() if name != 'cke'}
    builds['cke'] = dict(binary=ledger.fingerprint(args.cke), library=ledger.fingerprint(args.library))
    n = args.width
    anchors = model.widths(n, args.step)
    if n % 64 or args.step % 64 or args.depth not in range(256, 2049, 256):
        raise ValueError('require aligned columns and depth')
    for kind in args.formats:
        for m in args.rows:
            if not 1 <= m <= 512:
                raise ValueError('unsupported row count')
            ctx = dict(ledger.host(), shape=[m, n, args.depth], weight=kind,
                       scheduler=scheduler.POLICY, step=args.step, builds=builds, planner=ledger.fingerprint(model.__file__),
                       runner=ledger.fingerprint(__file__))
            family = args.family

            def measure(width, frozen, **tags):
                options = argparse.Namespace(**dict(vars(args), width=width))
                return compare(options, adapters, builds, kind, m, directory,
                               record=dict(forecast_id=frozen, scope=ctx['measured_utc'], scheduler=scheduler.POLICY, **tags))

            rows, pressure = {}, {}
            # An outer pair followed by an inner pair can confuse frequency
            # ramp with curvature. Give both pairs the same mean sample index.
            order = anchors
            if getattr(args, 'settle', False):
                ctx['calibration'] = 'settled-v1'
                ctx['prime_ids'] = []
                for width in anchors:
                    key, _, exact, pressure[f'prime-{width}'] = measure(width, None, prime=True)
                    if not exact:
                        raise ValueError('unverified settling measurement')
                    ctx['prime_ids'].append(key)
                order = (anchors[0], anchors[3], anchors[2], anchors[1])
            for width in order:
                key, samples, exact, pressure[str(width)] = measure(width, None)
                rows[width] = dict(samples_seconds=samples, verified=exact, key=key)
            ids = [rows[w]['key'] for w in anchors]
            prediction = predict(n, args.step, rows)
            frozen = ledger.save(family, 'projection_prediction', ctx, {},
                                 dict(anchors=ids, prediction=prediction, scheduler=pressure))
            target, times, exact, observed = measure(n, frozen)
            verdict = model.evaluate(prediction, times, exact, ledger.RIVALS[1:])
            verdict = scheduler.apply(verdict, scheduler.baseline(pressure), scheduler.guard(observed.values()))
            result = dict(frozen=frozen, target=target, verdict=verdict)
            key = ledger.save(family, 'projection_validation', ctx, {}, result)
            yield dict(id=key, kind=kind, rows=m, prediction=prediction, **result)


def replay(path, key):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        excluded = set()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
            excluded = {r[0] for r in db.execute('SELECT invalid_id FROM runtime_trial_corrections_v1')}
        report = read(db, key, 'projection_validation', excluded)
        ctx, result = report['context'], report['evidence']
        frozen = read(db, result['frozen'], 'projection_prediction', excluded)
        if frozen['context'] != ctx or frozen['family'] != report['family']:
            raise ValueError('incompatible forecast')
        m, n, k = ctx['shape']
        kind = ctx['weight']
        common, pressure = {}, {}
        if ctx.get('scheduler', scheduler.POLICY) != scheduler.POLICY:
            raise ValueError('unsupported scheduler policy')

        def sample(trial, width, expected, prime=False):
            row = read(db, trial, 'cpu_projection_'+kind, excluded)
            c = row['context']
            identity = {name: c[name] for name in ('cpu','affinity','builds','revision','weight')}
            if (identity != {name: ctx[name] for name in identity} or c['shape'] != [m,width,k]
                    or c['scope'] != ctx['measured_utc'] or c['forecast_id'] != expected
                    or row['family'] != report['family'] or c['workers'] != 1):
                raise ValueError('trial scope mismatch')
            for field in ('runner', 'activation', 'seed', 'x'):
                if common.setdefault(field, c[field]) != c[field]:
                    raise ValueError('input or runner mismatch')
            for engine in ledger.RIVALS:
                checks = row['evidence'][engine]
                if len(checks) != 13 or (row['verified'] and any(v['exact'] is not True for v in checks)):
                    raise ValueError('inconsistent verification')
            if c.get('prime', False) is not prime or (prime and row['verified'] is not True):
                raise ValueError('invalid settling measurement')
            if c.get('scheduler') != ctx.get('scheduler'):
                raise ValueError('scheduler scope mismatch')
            if 'scheduler' in ctx:
                pressure[f'prime-{width}' if prime else str(width)] = scheduler.projection(row['evidence']['scheduler'], ledger.RIVALS)
            return row

        proof = frozen['evidence']
        anchors = model.widths(n, ctx['step'])
        if 'calibration' in ctx or 'prime_ids' in ctx:
            if ctx.get('calibration') != 'settled-v1' or 'prime_ids' not in ctx:
                raise ValueError('unknown calibration protocol')
            for w, t in zip(anchors, ctx['prime_ids'], strict=True):
                sample(t, w, None, prime=True)
        rows = {w: sample(t, w, None) for w, t in zip(anchors, proof['anchors'], strict=True)}
        prediction = predict(n, ctx['step'], rows)
        if 'scheduler' in ctx:
            if proof['scheduler'] != pressure:
                raise ValueError('scheduler evidence changed')
            baseline = scheduler.baseline(pressure)
        target = sample(result['target'], n, result['frozen'])
        verdict = model.evaluate(prediction, target['samples_seconds'], target['verified'], ledger.RIVALS[1:])
        if 'scheduler' in ctx:
            verdict = scheduler.apply(verdict, baseline, scheduler.guard(pressure[str(n)].values()))
        if prediction != proof['prediction'] or verdict != result['verdict']:
            raise ValueError('forecast or verdict changed')
        return dict(id=key, kind=kind, rows=m, prediction=prediction, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay', nargs='+')
    p.add_argument('--database', type=Path, default=ledger.database())
    p.add_argument('--settle', action='store_true',
                   help='record a settling pass and interleave the symmetric calibration pairs')
    p.add_argument('--require-qualified', action='store_true')
    p.add_argument('--require-accurate', action='store_true')
    for name in ('cke', 'llama', 'ik', 'library'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--family', default='projection')
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--depth', type=int, default=1024)
    p.add_argument('--step', type=int, default=64)
    p.add_argument('--rows', type=int, nargs='+', default=[32, 128])
    p.add_argument('--formats', nargs='+', choices=FORMATS, default=FORMATS)
    args = p.parse_args()
    if not args.replay and not all([args.cke, args.llama, args.ik, args.library]):
        p.error('supply three adapters and --library')
    os.environ['CK_PERFORMANCE_LEDGER'] = str(args.database)
    ok = accurate = True
    with TemporaryDirectory() as folder:
        results = (replay(args.database, key) for key in args.replay) if args.replay else run(args, Path(folder))
        for result in results:
            print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
            ok &= result['verdict'].get('qualified', False)
            accurate &= result['verdict']['status'] == 'accurate'
    if (args.require_qualified and not ok) or (args.require_accurate and not accurate):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
