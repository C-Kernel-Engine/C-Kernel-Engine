"""Compare native four-column and VNNI eight-column builds on lowered Q8 calls."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.plan_lowered_q8 import calls
from benchmarks.plan_q8_contract import load, measure, shared_l3
from version.v8.scripts.performance_planner_v8 import (
    q8_column_forecast, q8_column_header, q8_decision,
)


def supports_vnni():
    return 'avx512_vnni' in Path('/proc/cpuinfo').read_text()


def execute(args):
    ctx = ledger.host()
    workers = len(ctx['affinity'])
    domain, capacity = shared_l3(ctx['affinity'])
    os.environ['CK_NUM_THREADS'] = str(workers)
    paths = dict(four=args.four, eight=args.eight)
    if not supports_vnni() or workers < 2:
        raise ValueError('pin at least two AVX512 VNNI workers')
    ctx.update(workers=workers, l3_domain=domain, l3_bytes=capacity, seed=73,
               libraries={name: ledger.fingerprint(path) for name, path in paths.items()},
               graph=ledger.fingerprint(args.lowered), runner=ledger.fingerprint(__file__),
               planner=ledger.fingerprint(Path(__file__).resolve().parents[1] /
                                          'version/v8/scripts/performance_planner_v8.py'))
    if len(set(ctx['libraries'].values())) != 2:
        raise ValueError('identical builds')
    funcs = {name: load(path, workers) for name, path in paths.items()}
    graph = json.loads(args.lowered.read_text())
    workload = {shape: count for rows in sorted(set(args.rows))
                for shape, count in calls(graph, rows)}

    def sample(shape, phase, **links):
        samples, exact = measure(funcs, shape)
        key = ledger.save(args.family, 'q8_columns_'+phase, dict(ctx, shape=shape, **links),
                          samples, dict(exact=exact), verified=exact)
        if not exact:
            raise ValueError('bitwise mismatch')
        return key, samples, {k: median(v) for k, v in samples.items()}

    forecasts = []
    skipped = []
    for shape, count in workload.items():
        m, n, k = shape
        distance = max(8, n//128*8)
        widths = (n-distance, n+distance)
        if n <= distance or any((m, w, k) in workload for w in widths):
            skipped.append(shape)
            continue
        try:
            q8_column_forecast(shape, workers, capacity,
                               {w: dict(four=1., eight=1.) for w in widths})
        except ValueError:
            skipped.append(shape)
            continue
        calibration, keys = {}, []
        for w in widths:
            key, _, calibration[w] = sample((m, w, k), 'calibration')
            keys.append(key)
        prediction = q8_column_forecast(shape, workers, capacity, calibration)
        forecasts.append(dict(shape=shape, calls=count, calibration=keys, prediction=prediction))
    frozen = ledger.save(args.family, 'q8_columns_prediction', ctx, {},
                         dict(forecasts=forecasts, skipped=skipped))
    routes, reports = [], []
    for row in forecasts:
        shape = row['shape']
        key, times, observed = sample(shape, 'validation', frozen=frozen)
        prediction = row['prediction']
        decision = q8_decision(dict(pair=prediction['four'], wide=prediction['eight']),
                               dict(pair=times['four'], wide=times['eight']), exact=True)
        if decision['selected'] == 'wide':
            routes.append((*shape, workers))
        reports.append(dict(**row, id=key, observed=observed, **decision))
    header = q8_column_header(routes)
    result = dict(frozen=frozen, reports=reports, skipped=skipped, routes=routes, header=header)
    key = ledger.save(args.family, 'q8_columns_plan', ctx, {}, result)
    with args.header.open('x') as f:
        f.write(header)
    print(json.dumps(dict(id=key, **result)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('four', 'eight', 'lowered', 'header'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--family', required=True)
    parser.add_argument('--rows', nargs='+', type=int, required=True)
    execute(parser.parse_args())
