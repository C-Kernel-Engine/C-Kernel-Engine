"""Transfer a frozen CPU calibration to the concrete Q8 calls of a lowered prefill."""
import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.plan_q8_contract import TILES, load, measure, shared_l3
from benchmarks.rebuild_q8_plan import read, reconstruct
from version.v8.scripts.performance_planner_v8 import (
    q8_cache_band, q8_cache_fit, q8_decision, q8_estimate, q8_header, q8_work,
)


def calls(graph, rows):
    if (graph.get('format') != 'lowered-ir-v3' or graph.get('mode') != 'prefill'
            or graph.get('errors') or type(rows) is not int or rows <= 0):
        raise ValueError('expected a valid lowered prefill graph and positive rows')
    counts = Counter()
    for op in graph['operations']:
        # Last-logit footers may materialize a single row despite the lowered
        # capacity. Only dense body calls are known to cover the prompt.
        if op.get('section') != 'body' or op['function'] != 'gemm_nt_q8_0_q8_0_contract':
            continue
        dimensions = [arg for arg in op['args'] if arg['name'] in ('M', 'N', 'K')]
        if ([d['name'] for d in dimensions] != ['M', 'N', 'K'] or
                not all(str(d['expr']).isascii() and str(d['expr']).isdecimal() for d in dimensions)):
            raise ValueError('ambiguous geometry')
        limit, n, k = (int(d['expr']) for d in dimensions)
        if rows > limit:
            raise ValueError('prompt exceeds lowered extent')
        q8_work(rows, n, k, 1, 2)
        counts[rows, n, k] += 1
    if not counts:
        raise ValueError('no supported Q8 projection')
    return sorted(counts.items())


def execute(args):
    reconstruct(args.database, args.prediction)
    with closing(sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        snapshot = read(db, args.prediction, 'prediction', set())
    ctx = ledger.host()
    threads = len(ctx['affinity'])
    domain, capacity = shared_l3(ctx['affinity'])
    ctx.update(l3_domain=domain, l3_bytes=capacity, workers=threads,
               libraries={k: ledger.fingerprint(getattr(args, k)) for k in TILES})
    for key in ('cpu', 'affinity', 'l3_domain', 'l3_bytes', 'workers', 'libraries'):
        if ctx[key] != snapshot['context'][key]:
            raise ValueError(f'calibration mismatch for {key}')
    ctx.update(calibration=args.prediction, graph=ledger.fingerprint(args.lowered),
               runner=ledger.fingerprint(__file__), seed=73, rows=args.rows)
    os.environ['CK_NUM_THREADS'] = str(threads)
    funcs = {k: load(getattr(args, k), threads) for k in TILES}
    workload = calls(json.loads(args.lowered.read_text()), args.rows)
    rates = snapshot['evidence']['rates']
    if args.refit_rows:
        # Refit using disjoint synthetic widths, before any real call is timed.
        # Keep prompt length, CPU placement and L3 pressure close to deployment.
        heldout = {shape for shape, _ in workload}
        data = {name: [] for name in TILES}
        ids = []
        for pct in (30, 97, 130, 55, 104, 160, 75, 111, 190):
            n = max(8, 8 * round(capacity * pct / (100 * 8 * 34 * 160)))
            shape = (args.rows, n, 5120)
            if shape in heldout:
                continue
            samples, exact = measure(funcs, shape)
            ids.append(ledger.save(args.family, 'q8_row_calibration', dict(ctx, shape=shape),
                                   samples, dict(target_percent=pct), verified=exact, path=args.database))
            if not exact:
                raise ValueError('row calibration mismatch')
            for name, tile in TILES.items():
                data[name].append((q8_work(*shape, threads, tile), median(samples[name])))
        rates = {name: q8_cache_fit(rows, capacity) for name, rows in data.items()}
        ctx.update(row_calibration=ids, rates=rates)
    forecast = []
    for shape, count in workload:
        band = q8_cache_band(q8_work(*shape, threads, 2), capacity)
        if any(band not in rates[k] for k in TILES):
            raise ValueError('uncalibrated cache band')
        seconds = {k: q8_estimate(q8_work(*shape, threads, t), rates[k][band])['seconds']
                   for k, t in TILES.items()}
        forecast.append(dict(shape=shape, calls=count, band=band, seconds=seconds))
    frozen = ledger.save(args.family, 'lowered_q8_forecast', ctx, {}, forecast, path=args.database)
    selected, reports = [], []
    for row in forecast:
        shape = row['shape']
        samples, exact = measure(funcs, shape)
        decision = q8_decision(row['seconds'], samples, exact)
        key = ledger.save(args.family, 'lowered_q8_measurement',
                          dict(ctx, forecast=frozen, shape=shape), samples,
                          dict(**row, **decision), verified=exact, path=args.database)
        if not exact:
            raise ValueError('output mismatch')
        if decision['selected'] == 'wide':
            selected.append((*shape, threads))
        reports.append(dict(**row, **decision, id=key,
                            observed={k: median(v) for k, v in samples.items()}))
    costs = {field: {route: sum(row['calls']*row[field][row['selected'] if route == 'plan' else route]
                                for row in reports) for route in ('pair', 'wide', 'plan')}
             for field in ('seconds', 'observed')}
    header = q8_header(selected)
    key = ledger.save(args.family, 'lowered_q8_plan', dict(ctx, forecast=frozen), {},
                      dict(reports=reports, costs=costs, header=header), path=args.database)
    with args.header.open('x') as stream:
        stream.write(header)
    print(json.dumps(dict(id=key, forecast=frozen, projections=reports, weighted_seconds=costs)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pair', 'wide', 'lowered', 'header'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--database', type=Path, default=ledger.database())
    parser.add_argument('--family', required=True)
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--prediction', required=True)
    parser.add_argument('--refit-rows', action='store_true',
                        help='Use disjoint calibration shapes at this prompt length')
    execute(parser.parse_args())
