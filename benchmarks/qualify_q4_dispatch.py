"""Replay matched serial Q4 dispatch trials from SQLite. Emit advisory decisions only."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.plan_projection_cpu import replay
from benchmarks.runtime_ledger import read_trial as read
from version.v8.scripts.scheduler_cost_v8 import POLICY


def decide(control, candidate):
    """Require three independent repeats and separation from the old implementation."""
    if len(control) != len(candidate) or len(control) < 3:
        raise ValueError('need at least three matched repetitions per route')
    times = [[r['seconds'] for r in route] for route in (control, candidate)]
    passed = sum(r['qualified'] for r in candidate)
    if not all(r['clear'] for r in control + candidate):
        status = 'scheduler_ineligible'
    elif passed != len(candidate):
        status = 'candidate_unqualified'
    elif max(times[1]) >= min(times[0]):
        status = 'no_separation'
    else:
        status = 'panel_candidate'
    # Keep ranking error separate from timing and numerical qualification.
    observed = [median(t) for t in times]
    estimates = [median(r['forecast'] for r in route) for route in (control, candidate)]
    predicted = int(estimates[1] < estimates[0])
    fastest = int(observed[1] < observed[0])
    labels = ('control', 'panel')
    return dict(status=status, qualified=passed, repeats=len(candidate),
                predicted=labels[predicted], fastest=labels[fastest],
                regret=observed[predicted] / observed[fastest] - 1,
                forecast_seconds=estimates, observed_seconds=observed,
                worst_ratio=max(r['ratio'] for r in candidate),
                median_speedup=median(times[0])/median(times[1]),
                reports=[sorted(r['id'] for r in route) for route in (control, candidate)])


def qualify(path, keys, adapters):
    if len(set(adapters)) != 2 or len(adapters) != 2:
        raise ValueError('expected distinct control and panel adapter hashes')
    if not keys or len(keys) != len(set(keys)):
        raise ValueError('missing or repeated report')
    groups, seen, inputs = {}, set(), {}
    scope = None
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        for key in sorted(keys):
            # replay checks corrections, all four anchors, output parity and timing gates.
            result = replay(path, key)
            report = read(db, key, 'projection_validation', set())
            target = read(db, result['target'], 'cpu_projection_q4_k', set())
            ctx, sample = report['context'], target['context']
            build = ctx['builds']['cke']
            mode = adapters.index(build['binary'])
            ledger.require_trial_metadata(report, family=f'q4-dispatch-{mode}')
            if (ctx.get('scheduler') != POLICY
                    or target['verified'] is not True or sample['activation'] != 'fp32'
                    or len(ctx['affinity']) != 1):
                raise ValueError('unverified or incompatible Q4 dispatch measurement')
            identity = {k: v for k, v in ctx.items() if k not in ('shape', 'measured_utc', 'builds', 'prime_ids')}
            identity['builds'] = dict(ctx['builds'], cke=dict(library=build['library']))
            if scope is not None and identity != scope:
                raise ValueError('mixed hosts, builds or planner settings')
            scope = identity
            shape = tuple(ctx['shape'])
            fixture = [sample[k] for k in ('x', 'w', 'oracle', 'seed', 'runner')]
            if inputs.setdefault(shape, fixture) != fixture or ctx['measured_utc'] in seen:
                raise ValueError('mixed fixtures or reused measurement')
            seen.add(ctx['measured_utc'])
            verdict = result['verdict']
            groups.setdefault(shape, [[], []])[mode].append(dict(
                id=key, seconds=median(target['samples_seconds']['cke']),
                forecast=result['prediction']['cke']['seconds'],
                qualified=verdict['qualified'], ratio=verdict['measured_ratio'],
                clear=verdict['scheduler']['status'] == 'clear'))
    return dict(scope=scope, adapters=adapters, decisions=[
        dict(shape=list(shape), **decide(*groups[shape])) for shape in sorted(groups)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ledger.database())
    parser.add_argument('--control-sha', required=True)
    parser.add_argument('--panel-sha', required=True)
    parser.add_argument('reports', nargs='+', type=Path, help='JSONL from plan_projection_cpu.py')
    args = parser.parse_args()
    keys = [json.loads(line)['id'] for p in args.reports for line in p.read_text().splitlines()]
    print(json.dumps(qualify(args.database, keys, [args.control_sha, args.panel_sha]),
                     sort_keys=True, allow_nan=False))
