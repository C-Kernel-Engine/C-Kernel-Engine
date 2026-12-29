"""Audit immutable trial payloads and require every named trial for a scope to pass."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from version.v8.scripts import scheduler_cost_v8 as scheduler
from version.v8.scripts.build_serving_coverage_inventory_v8 import inventory
from version.v8.scripts.performance_planner_v8 import runtime_gate

TRAINING = ('rmsnorm_forward', 'rmsnorm_backward', 'adamw')


def audit(path, ids=None):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        excluded = set()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
            excluded = {x[0] for x in db.execute('SELECT invalid_id FROM runtime_trial_corrections_v1')}
        results = {}
        for key, raw in db.execute('SELECT id,payload FROM runtime_trials_v1 ORDER BY id'):
            if key in excluded or (ids is not None and key not in ids):
                continue
            if hashlib.sha256(raw.encode()).hexdigest() != key:
                raise ValueError(f'corrupt record {key}')
            record = json.loads(raw)
            family, phase = record['family'], record['phase']
            ctx = record['context']
            refs = ('torch',) if family == 'training_primitives' and phase in TRAINING else ledger.RIVALS[1:]
            verdict = runtime_gate(record['samples_seconds'], record['verified'], refs)
            if phase.startswith('cpu_projection_') and 'scheduler' in ctx:
                if ctx['scheduler'] != scheduler.POLICY:
                    raise ValueError('unsupported scheduler policy')
                observations = scheduler.projection(record['evidence']['scheduler'], ledger.RIVALS)
                load = scheduler.guard(observations.values())
                if load != 'clear' and verdict['status'] != 'unverified':
                    verdict.update(raw_status=verdict['status'], status='scheduler_'+load)
            results[key] = dict(family=family, phase=phase, cpu=ctx['cpu'], **verdict)
        if ids is not None and set(results) != set(ids):
            raise ValueError('missing or superseded record')
        return results


def coverage():
    # Circuit declarations are an inventory, never proof of execution.
    return sorted({(r['family'], r['circuit']) for r in inventory()['rows']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ledger.database())
    parser.add_argument('--require', nargs='+', help='Explicit trial IDs, fail unless all qualify')
    args = parser.parse_args()
    if args.require and len(set(args.require)) != len(args.require):
        parser.error('duplicate trial ID')
    rows = audit(args.database, args.require)
    print(json.dumps(dict(circuits=coverage(), trials=rows), sort_keys=True, allow_nan=False))
    if args.require and any(row['status'] != 'within_5pct' for row in rows.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
