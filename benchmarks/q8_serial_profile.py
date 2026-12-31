"""Compile a bundle-specific allowlist from paired ordered Q8 session trials."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.calibrate_ordered_q8 import PHASE, ROUTES
from benchmarks.q4_serial_profile import serial_header
from benchmarks.rebuild_q8_plan import read
from benchmarks import runtime_ledger as ledger
from version.v8.scripts import scheduler_cost_v8 as scheduler
from version.v8.scripts.performance_planner_v8 import runtime_gate


def eligible(trial):
    ctx, ev = trial['context'], trial['evidence']
    if not ev['shapes'] or ctx['scheduler'] != scheduler.POLICY or trial['verified'] is not True:
        return False
    digest = ev['warm'][1]
    if not re.fullmatch('[a-f0-9]{64}', digest):
        return False
    samples = trial['samples_seconds']
    for name in ROUTES:
        rows = ev['steps'][name]
        if (ev['logits'][name] != [digest]*12 or len(rows) != 12 or
                any(len(row) != 5 for row in rows) or samples[name] != [t[0] for t in rows]):
            return False
        for row in rows:
            ledger.summarize({'steps': row}, False)
    if scheduler.guard(scheduler.projection(ev['scheduler'], ROUTES).values()) != 'clear':
        return False
    # Require a measurable prefill improvement in both alternating orders.
    gate = runtime_gate(samples, True, ['x4'])
    if gate['status'] != 'within_5pct':
        return False
    ratio = gate['ratios']['x4']
    total = {name: [sum(t) for t in ev['steps'][name]] for name in ROUTES}
    return (max(ratio[k] for k in ('overall', 'calibration', 'holdout')) <= .95 and
            runtime_gate(total, True, ['x4'])['status'] == 'within_5pct')


def validate_trial_identity(trial):
    """Reject inconsistent ledger metadata before evaluating any route."""
    context = trial['context']
    duplicated = (context.keys() & trial.keys()) | {"family"}
    if any(key not in trial or key not in context or trial[key] != context[key] for key in duplicated):
        raise ValueError('inconsistent calibration metadata')


def cohort(database, ids, library_sha):
    if not ids or len(set(ids)) != len(ids) or not re.fullmatch('[a-f0-9]{64}', library_sha):
        raise ValueError('invalid cohort')
    shapes, prompts = set(), {}
    scope = None
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        excluded = set()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
            excluded = {r[0] for r in db.execute('SELECT invalid_id FROM runtime_trial_corrections_v1')}
        for key in sorted(ids):
            trial = read(db, key, PHASE, excluded)
            ctx = trial['context']
            current = {k: ctx[k] for k in ('family', 'artifacts', 'cpu', 'affinity', 'runner')}
            validate_trial_identity(trial)
            if (ctx['artifacts']['libckernel_engine.so'] != library_sha
                    or (scope is not None and scope != current)):
                raise ValueError('different calibration scopes')
            scope = current
            prompt = ctx['prompt']
            if prompt in prompts:
                raise ValueError('duplicate prompt')
            prompts[prompt] = None
            if not eligible(trial):
                continue
            prompts[prompt] = (trial['evidence']['warm'][1], trial['evidence']['shapes'])
            for m, n, k, bias in trial['evidence']['shapes']:
                if (any(type(x) is not int for x in (prompt, m, n, k, bias)) or m != prompt
                        or not 16 <= m <= 512 or m % 4 or not 0 < n <= 16384 or n % 8
                        or not 0 < k <= 3072 or k % 32 or bias not in (0, 1)):
                    raise ValueError('invalid traced Q8 call')
                shapes.add((m, n, k, bias))
    if not shapes:
        raise ValueError('no eligible Q8 shapes')
    return scope, shapes, {k: v for k, v in prompts.items() if v}


def revalidate(database, ids, library_sha, compiled_ids, compiled_sha):
    if library_sha == compiled_sha:
        raise ValueError('expected a distinct compiled engine')
    before, shapes, expected = cohort(database, ids, library_sha)
    after, actual, observed = cohort(database, compiled_ids, compiled_sha)
    for scope in (before, after):
        del scope['artifacts']['libckernel_engine.so']
    if before != after or shapes != actual or expected != observed:
        raise ValueError('compiled session scope, logits or qualified routes changed')
    return len(shapes)


def render(database, ids, library_sha):
    scope, shapes, _ = cohort(database, ids, library_sha)
    matches = ' ||\n          '.join(
        f'(m == {m} && n == {n} && k == {k} && bias == {bias})'
        for m, n, k, bias in sorted(shapes))
    digest = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()
    return serial_header(scope, library_sha, digest, matches, 'q8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compiled-library', type=Path)
    parser.add_argument('--compiled-ids', type=Path)
    parser.add_argument('ids', nargs='+')
    args = parser.parse_args()
    sha = ledger.fingerprint(args.library)
    if args.output and not args.compiled_ids and not args.compiled_library:
        args.output.write_text(render(args.database, args.ids, sha))
    elif not args.output and args.compiled_ids and args.compiled_library:
        count = revalidate(args.database, args.ids, sha, args.compiled_ids.read_text().split(),
                           ledger.fingerprint(args.compiled_library))
        print(f'{count} ordered Q8 routes revalidated')
    else:
        parser.error('use --output or both --compiled-library and --compiled-ids')
