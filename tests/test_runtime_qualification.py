import sqlite3
import sys

import pytest

from benchmarks import runtime_ledger as ledger
from benchmarks.check_runtime_workflow import prepare, run
from benchmarks.runtime_qualification import audit, runtime_gate


def test_holdout_veto_and_missing_evidence():
    samples = {'cke': [1., 1.2]*6, 'fast': [1.]*12, 'slow': [2.]*12}
    grade = lambda: runtime_gate(samples, True, ('slow', 'fast'))['status']
    assert grade() == 'gap'
    samples['cke'] = [.8, 1.2]*6
    assert grade() == 'unstable'
    samples['cke'] = [.8, 1.2]*2 + [.8, .9]*4
    assert grade() == 'unstable'
    samples['cke'] = [1.05]*12
    assert grade() == 'within_5pct'
    assert runtime_gate(samples, False, ('fast',))['status'] == 'unverified'
    samples['slow'].pop()
    assert grade() == 'insufficient_pairs'
    del samples['slow']
    assert grade() == 'missing_reference'
    samples['slow'] = [True]*12
    with pytest.raises(ValueError):
        grade()


def test_snapshot_is_checked_and_superseded_trials_are_excluded(tmp_path):
    db = tmp_path / 'plan.db'
    key = ledger.save('f', 'p', dict(cpu='cpu', affinity=[1]),
                      {k: [1.]*12 for k in ledger.RIVALS}, {}, verified=True, path=db)
    assert audit(db)[key]['status'] == 'within_5pct'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE runtime_trial_corrections_v1(invalid_id TEXT)')
        conn.execute('INSERT INTO runtime_trial_corrections_v1 VALUES (?)', (key,))
    assert not audit(db)
    with pytest.raises(ValueError, match='superseded'):
        audit(db, [key])
    with sqlite3.connect(db) as conn:
        conn.execute('DELETE FROM runtime_trial_corrections_v1')
        conn.execute("UPDATE runtime_trials_v1 SET payload='{}'")
    with pytest.raises(ValueError, match='corrupt'):
        audit(db)


def test_process_gate_retains_wrong_output_and_rejects_duplicate_command(tmp_path):
    (tmp_path / 'prompt').write_bytes(b'abc')
    (tmp_path / 'oracle').write_bytes(b'xyz')
    engines = {name: dict(argv=[sys.executable, '-S', '-c',
               'import sys;sys.stdout.write(sys.stdin.read())', name], artifacts=['prompt'])
               for name in ledger.RIVALS}
    spec = dict(mode='repl', family='fixture', stdin='prompt', expected='oracle', engines=engines)
    db = tmp_path / 'measure.db'
    row = run(spec, tmp_path, db, 10)
    assert row['status'] == audit(db)[row['id']]['status'] == 'unverified'
    engines['cke'] = engines['llama.cpp']
    with pytest.raises(ValueError, match='identical'):
        prepare(spec, tmp_path)
