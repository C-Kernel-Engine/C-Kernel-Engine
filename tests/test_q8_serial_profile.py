import os
import sqlite3
import subprocess

import pytest

from benchmarks import calibrate_ordered_q8 as calibration, runtime_ledger as ledger
from benchmarks.q8_serial_profile import eligible, render


def fixture(prompt=32):
    host = ledger.host()
    ctx = dict(cpu=host['cpu'], affinity=[host['affinity'][0]], family='model',
               scheduler=calibration.scheduler.POLICY, runner='runner', prompt=prompt,
               artifacts={'libckernel_engine.so': 'a'*64, 'weights.bump': 'b'*64})
    obs = dict(cpu_ns=100, wait_ns=0, voluntary=0, involuntary=0, threads=1)
    samples = dict(cke=[1.]*12, x4=[2.]*12)
    evidence = dict(warm=([1.]*5, 'c'*64), shapes=[[prompt, 1024, 3072, 1]],
                    scheduler={name: [obs]*12 for name in samples},
                    steps={name: [[v, 1., 1., 1., 1.] for v in times]
                           for name, times in samples.items()},
                    logits={name: ['c'*64]*12 for name in samples})
    return dict(family='model', context=ctx, samples_seconds=samples,
                evidence=evidence, verified=True)


def save(path, row):
    return ledger.save(row['family'], calibration.PHASE, row['context'], row['samples_seconds'],
                       row['evidence'], verified=row['verified'], path=path)


@pytest.mark.parametrize('case', ['trace', 'logit', 'timing', 'pressure', 'total', 'order'])
def test_reject_incomplete_or_unstable_trials(case):
    row = fixture()
    assert eligible(row)
    ev = row['evidence']
    if case == 'trace':
        ev['shapes'].clear()
    elif case == 'logit':
        ev['logits']['cke'][-1] = 'd'*64
    elif case == 'timing':
        ev['steps']['cke'][2][0] = 0.5
    elif case == 'pressure':
        ev['scheduler']['x4'] = [None]*12
    elif case == 'total':
        for t in ev['steps']['cke']:
            t[-1] = 10.
    else:
        for i in range(1, 12, 2):
            ev['steps']['cke'][i][0] = row['samples_seconds']['cke'][i] = 1.95
    assert not eligible(row)


def test_replay_and_compiled_guards(tmp_path):
    db = tmp_path/'db'
    first = save(db, fixture())
    second = save(db, fixture(64))
    code = render(db, [first, second], 'a'*64)
    assert code == render(db, [second, first], 'a'*64)
    with pytest.raises(ValueError):
        render(db, [first], 'f'*64)
    other = fixture(128)
    other['context']['artifacts']['weights.bump'] = 'd'*64
    with pytest.raises(ValueError):
        render(db, [first, save(db, other)], 'a'*64)
    source = code + """
int main(void) {
    return !ck_q8_serial_profile_v1(32,1024,3072,1,1)
        || !ck_q8_serial_profile_v1(64,1024,3072,1,1)
        || ck_q8_serial_profile_v1(32,1024,3072,2,1)
        || ck_q8_serial_profile_v1(32,1024,3072,1,0)
        || ck_q8_serial_profile_v1(128,1024,3072,1,1);
}
"""
    binary = tmp_path/'check'
    subprocess.run(['cc', '-x', 'c', '-', '-o', str(binary)], input=source, text=True, check=True)
    subprocess.run(['taskset', '-c', str(min(os.sched_getaffinity(0))), binary], check=True)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE runtime_trials_v1 SET payload='{}' WHERE id=?", (first,))
    with pytest.raises(ValueError):
        render(db, [first], 'a'*64)


def test_trace_after_alternating_control(monkeypatch, tmp_path):
    def request(lib, n):
        if os.environ.get('CK_TRACE_Q8_SERIAL_PANEL') and not os.getenv('CK_DISABLE_Q8_SERIAL_PANEL'):
            os.write(2, f'q8_panel {n} 1024 3072 1\n'.encode())
        return [1.]*5, 'c'*64

    monkeypatch.setattr(calibration, 'request', request)
    monkeypatch.setenv('CK_DISABLE_Q8_SERIAL_PANEL', '1')
    db = tmp_path/'db'
    calibration.collect(None, 64, fixture()['context'], db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT json_extract(payload, '$.evidence.shapes[0][0]') "
                            "FROM runtime_trials_v1").fetchone() == (64,)


def test_new_binary_must_repeat_original_logits(tmp_path):
    from benchmarks.q8_serial_profile import revalidate
    db = tmp_path/'db'
    first = save(db, fixture())
    new = fixture()
    new['context']['artifacts']['libckernel_engine.so'] = 'f'*64
    assert revalidate(db, [first], 'a'*64, [save(db, new)], 'f'*64) == 1
    new['evidence']['warm'] = ([1.]*5, 'd'*64)
    new['evidence']['logits'] = {name: ['d'*64]*12 for name in calibration.ROUTES}
    with pytest.raises(ValueError):
        revalidate(db, [first], 'a'*64, [save(db, new)], 'f'*64)


def test_cohort_rejects_inconsistent_trial_identity(tmp_path):
    row = fixture()
    row['family'] = 'wrong'
    db = tmp_path / 'db'
    trial = save(db, row)
    with pytest.raises(ValueError, match='inconsistent calibration metadata'):
        render(db, [trial], 'a'*64)
