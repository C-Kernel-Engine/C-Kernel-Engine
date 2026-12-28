import argparse
import json
import sqlite3

import numpy as np
import pytest

from benchmarks import plan_projection_cpu as projections
from benchmarks import plan_generated_session as sessions
from benchmarks import rebuild_generated_session as generated
from benchmarks import runtime_ledger as ledger
from benchmarks.compare_projection_cpu import q6_requantized_oracle
from version.v8.scripts import projection_cost_v8 as model


def times(w):
    return {name: [1.+w/128]*12 for name in ledger.RIVALS}


def test_affine_cost_recovers_fixed_and_variable_work_in_any_order():
    widths = model.widths(1024, 64)
    rows = {w: times(w) for w in widths}
    prediction = model.forecast(1024, 64, rows, ledger.RIVALS)
    assert prediction == model.forecast(1024, 64, dict(reversed(rows.items())), ledger.RIVALS)
    assert prediction['cke'] == dict(seconds=9., jitter=0., disagreement=0., stable=True)
    assert model.evaluate(prediction, times(1024), True, ledger.RIVALS[1:])['qualified']
    assert model.evaluate(prediction, times(1024), False, ledger.RIVALS[1:])['status'] == 'unverified'
    with pytest.raises(ValueError):
        model.forecast(1024, 64, {**rows, 1024: times(1024)}, ledger.RIVALS)
    for bad in [0., -1., float('nan'), True, float('inf')]:
        rows[960]['cke'][0] = bad
        with pytest.raises(ValueError):
            model.forecast(1024, 64, rows, ledger.RIVALS)


def test_median_does_not_hide_drift_or_ratio_error():
    rows = {w: times(w) for w in model.widths(1024, 64)}
    rows[960]['cke'] = [8., 9.]*6
    prediction = model.forecast(1024, 64, rows, ledger.RIVALS)
    assert not prediction['cke']['stable']
    assert model.evaluate(prediction, times(1024), True, ledger.RIVALS[1:])['status'] == 'unstable_calibration'
    rows[960] = times(960)
    prediction = model.forecast(1024, 64, rows, ledger.RIVALS)
    prediction['cke']['seconds'] *= .96
    for name in ledger.RIVALS[1:]:
        prediction[name]['seconds'] *= 1.04
    verdict = model.evaluate(prediction, times(1024), True, ledger.RIVALS[1:])
    assert verdict['status'] == 'prediction_miss' and not verdict['qualified']


def test_q6_diagnostic_does_not_change_reference():
    logical = np.zeros((1, 64), dtype='f4')
    logical[0, :2] = [3, -1]
    x = np.ones((1, 64), dtype='f4')
    y = q6_requantized_oracle(x, logical)
    assert y[0, 0] == 85*float(np.float16(3/127))
    assert (x @ logical.T)[0, 0] == 2


@pytest.mark.parametrize('settle', [False, True])
def test_projection_replay_excludes_superseded_anchor(tmp_path, monkeypatch, settle):
    db = tmp_path/'ledger'
    monkeypatch.setenv('CK_PERFORMANCE_LEDGER', str(db))
    monkeypatch.setenv('CK_NUM_THREADS', '1')
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.setattr(projections.os, 'sched_getaffinity', lambda _: {0})
    monkeypatch.setattr(projections, 'adapter_identity', lambda path: str(path))
    path = tmp_path/'binary'
    path.write_bytes(b'fixture')
    args = argparse.Namespace(cke=path, ik=path, llama=path, library=path, width=1024,
                              depth=1024, step=64, rows=[128], formats=['q5_0'], family='test', settle=settle)
    calls = []

    def compare(opts, adapters, builds, kind, m, directory, *, record):
        calls.append((opts.width, record.get('prime', False)))
        if opts.width == 1024:
            with sqlite3.connect(db) as conn:
                assert conn.execute("SELECT id FROM runtime_trials_v1 WHERE phase='projection_prediction'").fetchone()[0] == record['forecast_id']
        ctx = dict(ledger.host(), builds=builds, shape=[m, opts.width, opts.depth], weight=kind,
                   workers=1, activation='fp32', runner='fake', seed=73, x='input', **record)
        samples = times(opts.width)
        checks = {name: [dict(exact=True)]*13 for name in ledger.RIVALS}
        checks['scheduler'] = {name: [None]*12 for name in ledger.RIVALS}
        key = ledger.save('test', 'cpu_projection_'+kind, ctx, samples, checks, verified=True)
        return key, samples, True, projections.scheduler.projection(checks['scheduler'], ledger.RIVALS)

    monkeypatch.setattr(projections, 'compare', compare)
    result, = projections.run(args, tmp_path)
    anchors = model.widths(1024, 64)
    if settle:
        assert calls[:4] == [(w, True) for w in anchors]
        assert calls[4:] == [(w, False) for w in (896, 1088, 960, 1152, 1024)]
    else:
        assert calls == [(w, False) for w in (*anchors, 1024)]
    assert projections.replay(db, result['id']) == result
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE runtime_trial_corrections_v1 AS SELECT id AS invalid_id "
                     "FROM runtime_trials_v1 WHERE phase='cpu_projection_q5_0' LIMIT 1")
    with pytest.raises(ValueError, match='superseded'):
        projections.replay(db, result['id'])


def test_generated_replay_validates_step_totals(tmp_path, monkeypatch):
    db = tmp_path/'ledger'
    monkeypatch.setenv('CK_PERFORMANCE_LEDGER', str(db))
    monkeypatch.setattr(sessions, 'request', lambda lib, n: ([n/128]+[.1]*4, 'same'))
    ctx = dict(cpu='cpu', affinity=[0], target=128, step=32, family='fixture')
    ids, samples = sessions.collect(None, model.widths(128, 32), ctx, None)
    prediction = model.forecast(128, 32, samples, sessions.PHASES)
    frozen = ledger.save('fixture', 'generated_prediction', ctx, {},
                         dict(anchors=list(ids.values()), prediction=prediction))
    target, actual = sessions.collect(None, (128,), ctx, frozen)
    proof = dict(frozen=frozen, target=target[128], prediction=prediction,
                 validation=model.session_errors(prediction, actual[128]))
    key = ledger.save('fixture', 'generated_validation', ctx, {}, proof)
    assert generated.replay(db, key)['validation']['accurate']
    with sqlite3.connect(db) as conn:
        row = json.loads(conn.execute('SELECT payload FROM runtime_trials_v1 WHERE id=?',
                                      (target[128],)).fetchone()[0])
    row['evidence']['times'][0][0] += .1
    proof['target'] = ledger.save('fixture', 'generated_session', row['context'],
                                  row['samples_seconds'], row['evidence'])
    bad = ledger.save('fixture', 'generated_validation', ctx, {}, proof)
    with pytest.raises(ValueError, match='totals'):
        generated.replay(db, bad)


def test_tile_residue_and_load_transition():
    phases = sessions.PHASES
    calibration = {}
    for n in model.widths(128, 32):
        prefill = n + (16 if n % 64 else 0)
        calibration[n] = dict(prefill=[prefill]*12, decode4=[20]*12, total=[prefill+20]*12)
    forecast = model.session_forecast(128, 32, calibration, phases, 64)
    assert forecast['prefill']['seconds'] == 128
    assert forecast['total']['seconds'] == 148
    assert not forecast['total']['stable']  # tail disagreement is still a veto
    assert len(forecast['decode4']['matched']) == 4
    with pytest.raises(ValueError, match='residue'):
        model.session_forecast(128, 32, calibration, phases, 128)
    for n in calibration:
        calibration[n]['decode4'] = [23]*6 + [17]*6
    forecast = model.session_forecast(128, 32, calibration, phases, 64)
    assert forecast['decode4']['jitter'] == 0
    assert forecast['decode4']['drift'] == pytest.approx(.3)
    assert not forecast['decode4']['stable']
