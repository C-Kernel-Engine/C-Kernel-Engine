import sqlite3

import pytest

from benchmarks import plan_q8_contract as runner
from benchmarks.plan_lowered_q8 import calls
from benchmarks.rebuild_q8_plan import reconstruct


def test_decode_and_ambiguous_lowered_dimensions_are_rejected():
    op = dict(section='body', function='gemm_nt_q8_0_q8_0_contract',
              args=[dict(name=k, expr=v) for k, v in zip('MNK', ['4096', '6144', '5120'])])
    graph = dict(format='lowered-ir-v3', mode='prefill', operations=[op, op, dict(op, section='footer')], errors=[])
    assert calls(graph, 128) == [((128, 6144, 5120), 2)]
    with pytest.raises(ValueError):
        calls(graph, 4097)
    with pytest.raises(ValueError):
        calls(dict(graph, mode='decode'), 128)
    op['args'][1]['expr'] = 'N + 1'
    with pytest.raises(ValueError):
        calls(graph, 128)


def test_frozen_forecast_replays_and_missing_validation_fails(tmp_path, monkeypatch):
    database = tmp_path / 'q8.db'
    for name in runner.TILES:
        (tmp_path / name).write_text(name)
    from argparse import Namespace
    args = Namespace(pair=tmp_path/'pair', wide=tmp_path/'wide', database=database)
    monkeypatch.setattr(runner.os, 'sched_getaffinity', lambda _: set(range(8)))
    monkeypatch.setattr(runner, 'shared_l3', lambda cpus: ('0-7', 32*1024**2))
    monkeypatch.setattr(runner, 'load', lambda *args: None)
    monkeypatch.setenv('CK_NUM_THREADS', '8')

    def measure(funcs, shape):
        if shape in runner.VALIDATION:
            with sqlite3.connect(database) as db:
                assert db.execute("SELECT COUNT(*) FROM runtime_trials_v1 WHERE phase='prediction'").fetchone()[0] == 1
        ops = 2*shape[0]*shape[1]*shape[2]
        return dict(pair=[ops/1e11]*12, wide=[ops/2e11]*12), True

    monkeypatch.setattr(runner, 'measure', measure)
    header = runner.execute(args)
    with sqlite3.connect(database) as db:
        key, = db.execute("SELECT id FROM runtime_trials_v1 WHERE phase='prediction'").fetchone()
    assert 'return 1;' in header
    assert reconstruct(database, key) == header
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM runtime_trials_v1 WHERE phase='validation'")
    with pytest.raises(ValueError, match='missing validation'):
        reconstruct(database, key)


def test_lowered_header_ties_each_decision_to_measurement(tmp_path):
    from benchmarks import runtime_ledger as ledger
    from benchmarks.rebuild_q8_plan import lowered_header
    from version.v8.scripts.performance_planner_v8 import q8_decision, q8_header

    db = tmp_path / 'trials.db'
    row = dict(shape=[128, 1024, 5120], calls=3, seconds=dict(pair=2., wide=1.))
    samples = dict(pair=[2.]*12, wide=[1.]*12)
    ctx = dict(cpu='test', affinity=list(range(8)), workers=8, rows=128, graph='fixture')
    frozen = ledger.save('model', 'lowered_q8_forecast', ctx, {}, [row], path=db)
    context = dict(ctx, forecast=frozen)
    proof = dict(**row, **q8_decision(row['seconds'], samples, True))
    measurement = ledger.save('model', 'lowered_q8_measurement', dict(context, shape=row['shape']),
                              samples, proof, verified=True, path=db)
    header = q8_header([(128, 1024, 5120, 8)])
    evidence = dict(reports=[dict(proof, id=measurement)], header=header)
    key = ledger.save('model', 'lowered_q8_plan', context, {}, evidence, path=db)
    assert lowered_header(db, [key], check_native=True) == header
    with pytest.raises(ValueError, match='unique'):
        lowered_header(db, [key, key])
    evidence['header'] = q8_header([])
    wrong = ledger.save('model', 'lowered_q8_plan', context, {}, evidence, path=db)
    with pytest.raises(ValueError, match='header mismatch'):
        lowered_header(db, [wrong])


def test_native_budget_blocks_an_unprofitable_plan(tmp_path):
    from benchmarks import runtime_ledger as ledger
    from benchmarks.rebuild_q8_plan import lowered_header
    from version.v8.scripts.performance_planner_v8 import q8_decision, q8_header

    db = tmp_path / 'trials.db'
    row = dict(shape=[128, 1024, 5120], calls=4, seconds=dict(pair=2., wide=.5))
    samples = dict(pair=[2.]*12, wide=[1.]*12)
    ctx = dict(cpu='test', affinity=list(range(8)), workers=8, rows=128, graph='fixture')
    forecast = ledger.save('model', 'lowered_q8_forecast', ctx, {}, [row], path=db)
    context = dict(ctx, forecast=forecast)
    proof = dict(**row, **q8_decision(row['seconds'], samples, True))
    key = ledger.save('model', 'lowered_q8_measurement', dict(context, shape=row['shape']),
                      samples, proof, verified=True, path=db)
    plan = ledger.save('model', 'lowered_q8_plan', context, {},
                       dict(reports=[dict(proof, id=key)], header=q8_header([])), path=db)
    assert lowered_header(db, [plan]) == q8_header([])
    with pytest.raises(ValueError, match='keep native'):
        lowered_header(db, [plan], check_native=True)


def test_smoke_import_is_idempotent_and_never_qualifies(tmp_path):
    import json
    from benchmarks.import_runtime_smoke import collect, phases
    from benchmarks.runtime_qualification import audit

    output = '\x1b[90mprompt eval:  10.20 ms / 20 tokens (0.51 ms/tok)\n decode:  3.12 ms / 2 runs'
    assert phases(output)['decode'] == (.00312, 2)
    with pytest.raises(ValueError):
        phases(output + '\n' + output)
    path = tmp_path / 'smoke.json'
    report = dict(family_id='fixture', mode='fast', status='PASS',
                  prompts=[dict(prompt_id='hello', status='PASS', stdout=output)])
    path.write_text(json.dumps(report))
    db = tmp_path / 'ledger.db'
    assert collect(path, 'test', db) == collect(path, 'test', db)
    rows = audit(db)
    assert len(rows) == 2 and all(v['status'] == 'unverified' for v in rows.values())


def test_column_replay_requires_predictions_and_uncorrected_samples(tmp_path, monkeypatch):
    import json
    from argparse import Namespace
    from benchmarks import plan_q8_columns as columns
    from benchmarks.rebuild_q8_columns import rebuild
    path = tmp_path / 'trial.db'
    graph = tmp_path / 'graph'
    op = dict(section='body', function='gemm_nt_q8_0_q8_0_contract',
              args=[dict(name=k, expr=v) for k, v in zip('MNK', ['512', '1024', '5120'])])
    graph.write_text(json.dumps(dict(format='lowered-ir-v3', mode='prefill', operations=[op])))
    for name in ['four', 'eight']:
        (tmp_path/name).write_text(name)
    monkeypatch.setenv('CK_PERFORMANCE_LEDGER', str(path))
    monkeypatch.setenv('CK_NUM_THREADS', '8')
    monkeypatch.setattr(columns, 'supports_vnni', lambda: True)
    monkeypatch.setattr(columns.ledger, 'host', lambda: dict(cpu='fixture', affinity=list(range(8))))
    monkeypatch.setattr(columns, 'shared_l3', lambda cpus: ('0-7', 32*1024**2))
    monkeypatch.setattr(columns, 'load', lambda *args: None)

    def measure(funcs, shape):
        if shape[1] == 1024:
            with sqlite3.connect(path) as db:
                assert db.execute("SELECT id FROM runtime_trials_v1 WHERE phase='q8_columns_prediction'").fetchone()
        return dict(four=[2.]*12, eight=[1.]*12), True

    monkeypatch.setattr(columns, 'measure', measure)
    header = tmp_path/'routes.h'
    columns.execute(Namespace(four=tmp_path/'four', eight=tmp_path/'eight', family='fixture',
                              rows=[128], lowered=graph, header=header))
    with sqlite3.connect(path) as db:
        key, = db.execute("SELECT id FROM runtime_trials_v1 WHERE phase='q8_columns_plan'").fetchone()
        assert 'return 1;' in header.read_text()
        assert rebuild(path, key) == header.read_text()
        db.execute("CREATE TABLE runtime_trial_corrections_v1 AS SELECT id AS invalid_id "
                   "FROM runtime_trials_v1 WHERE phase='q8_columns_calibration'")
    with pytest.raises(ValueError, match='superseded'):
        rebuild(path, key)
