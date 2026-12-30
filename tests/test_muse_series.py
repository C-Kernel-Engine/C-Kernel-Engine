import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.forecast_muse_series import update
from benchmarks.muse_svg_series import Prefix, common_length
from version.v8.scripts.performance_planner_v8 import mixed_ring_work, ring_chunk_forecast


def test_cache_branch():
    window = np.arange(12).reshape(2, 1, 3, 2)
    full = np.arange(48).reshape(2, 1, 12, 2)
    d = SimpleNamespace(pos=5, capacity=12, sliding=[True, False], cache=[window, full])
    snapshot = Prefix(d)
    for i in range(2):
        window.fill(-1)
        full[:, :, 5:] = -1
        d.pos = 11
        snapshot.restore()
        assert d.pos == 5 and list(window.reshape(-1)) == list(range(12))
        assert np.all(full[:, :, 5:] == -1)
    assert common_length([[1]*512, [1]*512+[2]]) == 256
    assert common_length([[1]*512+[2], [1]*512+[3]]) == 512


def test_costs():
    w = mixed_ring_work(3, 3, 9, 4, [True, False], 4, 2, 8)
    assert w['query_key_pairs'] == 4*(4+4+4+4+5+6)
    assert w['cache_bytes'] == (9+4)*2*2*8*4
    assert w['snapshot_bytes'] == 4*2*2*8*4
    assert w['restore_traffic_bytes'] == 2*w['snapshot_bytes']
    assert w['overwrite_barriers'] == 2
    with pytest.raises(ValueError):
        mixed_ring_work(7, 3, 9, 4, [True, False], 4, 2, 8)


def test_prediction_and_outlier():
    def chunk(i):
        return i, mixed_ring_work(1, i, 24, 4, [True, False], 4, 2, 8)
    history = [(*chunk(i), i+2 if i != 8 else 900) for i in range(4, 12)]
    result = ring_chunk_forecast(history, [chunk(12), chunk(13)])
    assert result['forecast_seconds'] == [14, 15]
    with pytest.raises(ValueError):
        ring_chunk_forecast(history, [chunk(13)])
    with pytest.raises(ValueError):
        ring_chunk_forecast(history, [(12, dict(chunk(12)[1], cache_bytes=1))])


def test_holdout(tmp_path, monkeypatch):
    db = tmp_path/'ledger.db'
    monkeypatch.setenv('CK_PERFORMANCE_LEDGER', str(db))
    (tmp_path/'series').mkdir()
    ctx = dict(cpu='sample', affinity=[0], chunk=256, limit=512, shared=8192)
    (tmp_path/'series/plan.json').write_text(json.dumps(dict(context=ctx, lengths=dict(a=8400))))
    def step(n):
        (tmp_path/'series.log').write_text(''.join(json.dumps(dict(task='shared', tokens=i*256,
                       seconds=float(i)))+'\n' for i in range(1, n+1)))
        update(tmp_path)
    step(16)
    step(24)
    step(24)
    with sqlite3.connect(db) as conn:
        assert conn.execute('select count(*) from runtime_trials_v1').fetchone()[0] == 3
        row = conn.execute("select payload from runtime_trials_v1 where phase='svg_prefix_holdout'").fetchone()
        assert json.loads(row[0])['evidence']['within_5pct'] == 8
    with pytest.raises(ValueError, match='changed holdout'):
        step(23)
    step(24)
    path = tmp_path/'forecast-0016.json'
    tampered = json.loads(path.read_text())
    tampered['forecast_seconds'][0] = 0.01
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match='forecast or history changed'):
        step(24)


def test_review_stages():
    from benchmarks.muse_svg_session import review_prompt
    blind = review_prompt('blind')
    trace = review_prompt('trace')
    assert 'Native CLI observations' not in blind
    assert trace.startswith(blind) and 'Context 54' in trace
    with pytest.raises(ValueError):
        review_prompt('unvalidated')


def test_scheduler_window(tmp_path, monkeypatch):
    from benchmarks.observe_muse_series import record
    db = tmp_path/'ledger.db'
    monkeypatch.setenv('CK_PERFORMANCE_LEDGER', str(db))
    ctx = dict(cpu='sample', affinity=[0])
    a = (24, dict(at_ns=0, pressure_us=0, busy={}), {'1': (0, 0, 0, 0)})
    b = (32, dict(at_ns=1000000, pressure_us=100, busy={}), {'1': (700000, 300000, 2, 3)})
    assert record(ctx, a, (40, *b[1:])) is None
    key = record(ctx, a, b)
    with sqlite3.connect(db) as conn:
        row = conn.execute('select payload from runtime_trials_v1 where id=?', (key,)).fetchone()
    r = json.loads(row[0])
    assert r['evidence']['workers']['involuntary'] == 3
    assert r['evidence']['host']['host_cpu_pressure'] == .1
    assert r['summary']['verdict'] == 'unscored'


def test_decode_residency():
    from version.v8.scripts.performance_planner_v8 import decode_residency
    args = dict(private_bytes=30, mapped_weights=16, reserve_bytes=2)
    assert not decode_residency(**args, budget_bytes=48)['release_transient']
    plan = decode_residency(**args, budget_bytes=33)
    assert plan['release_transient'] and plan['deficit_bytes'] == 15
    with pytest.raises(ValueError):
        decode_residency(**args, budget_bytes=True)


def test_handoff_only_on_pressure(monkeypatch):
    from benchmarks.muse_svg_session import plan_handoff
    from unittest.mock import Mock
    readings = iter([30, 30, 30, 2])
    monkeypatch.setattr(Path, 'read_text', lambda path: f'RssAnon: {next(readings)} kB')
    lib = Mock()
    result = plan_handoff(lib, 16000, 50000, 2000)
    assert not result['before']['release_transient']
    lib.ck_parallel_prefill_release_transient_caches.assert_not_called()
    result = plan_handoff(lib, 16000, 33000, 2000)
    assert result['before']['release_transient'] and not result['after']['deficit_bytes']
    lib.ck_parallel_prefill_release_transient_caches.assert_called_once_with()
