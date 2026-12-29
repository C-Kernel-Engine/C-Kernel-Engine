import pytest

from benchmarks import runtime_ledger as ledger, scheduler_probe as probe
from benchmarks.runtime_qualification import audit
from version.v8.scripts import scheduler_cost_v8 as policy


def sample(delay):
    return dict(cpu_ns=100-delay, wait_ns=delay, voluntary=7, involuntary=1, threads=2)


def test_thread_delta_rejects_churn_and_counter_resets():
    before = {'a': (10, 20, 30, 40), 'b': (0, 0, 0, 0)}
    after = {'a': (60, 23, 33, 41), 'b': (45, 2, 4, 0)}
    assert probe.delta(before, after) == sample(5)
    assert probe.delta(after, before) is None
    assert probe.delta(None, after) is None
    assert probe.delta(before, {'a': after['a']}) is None


def test_wait_share_guard_and_unknown():
    rows = [sample(5)]*10 + [sample(50)]*2
    assert policy.assess(rows)['status'] == 'clear'
    assert policy.assess([sample(6)]+rows[1:])['status'] == 'contended'
    assert policy.assess([None]+rows[1:])['status'] == 'unknown'
    assert policy.assess([sample(100)]*12)['status'] == 'unknown'
    with pytest.raises(ValueError):
        policy.assess(rows[1:])
    with pytest.raises(ValueError):
        policy.assess([sample(-1)]+rows[1:])


def test_noisy_anchor_cannot_promote_clean_target():
    verdict = dict(qualified=True, status='accurate', errors=dict(cke=.01))
    guarded = policy.apply(verdict, 'contended', 'clear')
    assert guarded['status'] == 'scheduler_contended'
    assert guarded['raw_status'] == 'accurate' and not guarded['qualified']
    assert guarded['errors'] == verdict['errors'] and verdict['qualified']
    assert not policy.apply(dict(accurate=True), 'clear', 'unknown', session=True)['accurate']
    assert policy.apply(dict(status='unverified'), 'clear', 'contended')['status'] == 'unverified'


def test_audit_cannot_promote_delayed_reference(tmp_path):
    db = tmp_path/'trials'
    observed = {k: [sample(0)]*12 for k in ledger.RIVALS}
    observed['ik_llama.cpp'] = [sample(40)]*12
    key = ledger.save('test', 'cpu_projection_q8_0',
                      dict(cpu='test', affinity=[1], scheduler=policy.POLICY),
                      {k: [1.]*12 for k in ledger.RIVALS},
                      dict(scheduler=observed), verified=True, path=db)
    result = audit(db)[key]
    assert result['raw_status'] == 'within_5pct'
    assert result['status'] == 'scheduler_contended'


def test_host_context_uses_deltas_and_ignores_missing_counters():
    first = dict(at_ns=100, busy={'cpu1': (10,20)}, pressure_us=100)
    last = dict(at_ns=10100, busy={'cpu1': (12,24), 'cpu2': (3,5)}, pressure_us=103)
    assert probe.host_delta(first, last) == dict(window_ns=10000, host_cpu_pressure=.3,
                                                 pinned_busy={'cpu1': .5})
    assert probe.host_delta(first, dict(last, pressure_us=None))['host_cpu_pressure'] is None
