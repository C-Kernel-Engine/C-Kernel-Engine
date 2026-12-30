"""Regression checks for the forced-token, three-runtime nightly gate."""
import numpy as np
import pytest

from benchmarks.compare_generated_session import ledger, quality, score


def trial():
    observed = dict(cpu_ns=1000, wait_ns=0, voluntary=0, involuntary=0, threads=1)
    evidence = dict(times={k: [[4., 1., 1., 1., 1.]] * 12 for k in ledger.RIVALS},
                    hashes={k: [k] * 13 for k in ledger.RIVALS},
                    checks={k: dict(passed=True) for k in ledger.RIVALS[1:]},
                    scheduler={k: [observed] * 12 for k in ledger.RIVALS})
    prediction = {k: dict(seconds=v, stable=True)
                  for k, v in dict(prefill=4., decode4=4., total=8.).items()}
    return evidence, prediction


def test_quality_checks_every_position():
    logits = np.ones((5, 64))
    logits[:, 0] = 1.001
    assert quality(logits, logits)['passed']
    for value in (1.002, -1., np.nan, np.inf):
        other = logits.copy()
        other[-1, -1] = value
        assert not quality(other, logits)['passed']
    assert not quality(logits[:4], logits[:4])['passed']


def test_session_qualification():
    evidence, prediction = trial()
    assert score(evidence, prediction, 'cke')[1]['passed']
    assert not score(evidence, prediction, 'different')[1]['passed']
    evidence['checks']['ik_llama.cpp']['passed'] = False
    report = score(evidence, prediction, 'cke')[1]
    assert not report['passed']
    assert report['individual']['llama.cpp']['total']['status'] == 'within_5pct'
    assert report['individual']['ik_llama.cpp']['total']['status'] == 'unverified'


@pytest.mark.parametrize('reason', ['prediction', 'contention', 'unstable', 'decode'])
def test_gate_veto(reason):
    evidence, prediction = trial()
    if reason == 'prediction':
        prediction['total']['seconds'] = 7.
    elif reason == 'contention':
        evidence['scheduler']['cke'] = [None] * 12
    elif reason == 'unstable':
        evidence['hashes']['cke'][-1] = 'changed'
    else:
        evidence['times']['cke'] = [[3., 2., 1., 1., 1.]] * 12
    assert not score(evidence, prediction, 'cke')[1]['passed']


def test_paired_control_isolates_block16(monkeypatch):
    import os
    from benchmarks import compare_generated_session as gate

    calls = []

    def request(lib, prompt, capture):
        assert capture
        calls.append((prompt, os.environ['CK_Q8_BLOCK16']))
        return [1.] * 5, np.ones((5, 4), dtype=np.float32)

    class Model:
        def ck_model_get_context_window(self):
            return 160

    monkeypatch.setenv('CK_Q8_BLOCK16', '1')
    monkeypatch.setattr(gate, 'request', request)
    checks = gate.paired_control(Model(), 128)
    assert calls == [(n, flag) for n in (32, 64, 128) for flag in ('0', '1')]
    assert all(c['passed'] for c in checks.values())
    assert os.environ['CK_Q8_BLOCK16'] == '1'
