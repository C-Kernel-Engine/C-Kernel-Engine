import hashlib
import pytest
from benchmarks import runtime_ledger as ledger
from benchmarks.svg_feedback import feedback, shared_feedback


def test_only_frozen_checks_reach_retry(tmp_path,monkeypatch):
    monkeypatch.setenv('CK_PERFORMANCE_LEDGER', str(tmp_path/'test.db'))
    direct = dict(cpu='cpu', affinity=[0], prompt=hashlib.sha256(b'svg').hexdigest(), model='m')
    result = dict(rendered=False,strict_pass=False,reason='PRIVATE',compliance=dict(has_title=True))
    key = ledger.save('m','svg_generation',direct,{'decode':[1]},dict(assessment=result))
    retry = direct.copy()
    text = feedback('svg',retry,key)
    assert 'PRIVATE' not in text and '"has_title": true' in text
    assert retry['feedback_parent']==key and retry['prompt']==hashlib.sha256(text.encode()).hexdigest()
    with pytest.raises(ValueError):
        feedback('svg',dict(direct,model='changed'),key)
    with pytest.raises(ValueError):
        feedback('wrong',direct,key)
    second = ledger.save('m','svg_feedback',retry,{'decode':[1]},dict(assessment=result))
    with pytest.raises(ValueError):
        feedback(text,retry,second)


def test_shared_branch(tmp_path,monkeypatch):
    monkeypatch.setenv('CK_PERFORMANCE_LEDGER', str(tmp_path/'test.db'))
    ctx = dict(cpu='a',affinity=[0],engine='lib',model='m',tokenizer='tok',effort='low',
               date='sample',workers=1,limit=200,chunk=256)
    task = dict(ctx,task='rope_simd',prompt=hashlib.sha256(b'base').hexdigest())
    key = ledger.save('m','svg_shared_session',task,{'suffix':[1]},
                      dict(output=hashlib.sha256(b'bad').hexdigest()))
    direct = dict(id=key,visible='bad')
    previous = {}
    assert 'Validator results' in shared_feedback('base','rope_simd',direct,ctx,previous,tmp_path/'a.png')
    assert previous['feedback_parent']==key
    direct['visible']='tampered'
    with pytest.raises(ValueError):
        shared_feedback('base','rope_simd',direct,ctx,previous,tmp_path/'a.png')
