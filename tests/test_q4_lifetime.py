import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.lifetime_review import checked_prompt, panel_plan
from version.v8.scripts.performance_planner_v8 import arena_admission, q4_tail_schedule


def test_generated_memory_floor():
    assert not arena_admission(14730596864, 6 << 30, 2 << 30)['fits']
    assert arena_admission(14730596864, 18 << 30, 2 << 30)['fits']
    assert arena_admission(100, 120, 20)['deficit_bytes'] == 0
    with pytest.raises(ValueError):
        arena_admission(100, True, 10)


@pytest.mark.parametrize('length', [1, 16, 256, 257, 258, 259, 260, 271, 272, 8194, 10585])
def test_tail_geometry(length):
    shape = (8192, 4096)
    one = 8192*16*149
    plan = q4_tail_schedule(length, [shape]*52, panel_budget=53*one)
    batches = plan['batches']
    assert sum(batches) == length
    assert all(16 <= m <= 256 and m%4 == 0 for m in batches[:-1])
    assert min(16,length) <= batches[-1] <= 256
    assert batches[-1]%4 == length%4
    if length >= 16 and length%4:
        assert plan['cached_peak'] == 104*one
        assert plan['transient_tail'] and plan['transient_peak'] == 53*one
    else:
        assert not plan['transient_tail']
    assert plan['deficit'] == 0


def test_budget_and_aliases():
    weights = np.empty((512, 4*144), dtype=np.uint8)
    d = SimpleNamespace(w={'blk.1':weights,'blk.2':weights.view(),'output':weights},
                        kinds={name:'Q4_K' for name in ['blk.1','blk.2','output']})
    plan = panel_plan(d, 18, 2*512*4*149)
    assert plan['cached_peak'] == 2*512*4*149
    assert not plan['transient_tail']
    assert panel_plan(d,18,1)['deficit'] == plan['cached_peak']-1
    for shape in [[], [(256,1024)], [(1024,1025)]]:
        with pytest.raises(ValueError):
            q4_tail_schedule(18, shape, panel_budget=1)


def test_changed_prompt(tmp_path):
    f = tmp_path/'task'
    f.write_text('changed dossier')
    with pytest.raises(ValueError):
        checked_prompt(f)


def test_native_borrowed_cache(tmp_path):
    root = Path(__file__).resolve().parents[1]
    lib = root/'build/libckernel_engine.so'
    if not lib.exists():
        pytest.skip('build the native library for ownership checks')
    api = ct.CDLL(str(lib))
    if not api.ck_q4k_packed_vnni_x8_available() or api.ck_q4k_packed_vnni_x16_available():
        pytest.skip('requires VNNI x8 without x16')
    env = dict(os.environ, CK_NUM_THREADS='4', OMP_NUM_THREADS='4',
               CK_PERFORMANCE_LEDGER=str(tmp_path/'trial.sqlite3'))
    proc = subprocess.run([sys.executable, str(root/'benchmarks/q4_tail_probe.py'), str(lib),
                           '--count','2','--n','1024','--k','1024'],
                          env=env, capture_output=True, text=True, timeout=60, check=True)
    assert proc.stdout.count('"exact": true') == 4


def test_live_cache_prediction():
    from benchmarks.lifetime_review import memory_forecast
    d = SimpleNamespace(sliding=[True, True, True, False]*13)
    plan = q4_tail_schedule(8194, [(8192,4096)]*52, panel_budget=1 << 30)
    estimate = memory_forecast(d, plan, 4096, 8194)
    assert estimate['panels'] == 1035075584
    assert estimate['live_cache'] == (39*2048+13*8194)*2048
    assert estimate['estimated_anon'] == 4096+estimate['live_cache']+estimate['panels']


def test_alias_with_different_geometry_requires_two_packs():
    from benchmarks.lifetime_review import panel_plan
    weights = np.empty((512, 8*144), dtype=np.uint8)
    d = SimpleNamespace(w={'blk.a':weights, 'blk.b':weights.reshape(1024,4*144)},
                        kinds={'blk.a':'Q4_K','blk.b':'Q4_K'})
    assert panel_plan(d, 16, 1<<30)['cached_peak'] == 2*512*8*149
    d.w['blk.b'] = weights[:, ::2]
    with pytest.raises(ValueError, match='storage'):
        panel_plan(d, 16, 1<<30)
