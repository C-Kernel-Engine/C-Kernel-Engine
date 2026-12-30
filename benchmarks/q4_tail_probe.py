"""Check native Q4 tail ownership with distinct live pointers and a borrowed hit."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from version.v8.scripts.performance_planner_v8 import q4_tail_schedule


def run(lib, matrices, m, k, transient):
    # Matrix backing arrays stay alive through the last cache clear.
    fn = lib.gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch
    fn.argtypes = [ct.c_void_p]*4+[ct.c_int]*3
    fn.restype = None
    count = lib.ck_q4k_transient_tail_releases
    count.argtypes = []
    count.restype = ct.c_size_t
    clear = lib.ck_parallel_prefill_release_transient_caches
    clear.restype = None
    clear()
    os.environ['CK_EXPERIMENTAL_TRANSIENT_Q4_TAIL'] = str(int(transient))
    n = matrices[0].shape[0]
    x = np.random.default_rng(71).standard_normal((m,k), dtype=np.float32)
    a = np.empty((m,k//256*292), np.uint8)
    pack = lib.quantize_batch_q8_k
    pack.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
    pack.restype = None
    pack(x.ctypes.data, a.ctypes.data, m, k)
    y = np.empty((m,n), np.float32)
    def call(w, rows):
        y.fill(np.nan)
        start = time.perf_counter()
        fn(a.ctypes.data, w.ctypes.data, None, y.ctypes.data, rows, n, k)
        t = time.perf_counter()-start
        if not np.isfinite(y[:rows]).all() or not np.isnan(y[rows:]).all():
            raise ValueError('incorrect output extent or nonfinite result')
        return t
    def anon():
        return next(int(x.split()[1])*1024 for x in Path('/proc/self/status').read_text().splitlines()
                    if x.startswith('RssAnon:'))
    try:
        for w in matrices:
            call(w, m-m%4)
        initial = count()
        before = anon()
        times, digests = [], []
        for w in matrices:
            times.append(call(w, m))
            digests.append(hashlib.sha256(y).hexdigest())
        after = anon()
        released = count()-initial
        if released != (len(matrices) if transient and m%4 else 0):
            raise RuntimeError('unexpected number of released tail panels')
        # Materialize one cached tail, then borrow it twice and clear it once.
        os.environ['CK_EXPERIMENTAL_TRANSIENT_Q4_TAIL'] = '0'
        call(matrices[0], m)
        os.environ['CK_EXPERIMENTAL_TRANSIENT_Q4_TAIL'] = '1'
        for _ in range(2):
            call(matrices[0], m)
            if hashlib.sha256(y).hexdigest() != digests[0]:
                raise ValueError('borrowed tail changed output')
        if count()-initial != released:
            raise RuntimeError('a borrowed cache hit was freed')
        return times, dict(hashes=digests, before=before, after=after, releases=released)
    finally:
        clear()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library', type=Path)
    p.add_argument('--n', type=int, default=8192)
    p.add_argument('--k', type=int, default=4096)
    p.add_argument('--count', type=int, default=8)
    a = p.parse_args()
    if a.count < 1 or a.n < 512 or a.k < 1024 or a.k%256:
        p.error('expected positive count, N >= 512 and K >= 1024 divisible by 256')
    lib = ct.CDLL(str(a.library.resolve()))
    if not lib.ck_q4k_packed_vnni_x8_available() or lib.ck_q4k_packed_vnni_x16_available():
        p.error('requires a VNNI x8 build without x16')
    rng = np.random.default_rng(91)
    matrices = [rng.integers(0,256,(a.n,a.k//256,144),dtype=np.uint8) for _ in range(a.count)]
    for w in matrices:
        w[:,:,:4] = np.array([.005,.007], np.float16).view(np.uint8)
    ctx = ledger.host()
    ctx.update(engine=ledger.fingerprint(a.library), runner=ledger.fingerprint(__file__),
               workers=os.environ['CK_NUM_THREADS'], n=a.n, k=a.k, count=a.count)
    for m in (16,17,18,19):
        plan = q4_tail_schedule(m, [(a.n,a.k)]*a.count, panel_budget=0)
        t, baseline = run(lib, matrices, m, a.k, False)
        u, candidate = run(lib, matrices, m, a.k, True)
        exact = baseline['hashes'] == candidate['hashes']
        key = ledger.save('q4_k', 'tail_lifetime', dict(ctx, rows=m, plan=plan),
                          dict(cached=t, bounded=u), dict(cached=baseline,bounded=candidate,exact=exact))
        print(json.dumps(dict(id=key, rows=m, exact=exact,
                              retained=[e['after']-e['before'] for e in (baseline,candidate)])),flush=True)
        if not exact:
            raise ValueError('tail mismatch')


if __name__ == '__main__':
    main()
