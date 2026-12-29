"""Calibrate two Q8 dispatch builds, lock predictions, then measure unseen shapes."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from version.v8.scripts.performance_planner_v8 import (
    q8_decision, q8_estimate, q8_cache_band, q8_cache_fit, q8_header, q8_work,
)

CALIBRATION = [(m, n, 5120) for m, n in
               [(8, 2048), (16, 4096), (32, 6144), (64, 5120), (128, 4096), (256, 2048)]]
CALIBRATION += [(m, n, 5120) for m, n in
                [(64, 5888), (96, 6144), (128, 6400), (64, 9216), (96, 11264), (128, 14336)]]
VALIDATION = [(128, n, k) for n, k in
              [(10240, 5120), (6144, 5120), (12288, 5120), (1024, 5120), (5120, 6144)]]
VALIDATION += [(96, 3072, 5120), (96, 6400, 5120), (96, 13312, 5120)]
TILES = dict(pair=2, wide=4)


def load(path, threads):
    lib = ct.CDLL(str(path.resolve()))
    fn = lib.gemm_nt_q8_0_q8_0_contract_parallel_dispatch
    fn.argtypes = [ct.c_void_p]*4 + [ct.c_int]*3
    fn.restype = None
    lib.ck_threadpool_global.restype = ct.c_void_p
    lib.ck_threadpool_n_threads.argtypes = [ct.c_void_p]
    if lib.ck_threadpool_n_threads(lib.ck_threadpool_global()) != threads:
        raise ValueError('thread count does not match affinity')
    return fn


def measure(funcs, shape):
    m, n, k = shape
    rng = np.random.default_rng([73, m, n, k])
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.integers(0, 256, (n, k//32, 34), dtype=np.uint8)
    w[:, :, :2].view(np.float16)[:] = rng.uniform(.001, .03, (n, k//32, 1))
    y = np.empty((m, n), dtype=np.float32)
    params = x.ctypes.data, w.ctypes.data, None, y.ctypes.data, m, n, k
    samples = {name: [] for name in funcs}
    expected = None
    exact = True
    for i in range(13):
        for name in list(funcs)[::1 if i % 2 == 0 else -1]:
            y.fill(np.nan)
            start = time.perf_counter_ns()
            funcs[name](*params)
            elapsed = time.perf_counter_ns() - start
            if i:
                samples[name].append(elapsed * 1e-9)
            if expected is None:
                expected = y.tobytes()
            exact &= bool(np.isfinite(y).all() and y.tobytes() == expected)
    return samples, exact


def shared_l3(cpus):
    domains = set()
    for cpu in cpus:
        for level in Path(f'/sys/devices/system/cpu/cpu{cpu}/cache').glob('index*'):
            if (level/'level').read_text().strip() == '3':
                size = (level/'size').read_text().strip()
                domains.add(((level/'shared_cpu_list').read_text().strip(),
                             int(size[:-1]) * {'K': 1024, 'M': 1024**2}[size[-1]]))
                break
        else:
            raise ValueError('missing L3 topology')
    if len(domains) != 1:
        raise ValueError('pin workers to one shared L3 domain')
    return domains.pop()


def execute(args):
    threads = len(os.sched_getaffinity(0))
    if threads < 2:
        raise ValueError('pin at least two physical cores')
    os.environ['CK_NUM_THREADS'] = str(threads)
    ctx = dict(ledger.host(), seed=73, workers=threads, runner=ledger.fingerprint(__file__),
               libraries={name: ledger.fingerprint(getattr(args, name)) for name in TILES})
    domain, capacity = shared_l3(ctx['affinity'])
    ctx.update(l3_domain=domain, l3_bytes=capacity, planner=ledger.fingerprint(
        Path(__file__).resolve().parents[1]/'version/v8/scripts/performance_planner_v8.py'))
    if len(set(ctx['libraries'].values())) != 2:
        raise ValueError('two distinct builds required')
    funcs = {name: load(getattr(args, name), threads) for name in TILES}
    calibration = {name: [] for name in funcs}
    ids = []
    for shape in CALIBRATION:
        samples, exact = measure(funcs, shape)
        work = {name: q8_work(*shape, threads, tile) for name, tile in TILES.items()}
        ids.append(ledger.save('q8_0', 'calibration', dict(ctx, shape=shape),
                               samples, work, verified=exact, path=args.database))
        if not exact:
            raise ValueError('calibration output mismatch')
        for name in funcs:
            calibration[name].append((work[name], median(samples[name])))
    rates = {name: q8_cache_fit(rows, capacity) for name, rows in calibration.items()}
    predictions = []
    for shape in VALIDATION:
        band = q8_cache_band(q8_work(*shape, threads, 2), capacity)
        if not all(band in rates[name] for name in TILES):
            continue
        estimates = {name: q8_estimate(q8_work(*shape, threads, tile), rates[name][band])
                     for name, tile in TILES.items()}
        predictions.append(dict(shape=shape, band=band, estimates=estimates))
    frozen = ledger.save('q8_0', 'prediction', ctx, {},
                         dict(ids=ids, rates=rates, predictions=predictions), path=args.database)
    routes = []
    ok = True
    for row in predictions:
        shape = row['shape']
        samples, exact = measure(funcs, shape)
        decision = q8_decision({k: v['seconds'] for k, v in row['estimates'].items()}, samples, exact)
        key = ledger.save('q8_0', 'validation', dict(ctx, shape=shape, prediction=frozen),
                          samples, dict(**row, **decision), verified=exact, path=args.database)
        print(json.dumps(dict(id=key, prediction_id=frozen, **row, **decision)), flush=True)
        if decision['selected'] == 'wide':
            routes.append((*shape, threads))
        ok &= exact
    if not ok:
        raise ValueError('validation output mismatch')
    return q8_header(routes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', type=Path, required=True)
    parser.add_argument('--wide', type=Path, required=True)
    parser.add_argument('--header', type=Path, required=True)
    parser.add_argument('--database', type=Path, default=ledger.database())
    args = parser.parse_args()
    header = execute(args)
    with args.header.open('x') as stream:
        stream.write(header)
