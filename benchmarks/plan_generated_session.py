"""Forecast warm generated-model forward and forced decode latency on one pinned CPU set."""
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
from benchmarks import runtime_ledger as ledger, scheduler_probe as probe
from version.v8.scripts import scheduler_cost_v8 as scheduler
from version.v8.scripts import projection_cost_v8 as model

PHASES = ('prefill', 'decode4', 'total')


def request(lib, n, *, capture=False):
    lib.ck_model_kv_cache_reset()
    tokens = (ct.c_int32*n)(*(100+i%97 for i in range(n)))
    size = lib.ck_model_get_vocab_size()
    digest = hashlib.sha256()
    timings = []
    outputs = []
    for step in range(5):
        start = time.perf_counter_ns()
        if step:
            code = lib.ck_model_decode(201+step, None)
        else:
            code = lib.ck_model_embed_tokens(tokens, n) or lib.ck_model_forward(None)
        ptr = lib.ck_model_get_logits()
        timings.append((time.perf_counter_ns()-start)*1e-9)
        if code or not ptr:
            raise RuntimeError('generated execution failed')
        values = np.ctypeslib.as_array(ptr, shape=(size,))
        if not np.isfinite(values).all():
            raise ValueError('nonfinite logits')
        if capture:
            outputs.append(values.copy())
        else:
            digest.update(values)
    return timings, np.stack(outputs) if capture else digest.hexdigest()


def collect(lib, lengths, ctx, forecast, *, pressure=None):
    observed = {n: [] for n in lengths}
    if pressure is not None:
        start = probe.host(ctx['affinity'])
    ids, samples = {}, {}
    records = {n: [] for n in lengths}
    for i in range(12):
        order = lengths[i % len(lengths):]+lengths[:i % len(lengths)]
        for n in order:
            if pressure is not None:
                before = probe.workers()
            records[n].append(request(lib, n))
            if pressure is not None:
                observed[n].append(probe.delta(before, probe.workers()))
    if pressure is not None:
        host = probe.host_delta(start, probe.host(ctx['affinity']))
    for n, rows in records.items():
        times, hashes = zip(*rows)
        samples[n] = dict(prefill=[v[0] for v in times], decode4=[sum(v[1:]) for v in times],
                          total=[sum(v) for v in times])
        evidence = dict(times=times, logits=hashes, repeatable=len(set(hashes)) == 1)
        if pressure is not None:
            pressure[n] = scheduler.assess(observed[n])
            evidence.update(scheduler=observed[n], host=host)
        ids[n] = ledger.save(ctx['family'], 'generated_session', dict(ctx, prompt=n, frozen=forecast),
                             samples[n], evidence)
    if any(len({h for _, h in rows}) != 1 for rows in records.values()):
        raise ValueError('logits changed across repeats')
    return ids, samples


def run(args):
    d = args.bundle.resolve()
    anchors = model.widths(args.prompt, args.step)
    if args.alignment <= 0 or 2*args.step % args.alignment:
        raise ValueError('invalid prompt alignment')
    ctx = ledger.host()
    workers = str(len(ctx['affinity']))
    os.environ.update(CK_NUM_THREADS=workers, OMP_NUM_THREADS=workers)
    files = ('libmodel.so', 'libckernel_engine.so', 'libckernel_tokenizer.so',
             'weights.bump', 'weights_manifest.map', 'lowered_prefill_call.json')
    ctx.update(family=args.family, block16=os.environ.get("CK_Q8_BLOCK16"), scheduler=scheduler.POLICY, artifacts={name: ledger.fingerprint(d/name) for name in files},
               runner=ledger.fingerprint(__file__), planner=ledger.fingerprint(model.__file__),
               target=args.prompt, step=args.step, workers=int(workers), alignment=args.alignment)
    # Preserve the generated model's dependency order. Globally preloading the
    # engine can interpose its tokenizer destructor on the bundle tokenizer.
    lib = ct.CDLL(str(d/'libmodel.so'))
    engine = ct.CDLL(str(d/'libckernel_engine.so'), mode=os.RTLD_NOLOAD)
    ct.CDLL(str(d/'libckernel_tokenizer.so'), mode=os.RTLD_NOLOAD)
    lib.ck_model_get_logits.restype = ct.POINTER(ct.c_float)
    lib.ck_model_kv_cache_reset.restype = None
    lib.ck_model_free.restype = None
    if lib.ck_model_init_with_manifest(bytes(d/'weights.bump'), bytes(d/'weights_manifest.map')):
        raise RuntimeError('could not initialize generated model')
    try:
        engine.ck_threadpool_global.restype = ct.c_void_p
        engine.ck_threadpool_n_threads.argtypes = [ct.c_void_p]
        if engine.ck_threadpool_n_threads(engine.ck_threadpool_global()) != int(workers):
            raise ValueError('threadpool does not match affinity')
        if lib.ck_model_get_context_window() < max(anchors)+4 or lib.ck_model_get_vocab_size() <= 205:
            raise ValueError('insufficient context or vocabulary')
        request(lib, anchors[0])
        pressure = {}
        ids, samples = collect(lib, anchors, ctx, None, pressure=pressure)
        baseline = scheduler.guard(pressure.values())
        prediction = model.session_forecast(args.prompt, args.step, samples, PHASES, args.alignment)
        frozen = ledger.save(args.family, 'generated_prediction', ctx, {},
                             dict(anchors=list(ids.values()), prediction=prediction, scheduler=pressure))
        targets, measured = collect(lib, (args.prompt,), ctx, frozen, pressure=pressure)
        result = dict(frozen=frozen, target=targets[args.prompt], prediction=prediction,
                      validation=scheduler.apply(model.session_errors(prediction, measured[args.prompt]),
                                                 baseline, pressure[args.prompt]['status'], session=True))
    finally:
        lib.ck_model_free()
    key = ledger.save(args.family, 'generated_validation', ctx, {}, result)
    print(json.dumps(dict(id=key, family=args.family, **result), sort_keys=True))
    return result['validation']['accurate']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--family', required=True)
    parser.add_argument('--prompt', type=int, default=128)
    parser.add_argument('--step', type=int, default=32)
    parser.add_argument('--alignment', type=int, default=64)
    parser.add_argument('--require-accurate', action='store_true')
    args = parser.parse_args()
    if not run(args) and args.require_accurate:
        raise SystemExit(1)
