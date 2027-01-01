"""Calibrate ordered Q8 on a generated bundle. Replay SQLite evidence before compilation."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger, scheduler_probe as probe
from benchmarks.plan_generated_session import request
from version.v8.scripts import scheduler_cost_v8 as scheduler

PHASE = 'ordered_q8_session'
ROUTES = ('x4', 'cke')


def trace(lib, prompt):
    """Collect actual calls on a separate untimed request."""
    with tempfile.TemporaryFile() as log:
        original = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            os.environ['CK_TRACE_Q8_SERIAL_PANEL'] = '1'
            result = request(lib, prompt)
        finally:
            os.environ.pop('CK_TRACE_Q8_SERIAL_PANEL', None)
            os.dup2(original, 2)
            os.close(original)
        log.seek(0)
        shapes = sorted({tuple(map(int, line.split()[1:])) for line in log
                         if line.startswith(b'q8_panel ')})
    return shapes, result


def collect(lib, prompt, ctx, database):
    os.environ.pop("CK_DISABLE_Q8_SERIAL_PANEL", None)
    shapes, warm = trace(lib, prompt)
    steps, hashes, observations = ({k: [] for k in ROUTES} for _ in range(3))
    # Six ABBA repetitions balance ordering bias across the two timed routes.
    for name in (ROUTES + ROUTES[::-1]) * 6:
        if name == 'x4':
            os.environ['CK_DISABLE_Q8_SERIAL_PANEL'] = '1'
        else:
            os.environ.pop('CK_DISABLE_Q8_SERIAL_PANEL', None)
        start = probe.workers()
        times, digest = request(lib, prompt)
        observations[name].append(probe.delta(start, probe.workers()))
        steps[name].append(times)
        hashes[name].append(digest)
    evidence = dict(shapes=shapes, warm=warm, steps=steps, logits=hashes, scheduler=observations)
    samples = {k: [t[0] for t in steps[k]] for k in ROUTES}
    return ledger.save(ctx['family'], PHASE, dict(ctx, prompt=prompt), samples, evidence,
                       verified=len(set(hashes['cke'] + hashes['x4'] + [warm[1]])) == 1,
                       path=database)


def calibrate(args):
    ctx = ledger.host()
    if len(ctx['affinity']) != 1 or any(os.getenv(k) is not None for k in (
            'CK_DISABLE_Q8_SERIAL_PANEL', 'CK_TRACE_Q8_SERIAL_PANEL',
            'CK_DEBUG_Q8_0_Q8_0_REF', 'CK_Q8_BLOCK16')):
        raise ValueError('pin one CPU and unset Q8 overrides')
    os.environ.update(CK_NUM_THREADS='1', OMP_NUM_THREADS='1')
    d = args.bundle.resolve()
    files = ('libmodel.so', 'libckernel_engine.so', 'libckernel_tokenizer.so',
             'weights.bump', 'weights_manifest.map', 'lowered_prefill_call.json')
    ctx.update(family=args.family, artifacts={k: ledger.fingerprint(d/k) for k in files},
               runner=ledger.fingerprint(__file__), scheduler=scheduler.POLICY)
    lib = ct.CDLL(str(d/'libmodel.so'))
    engine = ct.CDLL(str(d/'libckernel_engine.so'), mode=os.RTLD_NOLOAD)
    ct.CDLL(str(d/'libckernel_tokenizer.so'), mode=os.RTLD_NOLOAD)
    lib.ck_model_get_logits.restype = ct.POINTER(ct.c_float)
    lib.ck_model_kv_cache_reset.restype = lib.ck_model_free.restype = None
    if lib.ck_model_init_with_manifest(bytes(d/'weights.bump'), bytes(d/'weights_manifest.map')):
        raise RuntimeError('generated init failed')
    try:
        engine.ck_threadpool_global.restype = ct.c_void_p
        engine.ck_threadpool_n_threads.argtypes = [ct.c_void_p]
        if engine.ck_threadpool_n_threads(engine.ck_threadpool_global()) != 1:
            raise ValueError('expected one worker')
        for n in sorted(set(args.prompts)):
            if not 16 <= n <= 512 or n % 4 or n+4 > lib.ck_model_get_context_window() or lib.ck_model_get_vocab_size() <= 205:
                raise ValueError('invalid generated session')
            print(collect(lib, n, ctx, args.database), flush=True)
    finally:
        os.environ.pop('CK_DISABLE_Q8_SERIAL_PANEL', None)
        lib.ck_model_free()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=ledger.database())
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--family', required=True)
    parser.add_argument('--prompts', type=int, nargs='+', default=[32, 64, 128, 192])
    calibrate(parser.parse_args())
