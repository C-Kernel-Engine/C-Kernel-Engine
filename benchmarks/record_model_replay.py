"""Record resident CKE last-logit CPU replay on trusted v8 bundles, one process per bundle."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

import runtime_ledger as ledger


def run(args):
    root = args.bundle.resolve()
    ctx = ledger.host()
    workers = len(ctx['affinity'])
    os.environ['CK_NUM_THREADS'] = str(workers)
    lib = ct.CDLL(str(root / 'libmodel.so'))
    lib.ck_model_get_logits.restype = ct.c_void_p
    lib.ck_model_init_with_manifest.argtypes = [ct.c_char_p, ct.c_char_p]
    lib.ck_model_embed_tokens.argtypes = [ct.POINTER(ct.c_int32), ct.c_int]
    lib.ck_model_decode.argtypes = [ct.c_int32, ct.c_void_p]
    lib.ck_model_forward.argtypes = [ct.c_void_p]
    weights = root / 'weights.bump'
    manifest = root / 'weights_manifest.map'
    engines = {Path(line.split(maxsplit=5)[5].strip()) for line in Path('/proc/self/maps').read_text().splitlines()
               if 'libckernel_engine.so' in line and 'r-xp' in line}
    if len(engines) != 1:
        raise ValueError('expected one mapped CKE engine')
    ctx.update(workers=workers, model=ledger.fingerprint(root/'libmodel.so'),
               engine=ledger.fingerprint(engines.pop()), weights=ledger.fingerprint(weights),
               manifest=ledger.fingerprint(manifest), runner=ledger.fingerprint(__file__),
               prompt=args.rows, steps=args.steps, environment={k: v for k, v in os.environ.items()
               if k in ('CK_EXPERIMENTAL_DIRECT_Q4_DECODE', 'CK_PREFILL_RETAIN_Q4_X8', 'OMP_NUM_THREADS')})
    if lib.ck_model_init_with_manifest(bytes(weights), bytes(manifest)):
        raise RuntimeError('model initialization failed')
    try:
        vocab = lib.ck_model_get_vocab_size()
        ctx['capacity'] = lib.ck_model_get_context_window()
        if (lib.ck_model_get_logits_stride() != 0 or ctx['capacity'] < args.rows + args.steps
                or vocab <= 201 + args.steps):
            raise ValueError('requires a last-logit bundle with sufficient context and vocabulary')
        ids = (ct.c_int32 * args.rows)(*(100 + i % 97 for i in range(args.rows)))
        timings, hashes = [], []
        for repeat in range(args.repeats + 1):
            lib.ck_model_kv_cache_reset()
            digest = hashlib.sha256()
            times = []
            for i in range(args.steps + 1):
                start = time.perf_counter_ns()
                rc = (lib.ck_model_decode(201+i, None) if i else
                      (lib.ck_model_embed_tokens(ids, args.rows) or lib.ck_model_forward(None)))
                logits = lib.ck_model_get_logits()
                times.append((time.perf_counter_ns()-start) * 1e-9)
                if rc or not logits or lib.ck_model_get_active_tokens() != args.rows + i:
                    raise RuntimeError('invalid execution or position')
                raw = ct.string_at(logits, vocab*4)
                if not np.isfinite(np.frombuffer(raw, np.float32)).all():
                    raise ValueError('nonfinite logits')
                digest.update(raw)
            hashes.append(digest.hexdigest())
            timings.append(times)
        exact = len(set(hashes)) == 1
        for phase, values in [('prefill', [t[0] for t in timings[1:]]),
                              ('first_decode', [t[1] for t in timings[1:]]),
                              ('decode', [sum(t[1:]) for t in timings[1:]])]:
            key = ledger.save(args.family, 'resident_' + phase, ctx, {'cke': values},
                              dict(hashes=hashes, seconds_with_warmup=timings), verified=exact,
                              path=args.database)
            print(json.dumps(dict(id=key, family=args.family, phase=phase, exact=exact,
                                  digest=hashes[0], seconds=float(np.median(values)))))
        if not exact:
            raise SystemExit('nonrepeatable logits')
    finally:
        lib.ck_model_free()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--family', required=True)
    parser.add_argument('--database', type=Path, default=ledger.database())
    parser.add_argument('--rows', type=int, default=128)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if min(args.rows, args.steps, args.repeats) < 1:
        parser.error('positive rows, steps and repeat count required')
    run(args)
