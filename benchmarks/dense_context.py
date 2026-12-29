"""Walk one continuous 16K Qwen3.8 27B session, with 32 decode steps per checkpoint."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.measure_dense_session import identity, pinned
from benchmarks import runtime_ledger as ledger, scheduler_probe as probe

VOCAB = 248320
WINDOW = 16384
CHECKPOINTS = (512, 4096, 8192, WINDOW - 32)


def schedule():
    pos = 0
    for target in CHECKPOINTS:
        while pos < target:
            n = min(512, target - pos)
            yield target, pos, n
            pos += n
        for _ in range(32):
            yield target, pos, 1
            pos += 1


def generate(lib, pos, n):
    ids = (ct.c_int32*n)(*(100+i % 97 for i in range(pos, pos+n)))
    start = time.perf_counter_ns()
    if n == 1:
        rc = lib.ck_model_decode(ids[0], None)
    else:
        rc = lib.ck_model_embed_tokens(ids, n) or lib.ck_model_forward(None)
    ptr = lib.ck_model_get_logits()
    elapsed = (time.perf_counter_ns()-start)*1e-9
    if rc or not ptr or lib.ck_model_get_active_tokens() != pos+n:
        raise RuntimeError(f'failed to append at {pos}')
    return elapsed, np.ctypeslib.as_array(ptr, shape=(VOCAB,)).copy()


def walk(ctx, pid, invoke, directory):
    for target, pos, n in schedule():
        before = probe.workers(pid)
        seconds, out = invoke(pos, n)
        counters = probe.delta(before, probe.workers(pid))
        if out.shape != (VOCAB,) or not np.isfinite(out).all():
            raise ValueError('invalid logits')
        digest = hashlib.sha256(out).hexdigest()
        path = directory / digest
        if not path.exists():
            out.tofile(path)
        if ledger.fingerprint(path) != digest:
            raise ValueError('corrupt logits')
        key = ledger.save('qwen3.8-27b', 'dense_context', dict(ctx, target=target, pos=pos, n=n),
                          {'elapsed': [seconds]}, dict(logits=digest, scheduler=counters))
        print(json.dumps(dict(id=key, target=target, pos=pos, n=n, seconds=seconds,
                              top1=int(out.argmax()), logits=digest)), flush=True)


def run_reference(binary, a, ctx):
    cmd = [binary, a.gguf, '512', str(WINDOW), str(ctx['workers'])]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if proc.stdout.read(4) != np.int32(VOCAB).tobytes():
            raise ValueError('unexpected reference vocabulary')

        def append(pos, n):
            proc.stdin.write(b'a' + np.int32(n).tobytes())
            proc.stdin.flush()
            frame = proc.stdout.read(8+4*VOCAB)
            if len(frame) != 8+4*VOCAB:
                raise RuntimeError(f'reference stopped at {pos}')
            return float(np.frombuffer(frame, np.float64, 1)[0]), np.frombuffer(frame, np.float32, offset=8)

        walk(ctx, proc.pid, append, a.directory)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('reference failed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('engine', choices=['cke', 'llama.cpp'])
    p.add_argument('binary', type=Path)
    p.add_argument('gguf', type=Path)
    p.add_argument('--bundle', type=Path)
    p.add_argument('--directory', type=Path, required=True)
    a = p.parse_args()
    if (a.engine == 'cke') != bool(a.bundle):
        p.error('only CKE requires --bundle')
    a.directory.mkdir(parents=True, exist_ok=True)
    ctx = ledger.host()
    workers = len(ctx['affinity'])
    os.environ.update(CK_NUM_THREADS=str(workers), OMP_NUM_THREADS=str(workers))
    binary = a.binary.resolve()
    ctx.update(engine=a.engine, workers=workers, gguf=pinned(a.gguf, 'CK_SESSION_GGUF_SHA'),
               build=identity(binary), stream='continuous-100-mod97-v1', vocab=VOCAB, context=WINDOW,
               flags={k: os.getenv(k) for k in ('CK_PREFILL_RETAIN_Q4_X8',
                      'CK_EXPERIMENTAL_DIRECT_Q4_DECODE', 'CK_EXPERIMENTAL_TRANSIENT_Q4_X8')},
               preload=[ledger.fingerprint(x) for x in os.getenv('LD_PRELOAD', '').split(':') if x])
    if a.bundle:
        weights = a.bundle / 'weights.bump'
        manifest = a.bundle / 'weights_manifest.map'
        config = json.loads((a.bundle / 'weights_manifest.json').read_text())['config']
        if config.get('source_model_name') != 'Qwen3.8-27B':
            raise ValueError('unexpected model')
        ctx.update(weights=pinned(weights, 'CK_SESSION_BUMP_SHA'), manifest=ledger.fingerprint(manifest))
        lib = ct.CDLL(str(binary))
        lib.ck_model_get_logits.restype = ct.POINTER(ct.c_float)
        if lib.ck_model_init_with_manifest(bytes(weights), bytes(manifest)):
            raise RuntimeError('model init failed')
        try:
            if (lib.ck_model_get_context_window(), lib.ck_model_get_vocab_size()) != (WINDOW, VOCAB):
                raise ValueError('unexpected model geometry')
            lib.ck_model_kv_cache_reset()
            walk(ctx, os.getpid(), lambda pos, n: generate(lib, pos, n), a.directory)
        finally:
            lib.ck_model_free()
    else:
        run_reference(binary, a, ctx)


if __name__ == '__main__':
    main()
