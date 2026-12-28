"""Serialized large-model diagnostics. Never eligible for paired dispatch promotion."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger, scheduler_probe as probe
from benchmarks.compare_generated_session import reference, request


def pinned(path, variable):
    digest = ledger.fingerprint(path)
    if digest != os.environ.get(variable):
        raise ValueError(f'expected {variable} to match {path}')
    return digest


def identity(binary):
    linked = subprocess.check_output(['ldd', str(binary)], text=True)
    deps = {}
    for line in linked.splitlines():
        name, sep, path = line.strip().partition(' => ')
        if sep and name.startswith(('libllama', 'libggml', 'libckernel_engine')):
            deps[name] = ledger.fingerprint(path.rsplit(' (', 1)[0])
    if not deps:
        raise ValueError('no runtime dependencies found')
    return dict(binary=ledger.fingerprint(binary), libraries=deps)


def record(ctx, pid, run, count, directory):
    for i in range(count):
        before = probe.workers(pid)
        steps, out = run()
        counters = probe.delta(before, probe.workers(pid))
        if out.shape != (5, ctx['vocab']) or not np.isfinite(out).all() or len(steps) != 5:
            raise ValueError('invalid session')
        digest = hashlib.sha256(out).hexdigest()
        target = directory / digest
        if not target.exists():
            out.tofile(target)
        if ledger.fingerprint(target) != digest:
            raise ValueError('corrupt logit file')
        key = ledger.save('qwen3.8-27b', 'serialized_session', dict(ctx, index=i),
                          {'steps': steps}, dict(logits=digest, scheduler=counters))
        print(json.dumps(dict(id=key, steps=steps, logits=digest)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('engine', choices=ledger.RIVALS)
    p.add_argument('binary', type=Path)
    p.add_argument('gguf', type=Path)
    p.add_argument('--bundle', type=Path)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--count', type=int, default=4, help='Includes first (cold) request')
    p.add_argument('--prompt', type=int, choices=[128, 512], default=128)
    a = p.parse_args()
    if a.count < 1 or (a.engine == 'cke') != bool(a.bundle):
        p.error('positive count required and only CKE needs --bundle')
    a.directory.mkdir(parents=True, exist_ok=True)
    binary = a.binary.resolve()
    ctx = ledger.host()
    workers = len(ctx['affinity'])
    os.environ.update(CK_NUM_THREADS=str(workers), OMP_NUM_THREADS=str(workers))
    ctx.update(engine=a.engine, prompt=a.prompt, vocab=248320, context=16384,
               workers=workers, gguf=pinned(a.gguf, 'CK_SESSION_GGUF_SHA'), build=identity(binary),
               preload=[ledger.fingerprint(x) for x in os.getenv('LD_PRELOAD', '').split(':') if x],
               retain_q4=os.getenv('CK_PREFILL_RETAIN_Q4_X8'),
               transient_q4=os.getenv('CK_EXPERIMENTAL_TRANSIENT_Q4_X8'),
               direct_q4=os.getenv('CK_EXPERIMENTAL_DIRECT_Q4_DECODE'),
               stream='forced-100-mod97-202-205-v1')
    if a.bundle:
        config = json.loads((a.bundle / 'weights_manifest.json').read_text())['config']
        if config.get('source_model_name') != 'Qwen3.8-27B':
            raise ValueError('expected Qwen3.8-27B source manifest')
        weights = a.bundle / 'weights.bump'
        manifest = a.bundle / 'weights_manifest.map'
        ctx.update(weights=pinned(weights, 'CK_SESSION_BUMP_SHA'), manifest=ledger.fingerprint(manifest))
        lib = ct.CDLL(str(binary))
        lib.ck_model_get_logits.restype = ct.POINTER(ct.c_float)
        if lib.ck_model_init_with_manifest(bytes(weights), bytes(manifest)):
            raise RuntimeError('model init failed')
        try:
            if (lib.ck_model_get_context_window(), lib.ck_model_get_vocab_size()) != (
                    ctx['context'], ctx['vocab']):
                raise ValueError('unexpected model geometry')
            record(ctx, os.getpid(), lambda: request(lib, a.prompt, capture=True), a.count, a.directory)
        finally:
            lib.ck_model_free()
    else:
        cmd = [binary, a.gguf, str(a.prompt), str(ctx['context']), str(workers)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            if proc.stdout.read(4) != np.int32(ctx['vocab']).tobytes():
                raise ValueError('unexpected reference vocabulary')
            record(ctx, proc.pid, lambda: reference(proc, ctx['vocab']), a.count, a.directory)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('reference failed')


if __name__ == '__main__':
    main()
