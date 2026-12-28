"""Unscored Q8 projection diagnostics for the three CPU benchmark adapters."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.compare_runtime_gqa import adapter_identity


def fixture(m, n, k, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((m, k), dtype=np.float32)
    groups = x.reshape(-1, 32)
    maximum = np.abs(groups).max(axis=1, keepdims=True)
    inv = np.divide(np.float32(127), maximum, out=np.zeros_like(maximum), where=maximum != 0)
    scale = (maximum / np.float32(127)).astype(np.float16)
    packed = (np.rint(groups * inv).astype(float) * scale).reshape(m, k)
    d = rng.uniform(.001, .05, (n * (k // 32), 1)).astype(np.float16)
    q = rng.integers(-127, 128, (len(d), 32), dtype=np.int8)
    w = np.concatenate((d.view(np.uint8), q.view(np.uint8)), axis=1)
    logical = (q.astype(float) * d).reshape(n, k)
    return x, w, x.astype(float) @ logical.T, packed @ logical.T


def errors(output, original, packed):
    if not np.isfinite(output).all():
        return dict(finite=False)
    result = dict(finite=True)
    for key, ref in (('fp32_input', original), ('q8_input', packed)):
        delta = output.astype(float) - ref
        result[key] = dict(max_abs=float(np.max(np.abs(delta))),
                           rmse=float(np.sqrt(np.mean(delta ** 2))),
                           relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(ref)))
    return result


def run(args, folder):
    m, n, k = args.rows, args.width, args.depth
    x, w, original, packed = fixture(m, n, k, args.seed)
    x.tofile(folder/'x')
    w.tofile(folder/'w')
    ctx = dict(ledger.host(), seed=args.seed, shape=[m, n, k], builds={},
               runner=ledger.fingerprint(__file__), library=ledger.fingerprint(args.library),
               inputs=[hashlib.sha256(a).hexdigest() for a in (x, w, original, packed)])
    checks, samples = {}, {}
    for name, path in zip(ledger.RIVALS, (args.cke, args.llama, args.ik)):
        ctx['builds'][name] = ledger.fingerprint(path) if name == 'cke' else adapter_identity(path)
        cmd = [path.resolve(), str(m), str(n), str(k), '3', str(w.nbytes),
               folder/'x', folder/'w', args.library.resolve()]
        data = subprocess.check_output(cmd, input=b'rrr', timeout=60)
        stride = 8 + m*n*4
        if len(data) != stride*3:
            raise ValueError(f'{name} incomplete output')
        frames = [memoryview(data)[i:i+stride] for i in range(0, len(data), stride)]
        samples[name] = [int.from_bytes(f[:8], sys.byteorder)*1e-9 for f in frames]
        hashes = [hashlib.sha256(f[8:]).hexdigest() for f in frames]
        out = np.frombuffer(frames[0][8:], np.float32).reshape(m, n)
        checks[name] = dict(errors(out, original, packed), hashes=hashes,
                            repeatable=len(set(hashes)) == 1)
    # Never use these sequential diagnostic timings for dispatch.
    key = ledger.save('q8-quality', 'q8_diagnostic', ctx, samples, checks, verified=False)
    print(json.dumps(dict(id=key, checks=checks)))
    if not all(c['repeatable'] and c['finite'] for c in checks.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('cke', 'llama', 'ik', 'library'):
        parser.add_argument('--'+flag, type=Path, required=True)
    for flag, value in dict(seed=73, rows=128, width=2048, depth=1024).items():
        parser.add_argument('--'+flag, type=int, default=value)
    args = parser.parse_args()
    if (len(os.sched_getaffinity(0)) != 1 or not 1 <= args.rows <= 512 or
            not 1 <= args.width <= 16384 or not 256 <= args.depth <= 2048 or
            args.depth % 256 or args.seed < 0):
        parser.error('pin one CPU and use valid projection dimensions and seed')
    os.environ.update(CK_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with TemporaryDirectory() as directory:
        run(args, Path(directory))
