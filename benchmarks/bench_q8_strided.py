"""Paired single-worker Q8 prefill comparison on identical quantized buffers."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np

import runtime_ledger as ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--database', type=Path, default=ledger.database())
    args = parser.parse_args()
    context = ledger.host()
    context.update(seed=73, reference=ledger.fingerprint(args.reference),
                   candidate=ledger.fingerprint(args.candidate))
    funcs = {}
    for name in ('reference', 'candidate'):
        fn = ct.CDLL(str(getattr(args, name).resolve())).gemm_q8_0_q8_0_m2n4_strided
        fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p] + [ct.c_int] * 3
        fn.restype = None
        funcs[name] = fn
    rng = np.random.default_rng(73)
    for m, n, k in [(1, 7, 32), (3, 6, 256), (4, 5, 1024), (7, 17, 5120),
                    (32, 128, 5120), (128, 256, 5120), (128, 256, 17408), (512, 128, 5120)]:
        x = rng.integers(256, size=(m+n, k//32, 34), dtype=np.uint8)
        x[:, :, :2].view(np.float16)[:] = rng.uniform(-1, 1, (m+n, k//32, 1))
        times = {key: [] for key in funcs}
        out = np.empty((m, n+5), np.float32)
        expected = None
        exact = True
        for i in range(13):
            for name in list(funcs)[::1 if i % 2 == 0 else -1]:
                out.fill(np.nan)
                params = (out.ctypes.data, n+5, x[m:].ctypes.data, x.ctypes.data, m, n, k)
                start = time.perf_counter_ns()
                funcs[name](*params)
                elapsed = time.perf_counter_ns() - start
                if i:
                    times[name].append(elapsed * 1e-9)
                if expected is None:
                    expected = out.tobytes()
                exact &= bool(np.isfinite(out[:, :n]).all() and np.isnan(out[:, n:]).all()
                              and out.tobytes() == expected)
        gain = np.median(times['reference']) / np.median(times['candidate'])
        key = ledger.save('q8_0', 'strided_prefill', dict(context, m=m, n=n, k=k, ldc=n+5),
                          times, dict(gain=float(gain)), verified=exact, path=args.database)
        print(json.dumps(dict(id=key, shape=[m, n, k], exact=exact, gain=float(gain))))
        if not exact:
            raise SystemExit('Q8 output mismatch')


if __name__ == '__main__':
    main()
