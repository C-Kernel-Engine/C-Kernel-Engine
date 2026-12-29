"""Rotate three single-thread CPU projection adapters over identical binary inputs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger, scheduler_probe as probe
from version.v8.scripts import scheduler_cost_v8 as scheduler
from benchmarks.compare_runtime_gqa import adapter_identity
from benchmarks.sweep_projection_contracts import blocks
from version.v8.scripts.performance_planner_v8 import runtime_gate

FORMATS = ('fp32', 'fp16', 'bf16', 'q8_0', 'q5_0', 'q4_k', 'q5_k', 'q6_k')


def q6_requantized_oracle(x, logical):
    """Diagnostic only. Emulate ik's Q6_K to Q8_0_R8 weight conversion on this fixture."""
    groups = logical.astype(np.float32).reshape(-1, 32)
    scale = np.max(np.abs(groups), axis=1, keepdims=True) / np.float32(127)
    quantized = np.rint(groups * np.reciprocal(np.where(scale == 0, 1, scale)))
    decoded = (quantized * scale.astype(np.float16)).reshape(logical.shape)
    return x.astype(float) @ decoded.astype(float).T


def fixture(kind, m, n, k, *, diagnostic=False):
    rng = np.random.default_rng(73)
    x = rng.integers(-3, 4, (m, k)).astype('f4') / 16
    # Align 32-value ik Q8_2_X4 and 256-value Q8_K maxima. Both scales are dyadic.
    if kind.endswith('_k'):
        x[:, ::32] = -127/16
    elif kind.endswith('_0'):
        x[:, ::32] = 127/16
    w, logical = blocks(rng.integers(-7, 8, (n, k)).astype('f4') / 16, kind, rng)
    result = x, w, x.astype(float) @ logical.astype(float).T
    if diagnostic:
        return (*result, q6_requantized_oracle(x, logical) if kind == 'q6_k' else None)
    return result


def compare(args, adapters, identity, kind, m, directory, *, record=None):
    n, k = args.width, args.depth
    x, w, expected, converted = fixture(kind, m, n, k, diagnostic=True)
    x.tofile(directory/'x')
    w.tofile(directory/'w')
    ctx = dict(ledger.host(), shape=[m, n, k], weight=kind, activation='fp32', workers=1,
               seed=73, builds=identity, runner=ledger.fingerprint(__file__),
               x=hashlib.sha256(x).hexdigest(), w=hashlib.sha256(w).hexdigest(),
               oracle=hashlib.sha256(expected).hexdigest())
    samples = {name: [] for name in adapters}
    checks = {name: [] for name in adapters}
    verified = True
    diagnostic = {}
    observed = {name: [] for name in adapters}
    ctx['scheduler'] = scheduler.POLICY
    with ExitStack() as stack:
        processes = {}
        for name, binary in adapters.items():
            cmd = [binary.resolve(), str(m), str(n), str(k), str(FORMATS.index(kind)),
                   str(w.nbytes), directory/'x', directory/'w', args.library.resolve()]
            processes[name] = stack.enter_context(subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
        for i in range(13):
            if i == 1:
                host_start = probe.host(ctx['affinity'])
            names = list(processes)
            for name in names[i%3:]+names[:i%3]:
                p = processes[name]
                p.stdin.write(b's')
                p.stdin.flush()
                data = p.stdout.read(40 + m*n*4)
                if len(data) != 40 + m*n*4:
                    raise RuntimeError(f'{name} failed on {kind}. Rebuild the scheduler-aware adapters.')
                cpu, wait, voluntary, involuntary = np.frombuffer(data, np.uint64, count=4).tolist()
                if i:
                    observed[name].append(dict(cpu_ns=cpu, wait_ns=wait, voluntary=voluntary,
                                               involuntary=involuntary, threads=1) if cpu else None)
                data = memoryview(data)[32:]
                elapsed = int.from_bytes(data[:8], sys.byteorder)
                output = np.frombuffer(data, np.float32, offset=8).reshape(m, n)
                exact = np.array_equal(expected, output)
                if converted is not None and name == 'ik_llama.cpp' and not i and np.isfinite(output).all():
                    diagnostic = dict(original_max_abs=float(np.max(abs(output-expected))),
                                      requantized_max_abs=float(np.max(abs(output-converted))))
                verified &= exact
                checks[name].append(dict(exact=exact, sha=hashlib.sha256(output).hexdigest(),
                                         max_abs=float(np.max(abs(output-expected)))
                                         if np.isfinite(output).all() else None))
                if i:
                    samples[name].append(elapsed*1e-9)
        host = probe.host_delta(host_start, probe.host(ctx['affinity']))
        for p in processes.values():
            p.stdin.close()
            if p.wait(timeout=10):
                raise RuntimeError('adapter exit failure')
    if record is not None:
        ctx.update(record)
    checks.update(scheduler=observed, host=host, diagnostic=diagnostic)
    pressure = scheduler.projection(observed, ledger.RIVALS)
    key = ledger.save(args.family, 'cpu_projection_'+kind, ctx, samples, checks, verified=verified)
    if record is not None:
        return key, samples, verified, pressure
    gate = runtime_gate(samples, verified, ledger.RIVALS[1:])
    status = scheduler.guard(pressure.values())
    if status != 'clear' and verified:
        gate.update(raw_status=gate['status'], status='scheduler_'+status)
    print(json.dumps(dict(id=key, shape=[m,n,k], kind=kind, diagnostic=diagnostic, qualification=gate,
                          scheduler=pressure,
                          exact={name: all(r['exact'] for r in checks[name]) for name in adapters},
                          **ledger.summarize(samples, verified))), flush=True)
    return gate['status'] == 'within_5pct'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cke', 'llama', 'ik', 'library'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--family', required=True, help='Geometry label only')
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--rows', type=int, nargs='+', default=[1, 128])
    parser.add_argument('--formats', nargs='+', choices=FORMATS, default=FORMATS)
    parser.add_argument('--require-qualified', action='store_true')
    args = parser.parse_args()
    if (len(os.sched_getaffinity(0)) != 1 or not 1 <= args.width <= 16384 or
            not 256 <= args.depth <= 2048 or args.depth % 256 or
            any(not 1 <= m <= 512 for m in args.rows)):
        parser.error('pin one CPU, N <= 16384, M <= 512, K a multiple of 256 up to 2048')
    os.environ.update(CK_NUM_THREADS='1', OMP_NUM_THREADS='1')
    adapters = dict(zip(ledger.RIVALS, (args.cke, args.llama, args.ik)))
    identity = {name: adapter_identity(path) for name, path in adapters.items() if name != 'cke'}
    identity['cke'] = dict(binary=ledger.fingerprint(args.cke), library=ledger.fingerprint(args.library))
    with TemporaryDirectory() as folder:
        results = [compare(args, adapters, identity, kind, m, Path(folder))
                   for m in args.rows for kind in args.formats]
    if args.require_qualified and not all(results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
