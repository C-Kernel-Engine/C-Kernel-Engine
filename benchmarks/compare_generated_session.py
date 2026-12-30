"""Compare a frozen, single-worker generated session with two CPU GGUF builds."""
import argparse
from contextlib import closing, ExitStack
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger, scheduler_probe as probe
from benchmarks.compare_runtime_gqa import adapter_identity
from benchmarks.rebuild_generated_session import replay
from benchmarks.rebuild_q8_plan import read
from benchmarks.plan_generated_session import PHASES
from version.v8.scripts import projection_cost_v8 as model, scheduler_cost_v8 as scheduler
from benchmarks.plan_generated_session import request
from version.v8.scripts.performance_planner_v8 import runtime_gate


def quality(cke, ref):
    if (cke.shape != ref.shape or cke.ndim != 2 or len(cke) != 5 or not cke.shape[1]
            or not np.isfinite(cke).all() or not np.isfinite(ref).all()):
        return dict(passed=False)
    delta = cke.astype(float) - ref
    norm = np.linalg.norm(ref.astype(float), axis=1)
    if not norm.all():
        return dict(passed=False)
    relative = np.linalg.norm(delta, axis=1) / norm
    matched = int(np.sum(cke.argmax(axis=1) == ref.argmax(axis=1)))
    return dict(passed=matched == 5 and bool(np.all(relative <= .01)),
                top1=matched, relative_l2=relative.tolist(), max_abs=float(np.abs(delta).max()))


def reference(proc, vocab):
    proc.stdin.write(b'r')
    proc.stdin.flush()
    data = proc.stdout.read(40 + 20*vocab)
    if len(data) != 40 + 20*vocab:
        raise RuntimeError('reference terminated early')
    return np.frombuffer(data, np.float64, 5).tolist(), np.frombuffer(
        data, np.float32, offset=40).reshape(5, vocab)


def collect(lib, refs, prompt, vocab):
    times, hashes, observed = ({name: [] for name in ledger.RIVALS} for _ in range(3))
    checks = {}
    cpus = sorted(os.sched_getaffinity(0))
    start = probe.host(cpus)
    for i in range(-1, 12):
        outputs = {}
        names = ledger.RIVALS
        for name in names[i%3:] + names[:i%3]:
            pid = 'self' if name == 'cke' else refs[name].pid
            before = probe.workers(pid)
            if name == 'cke':
                steps, output = request(lib, prompt, capture=True)
            else:
                steps, output = reference(refs[name], vocab)
            after = probe.workers(pid)
            outputs[name] = output
            hashes[name].append(hashlib.sha256(output).hexdigest())
            if i >= 0:
                observed[name].append(probe.delta(before, after))
                times[name].append(steps)
        if i == -1:
            checks = {name: quality(outputs['cke'], outputs[name]) for name in refs}
            checks['reference_pair'] = quality(outputs['ik_llama.cpp'], outputs['llama.cpp'])
    return dict(times=times, hashes=hashes, checks=checks, scheduler=observed,
                host=probe.host_delta(start, probe.host(cpus)))


def score(evidence, prediction, expected):
    samples = {p: {} for p in PHASES}
    for name in ledger.RIVALS:
        rows = evidence['times'][name]
        if len(rows) != 12 or any(len(t) != 5 for t in rows):
            raise ValueError('expected twelve five-step requests')
        for t in rows:
            ledger.summarize({'steps': t}, False)
        samples['prefill'][name] = [t[0] for t in rows]
        samples['decode4'][name] = [sum(t[1:]) for t in rows]
        samples['total'][name] = [sum(t) for t in rows]
    checks = evidence['checks']
    stable = all(len(evidence['hashes'][k]) == 13 and len(set(evidence['hashes'][k])) == 1
                 for k in ledger.RIVALS) and evidence['hashes']['cke'][0] == expected
    verified = stable and all(checks[k]['passed'] for k in ledger.RIVALS[1:])
    pressure = scheduler.projection(evidence['scheduler'], ledger.RIVALS)
    forecast = model.session_errors(prediction, {p: samples[p]['cke'] for p in PHASES})
    gates = {p: runtime_gate(s, verified, ledger.RIVALS[1:]) for p, s in samples.items()}
    passed = (scheduler.guard(pressure.values()) == 'clear' and forecast['accurate'] and
              all(g['status'] == 'within_5pct' for g in gates.values()))
    individual = {name: {p: runtime_gate(s, stable and checks[name]['passed'], (name,))
                         for p, s in samples.items()} for name in ledger.RIVALS[1:]}
    return samples, dict(gates=gates, individual=individual, forecast=forecast, quality=checks, stable=stable,
                         pressure=pressure, passed=passed)


def paired_control(lib, prompt):
    """Keep the engine, weights and global strict mode fixed while switching only Q8."""
    checks = {}
    for n in sorted({32, 64, prompt, 192}):
        if lib.ck_model_get_context_window() < n + 4:
            continue
        try:
            os.environ['CK_Q8_BLOCK16'] = '0'
            base_times, base = request(lib, n, capture=True)
        finally:
            os.environ['CK_Q8_BLOCK16'] = '1'
        times, values = request(lib, n, capture=True)
        checks[str(n)] = dict(quality(values, base), baseline_steps=base_times, steps=times,
                              baseline=hashlib.sha256(base).hexdigest(),
                              candidate=hashlib.sha256(values).hexdigest())
    return checks


def run(args):
    d = args.bundle.resolve()
    ctx = ledger.host()
    if len(ctx['affinity']) != 1:
        raise ValueError('pin a single worker')
    os.environ.update(CK_NUM_THREADS='1', OMP_NUM_THREADS='1')
    result = replay(ledger.database(), args.validation)
    with closing(sqlite3.connect(ledger.database())) as db:
        target = read(db, result['target'], 'generated_session', set())
    scope = target['context']
    prompt = scope['prompt']
    files = {k: ledger.fingerprint(d/k) for k in scope['artifacts']}
    if (scope.get('block16') != os.environ.get('CK_Q8_BLOCK16') or files != scope['artifacts']
            or any(ctx[k] != scope[k] for k in ('cpu', 'affinity'))
            or not 1 <= prompt <= 512):
        raise ValueError('forecast mismatch')
    gguf = ledger.fingerprint(args.gguf)
    if gguf != args.gguf_sha or files['weights.bump'] != args.bump_sha:
        raise ValueError('model pair differs from pinned conversion')
    binaries = dict(zip(ledger.RIVALS[1:], [args.llama, args.ik]))
    builds = {k: adapter_identity(v) for k, v in binaries.items()}
    for name, binary in binaries.items():
        for line in subprocess.check_output(['ldd', str(binary.resolve())], text=True).splitlines():
            soname, _, path = line.strip().partition(' => ')
            if soname.startswith('libllama'):
                builds[name]['libraries'][soname] = ledger.fingerprint(path.rsplit(' (', 1)[0])
    ctx.update(artifacts=files, gguf=gguf, builds=builds, prompt=prompt,
               validation=args.validation, runner=ledger.fingerprint(__file__))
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
            raise ValueError('unexpected thread count')
        control = paired_control(lib, prompt) if scope.get('block16') == '1' else {}
        vocab = lib.ck_model_get_vocab_size()
        with ExitStack() as stack:
            refs = {}
            for name, binary in binaries.items():
                cmd = [binary.resolve(), args.gguf.resolve(), str(prompt),
                       str(lib.ck_model_get_context_window())]
                p = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                                         stdout=subprocess.PIPE))
                if int.from_bytes(p.stdout.read(4), sys.byteorder) != vocab:
                    raise ValueError(f'{name} vocabulary mismatch or init failed')
                refs[name] = p
            evidence = collect(lib, refs, prompt, vocab)
            for p in refs.values():
                p.stdin.close()
                if p.wait(timeout=30):
                    raise RuntimeError('reference failed')
    finally:
        lib.ck_model_free()
    samples, report = score(evidence, result['prediction'], target['evidence']['logits'][0])
    report['medians'] = {p: ledger.summarize(s, False)['median_seconds'] for p, s in samples.items()}
    report['control'] = control
    report['calibration_accurate'] = result['validation']['accurate']
    report['passed'] &= result['validation']['accurate'] and all(
        row['passed'] for row in control.values())
    if control:
        report['passed'] &= control[str(prompt)]['candidate'] == evidence['hashes']['cke'][0]
    # Preserve the phase gates together. Generic latency-only promotion must not
    # bypass the forecast, scheduler, and per-step quality requirements.
    key = ledger.save(result['family'], 'session_comparison', ctx, samples['total'],
                      dict(evidence, phases=samples, report=report))
    print(json.dumps(dict(id=key, **report)), flush=True)
    return report['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bundle', 'gguf', 'llama', 'ik'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('validation', 'gguf-sha', 'bump-sha'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--require-qualified', action='store_true')
    args = parser.parse_args()
    if not run(args) and args.require_qualified:
        raise SystemExit(1)
