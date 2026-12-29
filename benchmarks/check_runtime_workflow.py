"""Time trusted process adapters with a common stdin fixture and an independent stdout oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

if __package__:
    from . import runtime_ledger as ledger
    from .runtime_qualification import runtime_gate
else:
    import runtime_ledger as ledger
    from runtime_qualification import runtime_gate


def prepare(spec, directory):
    if spec['mode'] not in ('raw', 'cli', 'repl', 'harness'):
        raise ValueError('unknown workflow')
    if not isinstance(spec['family'], str) or not spec['family'].strip():
        raise ValueError('missing family')
    if set(spec['engines']) != set(ledger.RIVALS):
        raise ValueError('need both CPU references')
    prompt = (directory / spec['stdin']).read_bytes()
    expected = (directory / spec['expected']).read_bytes()
    if not prompt or not expected.strip():
        raise ValueError('empty workload or oracle')
    commands, engines = {}, {}
    for name in ledger.RIVALS:
        entry = spec['engines'][name]
        argv = entry['argv']
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            raise ValueError('argv must be a list of strings')
        binary = (directory / argv[0]).resolve(strict=True)
        if not os.access(binary, os.X_OK) or not binary.is_file():
            raise ValueError('invalid executable')
        files = entry['artifacts']
        if not isinstance(files, list) or not files:
            raise ValueError('identify the checkpoint and adapter dependencies')
        commands[name] = [str(binary), *argv[1:]]
        engines[name] = dict(binary=ledger.fingerprint(binary), argv=argv,
                             artifacts={k: ledger.fingerprint(directory / k) for k in sorted(files)})
    if len({tuple(c) for c in commands.values()}) != 3:
        raise ValueError('identical commands cannot establish independent runtimes')
    return prompt, expected, commands, engines


def run(spec, directory, database, timeout):
    prompt, expected, commands, engines = prepare(spec, directory)
    ctx = ledger.host()
    threads = str(len(ctx['affinity']))
    env = dict(os.environ, CK_NUM_THREADS=threads, OMP_NUM_THREADS=threads,
               OPENBLAS_NUM_THREADS='1', OMP_DYNAMIC='FALSE')
    digest = lambda raw: hashlib.sha256(raw).hexdigest()
    ctx.update(engines=engines, fixture=digest(prompt), oracle=digest(expected),
               runner=ledger.fingerprint(__file__), workers=int(threads))
    samples = {k: [] for k in commands}
    checks = {k: [] for k in commands}
    order = list(commands)
    # One warmup and twelve rotations. Each half sees each engine first twice.
    for i in range(13):
        for name in order:
            start = time.perf_counter_ns()
            proc = subprocess.run(commands[name], input=prompt, stdout=subprocess.PIPE,
                                  env=env, cwd=directory, timeout=timeout, check=True)
            elapsed = time.perf_counter_ns() - start
            checks[name].append(digest(proc.stdout))
            if i:
                samples[name].append(elapsed * 1e-9)
        order = order[1:] + order[:1]
    verified = all(h == ctx['oracle'] for group in checks.values() for h in group)
    key = ledger.save(spec['family'], 'workflow_' + spec['mode'], ctx, samples,
                      checks, verified=verified, path=database)
    return dict(id=key, **runtime_gate(samples, verified, ledger.RIVALS[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='Trusted local JSON manifest')
    parser.add_argument('--database', type=Path, default=ledger.database())
    parser.add_argument('--timeout', type=int, default=1200)
    args = parser.parse_args()
    specs = json.loads(args.manifest.read_text())
    if not isinstance(specs, list) or not specs or args.timeout < 1:
        parser.error('expected nonempty manifest and positive timeout')
    failed = False
    for spec in specs:
        try:
            row = run(spec, args.manifest.resolve().parent, args.database, args.timeout)
        except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError) as exc:
            row = dict(status='error', error=str(exc))
        print(json.dumps(row, allow_nan=False), flush=True)
        failed |= row['status'] != 'within_5pct'
    raise SystemExit(int(failed))


if __name__ == '__main__':
    main()
