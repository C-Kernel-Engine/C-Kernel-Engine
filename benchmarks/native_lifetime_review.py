"""Run the identical source audit via a generated native CKE decoder."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from benchmarks.lifetime_review import checked_prompt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cli', 'bundle', 'prompt', 'out'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--family', required=True)
    p.add_argument('--limit', type=int, default=2048)
    p.add_argument('--budget-mib', type=int, required=True)
    p.add_argument('--reserve-mib', type=int, required=True)
    args = p.parse_args()
    checked_prompt(args.prompt)
    d = args.bundle.resolve()
    from version.v8.scripts.performance_planner_v8 import arena_admission
    source = (d/'model_v8.c').read_text()
    sizes = re.findall(r'^#define BUMP_TOTAL_SIZE (\d+)ULL$', source, re.M)
    if len(sizes) != 1 or not 0 < args.limit < 16384:
        p.error('expected one generated arena size and a valid output budget')
    admission = arena_admission(int(sizes[0]), args.budget_mib << 20, args.reserve_mib << 20)
    ctx = ledger.host()
    ctx.update(arena=admission, source=ledger.fingerprint(d/'model_v8.c'))
    if not admission['fits']:
        ctx.update(prompt=ledger.fingerprint(args.prompt), task='q4_source_lifetime')
        ledger.save(args.family, 'arena_rejected', ctx, {}, {'reason':'arena exceeds budget'})
        p.error('compiled arena plus reserve exceeds budget')
    ctx.update(task='q4_source_lifetime', prompt=ledger.fingerprint(args.prompt),
               limit=args.limit, context=16384, cli=ledger.fingerprint(args.cli),
               files={n:ledger.fingerprint(d/n) for n in ('libmodel.so','libckernel_engine.so',
                      'libckernel_tokenizer.so','weights.bump','weights_manifest.map')})
    args.out.mkdir(parents=True, exist_ok=False)
    trace = args.out/'trace.json'
    cmd = [str(args.cli.resolve()), '--lib', str(d/'libmodel.so'), '--weights', str(d/'weights.bump'),
           '--manifest', str(d/'weights_manifest.map'), '--prompt-file', str(args.prompt), '--context', '16384',
           '--max-tokens', str(args.limit), '--temperature', '0', '--token-trace-json', str(trace)]
    n = str(len(ctx['affinity']))
    with (args.out/'response.txt').open('wb') as out, (args.out/'stderr').open('wb') as err:
        start = time.perf_counter()
        run = subprocess.run(cmd, env=dict(os.environ, LD_LIBRARY_PATH=str(d), CK_NUM_THREADS=n,
                             OMP_NUM_THREADS=n), stdout=out, stderr=err, timeout=7200)
        duration = time.perf_counter()-start
    samples = {'wall':[duration]}
    evidence = dict(exit=run.returncode, output=ledger.fingerprint(args.out/'response.txt'))
    if trace.exists():
        data = json.loads(trace.read_text())
        evidence.update(trace=ledger.fingerprint(trace), prompt_tokens=data['prompt_tokens'],
                        generated=data['generated_tokens'], stop=data['stop_reason'])
        for phase in ('prefill','decode'):
            if data[phase+'_time_ms'] > 0:
                samples[phase] = [data[phase+'_time_ms']/1000]
    key = ledger.save(args.family, 'repository_review', ctx, samples, evidence)
    (args.out/'trial.id').write_text(key)
    print(key, samples, evidence, flush=True)
    if run.returncode or not trace.exists():
        raise RuntimeError('native review failed, inspect stderr')


if __name__ == '__main__':
    main()
