"""Replay a pinned engineering SVG prompt with a native CKE bundle and preserve evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from version.v8.scripts import run_long_context_certification_v8 as cert

TASKS = Path(__file__).with_name('svg_tasks')
CATALOG = json.loads((TASKS/'catalog.json').read_text())


def prompt(name, corpus):
    task = CATALOG[name]
    path = (TASKS if name == 'rope_simd' else corpus) / task['prompt']
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != task['sha256']:
        raise ValueError('unexpected prompt bytes')
    return data.decode()


def contract(name):
    if name == 'rope_simd':
        return next(t for t in json.loads(cert.DEFAULT_PROMPTS.read_text())['prompts']
                    if t['id'] == 'rope_simd_svg')
    return dict(id=name, kind='kernel_svg.v1', artifact_extension='.svg')


def run(a):
    d = a.bundle.resolve()
    text = prompt(a.task, a.corpus)
    task = contract(a.task)
    task.pop('depends_on', None)
    task.update(text=text, max_tokens=a.limit)
    a.out.mkdir(parents=True, exist_ok=False)
    ctx = ledger.host()
    workers = len(ctx['affinity'])
    ctx.update(model=a.model, task=a.task, prompt=CATALOG[a.task]['sha256'], limit=a.limit,
               context=a.context, workers=workers, cli=ledger.fingerprint(a.ck_cli),
               files={f: ledger.fingerprint(d/f) for f in ('libmodel.so', 'weights.bump',
                      'weights_manifest.map', 'libckernel_engine.so', 'libckernel_tokenizer.so')})
    if getattr(a, 'feedback_trial', None):
        from benchmarks.svg_feedback import feedback
        task['text'] = feedback(text, ctx, a.feedback_trial)
    env = dict(os.environ, LD_LIBRARY_PATH=str(d), CK_NUM_THREADS=str(workers),
               OMP_NUM_THREADS=str(workers))
    opts = argparse.Namespace(ck_cli=a.ck_cli.resolve(), quality_timeout=a.timeout,
                              quality_prompt_file=True, resume=False)
    results = cert.run_quality(dict(id=a.model, label=a.model), d, a.context, [task], opts, env,
                               a.out, context_plan=dict(mode='fixed_total_context',
                                                       output_budget_tokens=a.limit))
    row = results[0]
    if row['prompt_sha256'] != ctx['prompt'] or not row.get('timing'):
        raise RuntimeError(f"missing timings or changed prompt, see {a.out}")
    trace = json.loads(Path(row['trace_path']).read_text())
    samples = {'prefill': [trace['prefill_time_ms']/1000], 'decode': [trace['decode_time_ms']/1000]}
    evidence = dict(timing=row['timing'], stop=trace['stop_reason'], quality=row['quality'],
                    raw=ledger.fingerprint(row['raw_output_path']), trace=ledger.fingerprint(row['trace_path']))
    from benchmarks.score_svg_workload import score
    evidence['assessment'] = score(Path(row['raw_output_path']).read_text(), a.task, a.out/'preview.png')
    phase = 'svg_feedback' if ctx.get('feedback_parent') else 'svg_generation'
    key = ledger.save(a.model, phase, ctx, samples, evidence)
    (a.out/'trial.id').write_text(key+'\n')
    print(json.dumps(dict(id=key, timing=row['timing'], status=row['status'], stop=trace['stop_reason'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for option in ('bundle', 'ck-cli', 'out'):
        p.add_argument('--'+option, required=True, type=Path)
    p.add_argument('--model', required=True)
    p.add_argument('--task', choices=CATALOG, default='rope_simd')
    p.add_argument('--corpus', type=Path, default=TASKS)
    p.add_argument('--context', required=True, type=int)
    p.add_argument('--feedback-trial', help='retry from a matching direct SQLite trial ID')
    p.add_argument('--limit', required=True, type=int)
    p.add_argument('--timeout', type=int, default=43200)
    a = p.parse_args()
    if not 1 < a.limit < a.context:
        p.error('reserve at least two output tokens and room for the prompt')
    run(a)
