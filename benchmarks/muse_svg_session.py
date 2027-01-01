"""Run the frozen SVG task through CKE's experimental Muse Glimmer 1.5 GGUF decoder."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import run_muse_glimmer_gguf_v8 as muse, runtime_ledger as ledger
from benchmarks.svg_workload import CATALOG, prompt


class _Clock(ct.Structure):
    _fields_ = [('remaining', ct.c_int), ('active', ct.c_int),
                ('start', ct.c_double), ('seconds', ct.c_double)]


class TimedDecoder:
    """Observe native feedback without choosing tokens or driving the loop."""

    def __init__(self, decoder, prompt_length, tokenizer, output, *, save_probe=False):
        self.save_probe = save_probe
        self.probe = []
        self.decoder = decoder
        self.clock = _Clock(prompt_length)
        self.runtime = ct.CDLL(str(muse.ROOT / 'build/libck_session_v8.so'))
        self.runtime.ck_timed_begin_v8.argtypes = [ct.POINTER(_Clock), ct.c_int]
        self.runtime.ck_timed_end_v8.argtypes = [ct.POINTER(_Clock)]
        self.tokenizer = tokenizer
        self.output = output
        self.chunks, self.steps, self.observed = [], [], []

    def save(self, ids):
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        (self.output / 'response.txt').write_text(text)
        return text

    def step(self, tokens, *, logits=True):
        if self.runtime.ck_timed_begin_v8(ct.byref(self.clock), len(tokens)):
            raise ValueError('invalid timed model step')
        result = self.decoder.step(tokens, logits=logits)
        phase = self.runtime.ck_timed_end_v8(ct.byref(self.clock))
        if phase < 0:
            raise RuntimeError('could not time model step')
        if phase:
            self.steps.append(self.clock.seconds)
            self.observed.extend(tokens)
            if len(self.observed) % 128 == 0:
                self.save(self.observed)
        else:
            self.chunks.append(self.clock.seconds)
        if logits and not np.isfinite(result).all():
            raise ValueError('nonfinite logits')
        if logits and self.save_probe and len(self.probe) < 9:
            self.probe.append(result.copy())
        return result


def review_prompt(stage):
    """Keep the first pass blind. The second receives only observed CLI behavior."""
    source = Path(__file__).with_name('svg_tasks') / 'cli_review.txt'
    digest = '9653a931b83638926a2c30d76c0341786821ae83f2f7319179031a8299e92aea'
    if ledger.fingerprint(source) != digest:
        raise ValueError('changed review fixture')
    text = source.read_text()
    if stage == 'trace':
        text += ('\nNative CLI observations on the same tiny decoder and prompt file Hello. '
                 'Context 96, max tokens 2 yielded prompt_tokens 53. '
                 'Context 54, max tokens 2 exited 1 during admission. '
                 'Context 54, max tokens 1 exited 0 with one generated token. '
                 'Explain whether this affects both certification modes.\n')
    elif stage != 'blind':
        raise ValueError('unknown review stage')
    return text


def plan_handoff(lib, weights, budget, reserve):
    """Call only between synchronous phases of this single-decoder process."""
    from version.v8.scripts.performance_planner_v8 import decode_residency

    def estimate():
        fields = Path('/proc/self/status').read_text().splitlines()
        private = next(int(x.split()[1])*1024 for x in fields if x.startswith('RssAnon:'))
        return decode_residency(private_bytes=private, mapped_weights=weights,
                                budget_bytes=budget, reserve_bytes=reserve)

    before = estimate()
    if before['release_transient']:
        release = lib.ck_parallel_prefill_release_transient_caches
        release.argtypes = []
        release.restype = None
        release()
    return dict(before=before, after=estimate())


def main():
    import gguf
    from tokenizers import Tokenizer
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'engine', 'tokenizer', 'out'):
        p.add_argument('--'+arg, required=True, type=Path)
    task = p.add_mutually_exclusive_group()
    task.add_argument('--source-review', type=Path, help='pinned lifetime_review.py dossier')
    p.add_argument('--reuse-x8-tail', action='store_true', help='let residual GEMV borrow the prefill panel')
    p.add_argument('--match-q4', action='store_true', help='experimental fixed-chunk Q4_K replay')
    p.add_argument('--save-probe', action='store_true', help='store first nine raw logit vectors')
    p.add_argument('--x8-panel-mib', type=int, help='experimental AVX-VNNI x8 panel budget')
    task.add_argument('--review', choices=['blind', 'trace'])
    task.add_argument('--task', choices=CATALOG, default='rope_simd')
    p.add_argument('--corpus', type=Path, default=Path('.'))
    p.add_argument('--decode-budget-mib', type=int, help='Linux isolated decoder memory budget')
    p.add_argument('--reserve-mib', type=int, default=0, help='additional decode workspace')
    p.add_argument('--feedback-trial', help='retry from a matching direct SQLite trial ID')
    p.add_argument('--limit', type=int, default=32768)
    p.add_argument('--effort', choices=['low', 'medium', 'high', 'xhigh'], default='low')
    p.add_argument('--date', default='2026-12-28')
    a = p.parse_args()
    if a.reuse_x8_tail and not (a.match_q4 and a.x8_panel_mib):
        p.error('--reuse-x8-tail requires --match-q4 and --x8-panel-mib')
    if a.reserve_mib < 0 or (a.reserve_mib and not a.decode_budget_mib) or (
            a.decode_budget_mib is not None and a.decode_budget_mib <= a.reserve_mib):
        p.error('decode budget must exceed the nonnegative reserve')
    if a.limit < 2:
        p.error('expected at least two output tokens')
    if a.source_review:
        from benchmarks.lifetime_review import checked_prompt
        text = checked_prompt(a.source_review)
        a.review = 'q4_source_lifetime'
    else:
        text = review_prompt(a.review) if a.review else prompt(a.task, a.corpus)
    a.out.mkdir(parents=True, exist_ok=False)
    ctx = ledger.host()
    ctx.update(engine=ledger.fingerprint(a.engine), tokenizer=ledger.fingerprint(a.tokenizer),
               model=ledger.fingerprint(a.model), task=a.review or a.task, prompt=hashlib.sha256(text.encode()).hexdigest(), limit=a.limit,
               effort=a.effort, date=a.date, workers=os.environ.get('CK_NUM_THREADS'))
    if a.feedback_trial:
        if a.review:
            p.error('feedback applies to SVG tasks only')
        from benchmarks.svg_feedback import feedback
        text = feedback(text, ctx, a.feedback_trial)
    r = gguf.GGUFReader(str(a.model))
    tok = Tokenizer.from_file(str(a.tokenizer))
    fields = r.fields
    bos, eos, eot = [fields[f'tokenizer.ggml.{k}_token_id'].contents() for k in ('bos', 'eos', 'eot')]
    template = fields['tokenizer.chat_template'].contents()
    ids = tok.encode(muse.chat_prompt(template, text, a.effort, a.date)).ids
    if (not ids or ids[0] != bos or tok.get_vocab_size() != 202048
            or tok.token_to_id('<|eot|>') != eot or tok.token_to_id('<|end_of_text|>') != eos):
        raise ValueError('expected Muse Glimmer 1.5 tokenizer')
    decoder = muse.Decoder(r, muse.bind_engine(a.engine.resolve()), len(ids)+a.limit-1, match_q4=a.match_q4)
    ctx["match_q4"] = a.match_q4
    timed = TimedDecoder(decoder, len(ids), tok, a.out, save_probe=a.save_probe)
    steps, chunks, probe = timed.steps, timed.chunks, timed.probe
    batches = [min(256, len(ids)-i) for i in range(0, len(ids), 256)]
    counter = getattr(decoder.lib, 'ck_q4k_transient_tail_releases', None)
    if counter is not None:
        counter.argtypes = []
        counter.restype = ct.c_size_t
        initial = counter()
    if a.reuse_x8_tail:
        reused = getattr(decoder.lib, 'ck_q4k_reused_tail_rows', None)
        if reused is None:
            p.error('rebuild the engine with x8 residual reuse support')
        reused.argtypes = []
        reused.restype = ct.c_size_t
        start_rows = reused()
    if a.x8_panel_mib is not None:
        if counter is None:
            p.error('rebuild the engine with transient Q4 tail support')
        from benchmarks.lifetime_review import panel_plan
        if (a.x8_panel_mib <= 0 or int(ctx['workers'] or 0) < 2
                or not decoder.lib.ck_q4k_packed_vnni_x8_available()
                or decoder.lib.ck_q4k_packed_vnni_x16_available()
                or os.getenv('CK_DISABLE_Q4K_VNNI_X8_PREFILL')):
            p.error('expected threaded VNNI x8, no x16 and a positive panel budget')
        if a.reuse_x8_tail and decoder.lib.ck_strict_parity_enabled():
            p.error('x8 tail probe is disabled by strict parity')
        plan = panel_plan(decoder, len(ids), a.x8_panel_mib << 20, replay=a.match_q4,
                          reuse_tail=a.reuse_x8_tail)
        os.environ['CK_EXPERIMENTAL_Q4_X8_TAIL_REUSE'] = str(int(plan.get('reuse_x8_tail', False)))
        ctx['q4_plan'] = plan
        if plan['deficit']:
            ledger.save('muse-glimmer-1.5', 'panel_budget_rejected', ctx, {},
                        dict(deficit_bytes=plan['deficit']))
            p.error('Q4 panel payload exceeds requested budget even with temporary tails')
        if a.match_q4:
            if os.getenv('CK_EXPERIMENTAL_TRANSIENT_Q4_X8') or a.decode_budget_mib:
                p.error('x8 replay requires retained panels through decode')
            os.environ['CK_EXPERIMENTAL_Q4_X8_DECODE_REUSE'] = str(int(plan['probe_x8_decode']))
        batches = plan['batches']
        os.environ['CK_EXPERIMENTAL_TRANSIENT_Q4_TAIL'] = str(int(plan['transient_tail']))
    ctx['x8_tail'] = os.getenv('CK_EXPERIMENTAL_Q4_X8_TAIL_REUSE')
    ctx['x8_decode'] = os.getenv('CK_EXPERIMENTAL_Q4_X8_DECODE_REUSE')
    ctx['tail_override'] = os.getenv('CK_EXPERIMENTAL_TRANSIENT_Q4_TAIL')
    ctx['runner'] = ledger.fingerprint(__file__)
    if a.source_review:
        from benchmarks import scheduler_probe
        from benchmarks.lifetime_review import memory_forecast, panel_plan, resident_anon
        if (a.x8_panel_mib is not None or (
                counter is not None and int(ctx['workers'] or 0) > 1
                and decoder.lib.ck_q4k_packed_vnni_x8_available()
                and not decoder.lib.ck_q4k_packed_vnni_x16_available()
                and not os.getenv('CK_DISABLE_Q4K_VNNI_X8_PREFILL')
                and not ctx['tail_override'])):
            geometry = ctx.get('q4_plan') or panel_plan(decoder, len(ids), 1 << 60, replay=a.match_q4)
            if geometry['batches'] == batches:
                estimate = memory_forecast(decoder, geometry, resident_anon(), len(ids))
                ctx['memory_prediction'] = ledger.save(
                    'muse-glimmer-1.5', 'prefill_memory_prediction', ctx, {}, estimate)
                print('memory prediction', estimate, flush=True)
        host = scheduler_probe.host(ctx['affinity'])
        workers = scheduler_probe.workers()
    for size in batches:
        pos = decoder.pos
        chunk = ids[pos:pos+size]
        logits = timed.step(chunk, logits=pos+len(chunk) == len(ids))
        print('prefill', decoder.pos, sum(chunks), flush=True)
    if a.source_review:
        observed = resident_anon()
        ctx['prefill_pressure'] = scheduler_probe.host_delta(host, scheduler_probe.host(ctx['affinity']))
        ctx['prefill_workers'] = scheduler_probe.delta(workers, scheduler_probe.workers())
        if 'memory_prediction' in ctx:
            ctx['prefill_anon'] = observed
            ctx['memory_error_bytes'] = observed-estimate['estimated_anon']
    if counter is not None:
        ctx['q4_tail_releases'] = counter()-initial
    if a.reuse_x8_tail:
        ctx['q4_reused_rows'] = reused() - start_rows
        if plan['reuse_x8_tail'] and not ctx['q4_reused_rows']:
            raise RuntimeError('planned x8 residual reuse did not execute')
    samples = {'prefill_chunks': chunks}
    if a.decode_budget_mib:
        start = time.perf_counter()
        ctx['handoff'] = plan_handoff(decoder.lib, a.model.stat().st_size,
                                      a.decode_budget_mib << 20, a.reserve_mib << 20)
        samples['handoff'] = [time.perf_counter()-start]
        print('decode residency', ctx['handoff'], flush=True)
    trace = muse.GreedyTrace(timed.runtime, a.limit, {eos, eot})
    scores = logits
    while (token := trace.advance(scores)) is not None:
        scores = timed.step([token])
    generated = trace.result()
    text = timed.save(generated)
    print('decode', len(generated), sum(steps), flush=True)
    evidence = dict(prompt_ids=ids, generated_ids=generated, stopped=generated[-1] in (eos, eot),
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    output=ledger.fingerprint(a.out/'response.txt'))
    if probe:
        path = a.out/'probe.f32'
        np.stack(probe).astype('<f4').tofile(path)
        evidence['probe'] = dict(count=len(probe), sha256=ledger.fingerprint(path))
    if steps:
        samples['decode_steps'] = steps
    if not a.review:
        from benchmarks.score_svg_workload import score
        evidence['assessment'] = score(text, a.task, a.out/'preview.png')
    phase = 'repository_review' if a.review else ('svg_feedback' if a.feedback_trial else 'svg_generation')
    key = ledger.save('muse-glimmer-1.5', phase, ctx, samples, evidence)
    (a.out/'trial.id').write_text(key+'\n')
    (a.out/'trial.json').write_text(json.dumps(dict(id=key, context=ctx, evidence=evidence,
                                                   samples_seconds=samples)))


if __name__ == '__main__':
    main()
