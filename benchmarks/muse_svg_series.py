"""Run the six archived dossiers on one Muse decoder, paying common prefill once."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import run_muse_glimmer_gguf_v8 as muse, runtime_ledger as ledger

BLOCK = 256


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i4')).hexdigest()


def common_length(streams):
    # Each task needs at least one input token left to compute its first logits.
    common = len(os.path.commonprefix(list(streams)))
    return min(common, min(map(len, streams))-1) // BLOCK * BLOCK


class Prefix:
    """Full attention appends beyond the prefix. Only sliding layers wrap and overwrite."""
    def __init__(self, decoder):
        self.pos = decoder.pos
        self.decoder = decoder
        self.saved = []
        for sliding, cache in zip(decoder.sliding, decoder.cache, strict=True):
            if sliding:
                used = min(self.pos, cache.shape[2])
                self.saved.append((cache, cache[:, :, :used].copy()))
            elif cache.shape[2] < decoder.capacity:
                raise ValueError('unexpected full attention ring')

    def restore(self):
        for cache, saved in self.saved:
            cache[:, :, :saved.shape[2]] = saved
        self.decoder.pos = self.pos


def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def main():
    import gguf
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'engine', 'tokenizer', 'corpus', 'out'):
        p.add_argument('--'+arg, required=True, type=Path)
    p.add_argument('--feedback-from', type=Path, help='completed direct series directory')
    p.add_argument('--limit', type=int, default=32768)
    p.add_argument('--date', default='2026-12-28')
    a = p.parse_args()
    if a.limit < 2:
        p.error('need at least two output tokens')
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    ctx = ledger.host()
    ctx.update(engine=ledger.fingerprint(a.engine), tokenizer=ledger.fingerprint(a.tokenizer),
               model=ledger.fingerprint(a.model), limit=a.limit, date=a.date, effort='low',
               workers=int(os.environ['CK_NUM_THREADS']), chunk=BLOCK,
               runner=ledger.fingerprint(__file__), decoder=ledger.fingerprint(muse.__file__))
    r = gguf.GGUFReader(str(a.model))
    tok = Tokenizer.from_file(str(a.tokenizer))
    fields = r.fields
    bos, eos, eot = [fields[f'tokenizer.ggml.{k}_token_id'].contents() for k in ('bos','eos','eot')]
    if (tok.get_vocab_size() != 202048 or tok.token_to_id('<|eot|>') != eot
            or tok.token_to_id('<|end_of_text|>') != eos):
        raise ValueError('expected Muse Glimmer 1.5 tokenizer')
    template = fields['tokenizer.chat_template'].contents()
    catalog = json.loads(Path(__file__).with_name('svg_tasks').joinpath('catalog.json').read_text())
    streams = {}
    feedback = {}
    for name, task in catalog.items():
        if name == 'rope_simd':
            continue
        data = (a.corpus/task['prompt']).read_bytes()
        if hashlib.sha256(data).hexdigest() != task['sha256']:
            raise ValueError('wrong dossier: '+name)
        text = data.decode()
        feedback[name] = {}
        if a.feedback_from:
            from benchmarks.svg_feedback import shared_feedback
            direct = json.loads((a.feedback_from/(name+'.json')).read_text())
            text = shared_feedback(text, name, direct, ctx, feedback[name], out/(name+'.direct.png'))
        ids = tok.encode(muse.chat_prompt(template, text, 'low', a.date)).ids
        if not ids or ids[0] != bos:
            raise ValueError('expected BOS')
        streams[name] = ids
    shared = common_length(list(streams.values()))
    if shared <= 0:
        raise ValueError('no shared prefix')
    prefix = next(iter(streams.values()))[:shared]
    ctx.update(shared=shared, shared_sha256=digest(prefix))
    dump(out/'plan.json', dict(context=ctx, lengths={k:len(v) for k,v in streams.items()}))
    dec = muse.Decoder(r, muse.bind_engine(a.engine.resolve()), max(map(len, streams.values()))+a.limit-1)

    def progress(task, phase, count, elapsed):
        row = dict(task=task, phase=phase, tokens=count, seconds=elapsed)
        dump(out/'progress.json', row)
        print(json.dumps(row), flush=True)

    def prefill(name, ids, final):
        chunks = []
        for pos in range(0, len(ids), BLOCK):
            batch = ids[pos:pos+BLOCK]
            start = time.perf_counter()
            logits = dec.step(batch, logits=final and pos+len(batch)==len(ids))
            chunks.append(time.perf_counter()-start)
            progress(name, 'prefill', dec.pos, sum(chunks))
        return logits, chunks

    _, chunks = prefill('shared', prefix, False)
    family = 'muse-glimmer-1.5'
    shared_id = ledger.save(family, 'svg_shared_prefill', ctx, {'chunks':chunks}, {})
    snapshot = Prefix(dec)
    probe = next(iter(streams.values()))[shared:shared+BLOCK]
    def check():
        start = time.perf_counter()
        vector = dec.step(probe)
        if not np.isfinite(vector).all():
            raise ValueError('nonfinite probe logits')
        return hashlib.sha256(vector.tobytes()).hexdigest(), time.perf_counter()-start
    expected, initial_seconds = check()
    for name, ids in streams.items():
        snapshot.restore()
        actual, check_seconds = check()
        if actual != expected:
            raise RuntimeError('restored prefix changed logits')
        snapshot.restore()
        logits, times = prefill(name, ids[shared:], True)
        if dec.pos != len(ids):
            raise ValueError('incorrect prefill position')
        steps = []

        def observe(scores):
            if not np.isfinite(scores).all():
                raise ValueError('nonfinite logits')
            return scores

        def decode(token):
            if (len(steps) + 1) % 128 == 0:
                progress(name, 'decode', len(steps) + 1, sum(steps))
            start = time.perf_counter()
            scores = dec.step([token])
            steps.append(time.perf_counter()-start)
            return observe(scores)

        sampler = ct.CDLL(str(muse.ROOT / "build/libck_session_v8.so"))
        trace = muse.GreedyTrace(sampler, a.limit, {eos, eot})
        scores = observe(logits)
        while (token := trace.advance(scores)) is not None:
            scores = decode(token)
        generated = trace.result()
        text = tok.decode(generated, skip_special_tokens=False)
        marker = '<|start|>assistant to=user<|message|>'
        visible = text.rsplit(marker,1)[1].strip() if marker in text else ''
        visible = visible.removesuffix('<|eot|>').removesuffix('<|end_of_text|>').strip()
        task_ctx = dict(ctx, task=name, prompt=catalog[name]['sha256'], shared_trial=shared_id,
                        prompt_tokens=len(ids), prompt_ids_sha256=digest(ids))
        task_ctx.update(feedback[name])
        samples = {'suffix':times, 'restore_probe':[check_seconds]}
        if name == next(iter(streams)):
            samples['initial_probe'] = [initial_seconds]
        if steps:
            samples['decode_steps'] = steps
        evidence = dict(stopped=generated[-1] in (eot,eos), generated_ids=generated,
                        probe_sha256=actual, output=hashlib.sha256(visible.encode()).hexdigest())
        phase = 'svg_shared_feedback' if a.feedback_from else 'svg_shared_session'
        key = ledger.save(family, phase, task_ctx, samples, evidence)
        dump(out/(name+'.json'), dict(id=key, task=name, visible=visible, stopped=evidence['stopped'],
             prompt_tokens=len(ids), output_tokens=len(generated), shared_seconds=sum(chunks),
             suffix_seconds=sum(times), decode_seconds=sum(steps)))
    progress('all', 'complete', len(streams), 0)


if __name__ == '__main__':
    main()
