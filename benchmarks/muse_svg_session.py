"""Run the frozen SVG task through CKE's experimental Muse Glimmer 1.5 GGUF decoder."""
import argparse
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


class TimedDecoder:
    """Observe native feedback without choosing tokens or driving the loop."""

    def __init__(self, decoder, prompt_length, tokenizer, output):
        self.decoder = decoder
        self.remaining = prompt_length
        self.tokenizer = tokenizer
        self.output = output
        self.chunks, self.steps, self.observed = [], [], []

    def save(self, ids):
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        (self.output / 'response.txt').write_text(text)
        return text

    def step(self, tokens, *, logits=True):
        prefill = self.remaining > 0
        if prefill:
            self.remaining -= len(tokens)
        else:
            self.observed.extend(tokens)
            if len(self.observed) % 128 == 0:
                self.save(self.observed)
        start = time.perf_counter()
        result = self.decoder.step(tokens, logits=logits)
        samples = self.chunks if prefill else self.steps
        samples.append(time.perf_counter() - start)
        if logits and not np.isfinite(result).all():
            raise ValueError('nonfinite logits')
        return result


def main():
    import gguf
    from tokenizers import Tokenizer
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'engine', 'tokenizer', 'out'):
        p.add_argument('--'+arg, required=True, type=Path)
    p.add_argument('--task', choices=CATALOG, default='rope_simd')
    p.add_argument('--corpus', type=Path, default=Path('.'))
    p.add_argument('--limit', type=int, default=32768)
    p.add_argument('--effort', choices=['low', 'medium', 'high', 'xhigh'], default='low')
    p.add_argument('--date', default='2026-12-28')
    a = p.parse_args()
    if a.limit < 2:
        p.error('expected at least two output tokens')
    text = prompt(a.task, a.corpus)
    a.out.mkdir(parents=True, exist_ok=False)
    ctx = ledger.host()
    ctx.update(engine=ledger.fingerprint(a.engine), tokenizer=ledger.fingerprint(a.tokenizer),
               model=ledger.fingerprint(a.model), task=a.task, prompt=CATALOG[a.task]['sha256'], limit=a.limit,
               effort=a.effort, date=a.date, workers=os.environ.get('CK_NUM_THREADS'))
    r = gguf.GGUFReader(str(a.model))
    tok = Tokenizer.from_file(str(a.tokenizer))
    fields = r.fields
    bos, eos, eot = [fields[f'tokenizer.ggml.{k}_token_id'].contents() for k in ('bos', 'eos', 'eot')]
    template = fields['tokenizer.chat_template'].contents()
    ids = tok.encode(muse.chat_prompt(template, text, a.effort, a.date)).ids
    if (not ids or ids[0] != bos or tok.get_vocab_size() != 202048
            or tok.token_to_id('<|eot|>') != eot or tok.token_to_id('<|end_of_text|>') != eos):
        raise ValueError('expected Muse Glimmer 1.5 tokenizer')
    decoder = muse.Decoder(r, muse.bind_engine(a.engine.resolve()), len(ids)+a.limit-1)
    timed = TimedDecoder(decoder, len(ids), tok, a.out)
    generated = muse.generate(timed, ids, a.limit, {eos, eot})
    text = timed.save(generated)
    steps, chunks = timed.steps, timed.chunks
    evidence = dict(prompt_ids=ids, generated_ids=generated, stopped=generated[-1] in (eos, eot),
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    output=ledger.fingerprint(a.out/'response.txt'))
    samples = {'prefill_chunks': chunks}
    if steps:
        samples['decode_steps'] = steps
    from benchmarks.score_svg_workload import score
    evidence['assessment'] = score(text, a.task, a.out/'preview.png')
    key = ledger.save('muse-glimmer-1.5', 'svg_generation', ctx, samples, evidence)
    (a.out/'trial.id').write_text(key+'\n')
    (a.out/'trial.json').write_text(json.dumps(dict(id=key, context=ctx, evidence=evidence,
                                                   samples_seconds=samples)))


if __name__ == '__main__':
    main()
