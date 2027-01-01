"""Alternate retained and temporary final batches on identical mapped Q4 matrices."""
import argparse
from itertools import cycle
import ctypes as ct
import json
import os
from pathlib import Path
import sys
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger, scheduler_probe
from benchmarks.q4_tail_probe import run
from benchmarks.run_muse_glimmer_gguf_v8 import check_weights


def main():
    import gguf
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('library', type=Path)
    p.add_argument('--pairs', type=int, default=10)
    p.add_argument('--rows', type=int, default=89)
    a = p.parse_args()
    lib = ct.CDLL(str(a.library.resolve()))
    if (a.pairs < 2 or a.pairs % 2 or not 16 <= a.rows <= 256 or not a.rows%4
            or not lib.ck_q4k_packed_vnni_x8_available() or lib.ck_q4k_packed_vnni_x16_available()):
        p.error('need even pairs, a residual and a VNNI x8 build without x16')
    reader = gguf.GGUFReader(str(a.model))
    _, kinds, _, weights = check_weights(reader)
    groups = {}
    for name, kind in kinds.items():
        if kind == 'Q4_K' and name.startswith('blk.'):
            n, width = weights[name].shape
            if n >= 512:
                groups.setdefault((n, width//144*256), []).append(name)
    base = dict(ledger.host(), model=ledger.fingerprint(a.model), engine=ledger.fingerprint(a.library),
                runner=ledger.fingerprint(__file__), probe=ledger.fingerprint(Path(__file__).with_name('q4_tail_probe.py')),
                workers=int(os.environ['CK_NUM_THREADS']), rows=a.rows, seed=71)
    for (n,k), names in sorted(groups.items()):
        names = names[:3]
        matrices = [weights[name] for name in names]
        ratios = []
        trial_orders = cycle((["cached", "bounded"], ["bounded", "cached"]))
        for i in range(a.pairs):
            samples, evidence = {}, {}
            order = next(trial_orders)
            for mode in order:
                start = scheduler_probe.host(base['affinity'])
                times, details = run(lib, matrices, a.rows, k, mode=='bounded')
                details['pressure'] = scheduler_probe.host_delta(start, scheduler_probe.host(base['affinity']))
                samples[mode], evidence[mode] = times, details
            exact = evidence['cached']['hashes'] == evidence['bounded']['hashes']
            ctx = dict(base, n=n, k=k, weights=names, pair=i, order=order)
            key = ledger.save('muse-glimmer-1.5','q4_final_batch',ctx,samples,dict(evidence,exact=exact))
            if not exact:
                raise ValueError('different outputs in '+key)
            ratios.append(sum(samples['bounded'])/sum(samples['cached']))
        print(json.dumps(dict(n=n,k=k,pairs=a.pairs,median_ratio=median(ratios),
                              bounded_wins=sum(r<1 for r in ratios))),flush=True)


if __name__ == '__main__':
    main()
