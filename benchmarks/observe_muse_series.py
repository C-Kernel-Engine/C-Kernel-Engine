"""Record approximate scheduler windows alongside Muse prefill holdouts."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger, scheduler_probe as probe


def record(ctx, start, end):
    i, before, initial = start
    j, after, final = end
    if j != i+8 or i % 8:
        return None
    host = probe.host_delta(before, after)
    workers = probe.delta(initial, final)
    return ledger.save('muse-glimmer-1.5', 'svg_prefix_scheduler', dict(ctx, start_chunk=i),
                       {'observation': [host['window_ns']/1e9]},
                       dict(host=host, workers=workers, approximate=True))


def observe(root, pid):
    ctx = json.loads((root/'series/plan.json').read_text())['context']
    identity = Path('/proc')/str(pid)/'stat'

    def started():
        return identity.read_text().rsplit(')', 1)[1].split()[19]

    boot_tick = started()
    previous = None
    while started() == boot_tick:
        row = json.loads((root/'series/progress.json').read_text())
        if row['task'] != 'shared' or row['tokens'] >= ctx['shared']:
            break
        i, remainder = divmod(row['tokens'], ctx['chunk'])
        if remainder:
            raise ValueError('partial chunk')
        if i % 8 == 0 and (not previous or previous[0] != i):
            if sorted(os.sched_getaffinity(pid)) != ctx['affinity']:
                raise ValueError('changed worker affinity')
            current = (i, probe.host(ctx['affinity']), probe.workers(pid))
            if previous:
                record(ctx, previous, current)
            previous = current
        time.sleep(0.5)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('pid', type=int)
    a = p.parse_args()
    observe(a.directory, a.pid)
