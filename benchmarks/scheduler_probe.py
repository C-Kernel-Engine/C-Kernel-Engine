"""Linux scheduler evidence around a request. Never inspect unrelated process arguments."""
from pathlib import Path
import time


def workers(pid='self'):
    """Read cumulative per-thread CPU, runnable delay and switch counters."""
    try:
        result = {}
        for thread in (Path('/proc')/str(pid)/'task').iterdir():
            cpu, wait, _ = map(int, (thread/'schedstat').read_text().split())
            status = dict(line.split(':', 1) for line in (thread/'status').read_text().splitlines()
                          if line.startswith(('voluntary_ctxt_switches:', 'nonvoluntary_ctxt_switches:')))
            result[thread.name] = (cpu, wait, int(status['voluntary_ctxt_switches']),
                                   int(status['nonvoluntary_ctxt_switches']))
        return result or None
    except (OSError, KeyError, ValueError):
        return None


def delta(before, after):
    if not before or not after or before.keys() != after.keys():
        return None
    diffs = [[b-a for a, b in zip(before[tid], after[tid], strict=True)] for tid in before]
    if any(v < 0 for row in diffs for v in row):
        return None
    cpu, wait, voluntary, involuntary = map(sum, zip(*diffs))
    return dict(cpu_ns=cpu, wait_ns=wait, voluntary=voluntary, involuntary=involuntary,
                threads=len(diffs))


def host(cpus):
    """Diagnostic context only. PSI covers the host, CPU ticks cover the pinned set."""
    snap = dict(at_ns=time.monotonic_ns(), busy={}, pressure_us=None)
    try:
        for line in Path('/proc/stat').read_text().splitlines():
            name, *values = line.split()
            if name.startswith('cpu') and name[3:].isdigit() and int(name[3:]) in cpus:
                ticks = list(map(int, values[:8]))
                snap['busy'][name] = (sum(ticks)-ticks[3]-ticks[4], sum(ticks))
    except (OSError, ValueError, IndexError):
        snap['busy'] = {}
    try:
        some = Path('/proc/pressure/cpu').read_text().splitlines()[0]
        snap['pressure_us'] = int(some.split('total=')[1])
    except (OSError, ValueError, IndexError):
        pass
    return snap


def host_delta(start, end):
    elapsed = end['at_ns'] - start['at_ns']
    pressure = None
    if start['pressure_us'] is not None and end['pressure_us'] is not None and elapsed > 0:
        pressure = (end['pressure_us']-start['pressure_us'])*1000/elapsed
    busy = {}
    for name, (used, total) in end['busy'].items():
        if name in start['busy']:
            prev, ticks = start['busy'][name]
            if total > ticks:
                busy[name] = (used-prev)/(total-ticks)
    return dict(window_ns=elapsed, host_cpu_pressure=pressure, pinned_busy=busy)
