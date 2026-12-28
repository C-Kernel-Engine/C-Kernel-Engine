"""Pure scheduler guard for twelve-request forecast trials."""
from statistics import median

POLICY = 'linux-schedstat-v1'


def assess(rows):
    if len(rows) != 12:
        raise ValueError('expected twelve scheduler observations')
    delays = []
    switches = 0
    for row in rows:
        if row is None:
            continue
        if any(type(row.get(k)) is not int or row[k] < 0 for k in
               ('cpu_ns', 'wait_ns', 'voluntary', 'involuntary', 'threads')) or not row['threads']:
            raise ValueError('invalid scheduler counters')
        cpu, wait = row['cpu_ns'], row['wait_ns']
        switches += row['involuntary']
        if cpu:
            delays.append(wait/(cpu+wait))
    high = sum(d > .05 for d in delays)
    # Do not remove a single observation or adjust the measured wall time.
    status = 'contended' if high >= 3 else 'unknown' if len(delays) != 12 else 'clear'
    return dict(status=status, observed=len(delays), delayed=high,
                median_wait_share=median(delays) if delays else None, involuntary=switches)


def guard(assessments):
    if not assessments:
        raise ValueError('missing scheduler scope')
    statuses = {r['status'] for r in assessments}
    if not statuses <= {'contended', 'unknown', 'clear'}:
        raise ValueError('invalid scheduler status')
    return 'contended' if 'contended' in statuses else 'unknown' if 'unknown' in statuses else 'clear'


def apply(verdict, anchors, target, *, session=False):
    """Separate measured errors from eligibility for an uncontended baseline."""
    status = guard([dict(status=anchors), dict(status=target)])
    result = dict(verdict, scheduler=dict(anchors=anchors, target=target, status=status))
    if status != 'clear':
        if session:
            result.update(raw_accurate=verdict['accurate'], accurate=False)
        else:
            result.update(raw_status=verdict['status'], qualified=False)
            if verdict['status'] != 'unverified':
                result['status'] = 'scheduler_'+status
    return result


def projection(observed, engines):
    if set(observed) != set(engines):
        raise ValueError('incomplete scheduler data')
    return {name: assess(observed[name]) for name in engines}


def baseline(pressure):
    return guard([row for group in pressure.values() for row in group.values()])
