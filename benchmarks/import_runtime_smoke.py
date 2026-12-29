"""Import local v8 family smoke timings. Unpaired observations never promote a route."""
import argparse
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import runtime_ledger as ledger
else:
    import runtime_ledger as ledger

LINE = re.compile(r'^\s*(prompt eval|decode|sample):\s*([0-9]+(?:\.[0-9]+)?) ms\s*/\s*(\d+) (?:tokens?|runs?)\b')
COLOR = re.compile(r'\x1b\[[0-9;]*m')


def phases(output):
    found = {}
    for line in COLOR.sub('', output).splitlines():
        match = LINE.match(line)
        if not match:
            continue
        phase, ms, count = match.groups()
        if phase in found:
            raise ValueError('multiple reports for one prompt')
        if int(count) > 0 and float(ms) > 0:
            found[phase] = (float(ms)/1000, int(count))
    return found


def collect(report, cpu, database):
    raw = report.read_bytes()
    record = json.loads(raw)
    ids = []
    for prompt in record['prompts']:
        timing = phases(prompt.get('stdout', ''))
        for name, (seconds, count) in timing.items():
            ctx = dict(cpu=cpu, affinity='not recorded', report=hashlib.sha256(raw).hexdigest(),
                       prompt_id=prompt['prompt_id'], count=count, mode=record['mode'])
            evidence = dict(family_status=record['status'], prompt_status=prompt['status'],
                            source_phase=name, units='seconds', paired=False)
            key = ledger.save(record['family_id'], 'smoke_' + name.replace(' ', '_'), ctx,
                              {'cke': [seconds]}, evidence, path=database)
            ids.append(key)
    return ids


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_root', type=Path, help='Directory containing per-family summaries')
    parser.add_argument('--cpu', required=True, help='CPU that actually ran the regression')
    parser.add_argument('--database', type=Path, default=ledger.database())
    args = parser.parse_args()
    reports = sorted(args.report_root.glob('*/family_summary.json'))
    if not reports:
        parser.error('missing family summaries')
    for report in reports:
        keys = collect(report, args.cpu, args.database)
        print(json.dumps(dict(report=str(report), ids=keys)))
        if not keys:
            raise SystemExit('no usable phase timing for ' + str(report))
