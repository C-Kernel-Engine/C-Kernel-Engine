"""Single retry driven by deterministic SVG checks. Never replay private text."""
import hashlib
import json
import sqlite3
from contextlib import closing

from benchmarks import runtime_ledger as ledger


def feedback(text, ctx, parent):
    with closing(sqlite3.connect(ledger.database().resolve().as_uri()+'?mode=ro', uri=True)) as db:
        row = db.execute('SELECT payload FROM runtime_trials_v1 WHERE id=?', (parent,)).fetchone()
    if not row or hashlib.sha256(row[0].encode()).hexdigest() != parent:
        raise ValueError('missing or corrupt direct trial')
    trial = json.loads(row[0])
    source = trial['context']
    if (trial['phase'] != 'svg_generation' or source.get('feedback_parent')
            or source['prompt'] != hashlib.sha256(text.encode()).hexdigest()
            or any(ctx.get(k) != source.get(k) for k in (
                'task','model','engine','tokenizer','files','cli','context','limit',
                'effort','date','cpu','affinity','workers'))):
        raise ValueError('expected a matched direct SVG trial')
    return retry_prompt(text, trial['evidence']['assessment'], parent, ctx)


def retry_prompt(text, assessment, parent, ctx):
    # Only factual, closed-vocabulary measurements may enter the next prompt.
    checks = dict(rendered=assessment['rendered'], strict_pass=assessment['strict_pass'])
    for k in ('xml_parseable','has_title','has_description','has_viewbox',
              'has_arrow_marker','required_labels_present'):
        value = assessment.get('compliance',{}).get(k)
        if type(value) is bool:
            checks[k] = value
    if any(type(v) is not bool for v in checks.values()):
        raise ValueError('invalid assessment')
    result = (text+'\n\nValidator results for your first attempt: '+json.dumps(checks,sort_keys=True)
              +'\nGenerate a fresh complete SVG. Check the requested labels and arithmetic. '
              'Use well-formed static XML with numeric entities instead of HTML entities. '
              'Use a title, description, viewBox and arrow markers. Return only the SVG.')
    ctx.update(feedback_parent=parent, base_prompt=ctx['prompt'], checks=checks,
               prompt=hashlib.sha256(result.encode()).hexdigest())
    return result


def shared_feedback(text, name, direct, ctx, previous, preview):
    """Validate the completed branch and score only the visible SVG."""
    from benchmarks.score_svg_workload import score
    parent = direct['id']
    with closing(sqlite3.connect(ledger.database().resolve().as_uri()+'?mode=ro', uri=True)) as db:
        row = db.execute('SELECT payload FROM runtime_trials_v1 WHERE id=?', (parent,)).fetchone()
    if not row or hashlib.sha256(row[0].encode()).hexdigest() != parent:
        raise ValueError('missing or corrupt branch')
    trial = json.loads(row[0])
    source = trial['context']
    digest = hashlib.sha256(text.encode()).hexdigest()
    if (trial['phase'] != 'svg_shared_session' or source.get('feedback_parent')
            or source['task'] != name or source['prompt'] != digest
            or any(source[k] != ctx[k] for k in ('engine','model','tokenizer','effort','date',
                                                'cpu','affinity','workers','limit','chunk'))
            or hashlib.sha256(direct['visible'].encode()).hexdigest() != trial['evidence']['output']):
        raise ValueError('expected matching unmodified direct branch')
    previous['prompt'] = digest
    return retry_prompt(text, score(direct['visible'], name, preview), parent, previous)
