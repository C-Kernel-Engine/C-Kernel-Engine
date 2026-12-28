"""Evaluate model answers and retain PNG previews. Never execute generated code."""
import argparse
import os
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import runtime_ledger as ledger
from version.v8.scripts.certify_text_prompt_parity_v8 import evaluate_quality_contract, split_visible_reasoning
from version.v8.scripts.run_long_context_certification_v8 import extract_svg_markup


def answer(text):
    # Only the final user-facing Muse message is an artifact.
    if '<|message|>' in text:
        marker = '<|start|>assistant to=user<|message|>'
        if marker not in text:
            return ''
        return text.rsplit(marker, 1)[-1].strip().removesuffix('<|eot|>').removesuffix('<|end_of_text|>').strip()
    return split_visible_reasoning(text)[1].strip()


def static_svg(markup):
    from defusedxml import ElementTree
    root = ElementTree.fromstring(markup, forbid_dtd=True)
    if root.tag not in ('svg', '{http://www.w3.org/2000/svg}svg'):
        raise ValueError('unexpected root')
    allowed = set('svg g title desc description text tspan path rect polygon polyline line circle ellipse '
                  'defs marker lineargradient radialgradient stop clippath style'.split())
    for e in root.iter():
        name = e.tag.split('}')[-1].lower()
        if name not in allowed:
            raise ValueError('unsupported element: '+name)
        if any(k.split('}')[-1].lower().startswith(('on', 'href', 'base')) for k in e.attrib):
            raise ValueError('active or linked attribute')
    if re.search(r'@import|url\s*\(\s*(?!#)|<\?', markup, re.I):
        raise ValueError('unsupported external resource or processing instruction')


def render_child():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    from cairosvg.surface import PNGSurface
    from PIL import Image
    import io

    def deny(*args, **kwargs):
        raise ValueError('resource loading disabled')

    data = sys.stdin.buffer.read()
    png = PNGSurface.convert(bytestring=data, output_width=1600, output_height=1100,
                             url_fetcher=deny, background_color='white')
    if Image.open(io.BytesIO(png)).convert('RGB').getcolors(1):
        raise ValueError('uniform image')
    sys.stdout.buffer.write(png)


def score(text, name, preview):
    if len(text.encode()) > 2**20:
        raise ValueError('answer exceeds 1 MiB')
    visible = answer(text)
    markup = extract_svg_markup(visible)
    from benchmarks.svg_workload import contract
    task = contract(name)
    result = dict(rendered=False, strict_pass=False, human_review='pending')
    if not markup:
        return dict(result, reason='missing complete SVG')
    try:
        static_svg(markup)
    except Exception as e:
        return dict(result, reason=str(e))
    result['structure'] = evaluate_quality_contract(markup, dict(kind='standalone_svg.v1',
                                                               min_graphic_elements=12))
    result['compliance'] = evaluate_quality_contract(visible, dict(
        kind='standalone_svg.v1', min_graphic_elements=12,
        required_labels=task.get('required_labels', []), require_arrow_marker=True))
    try:
        proc = subprocess.run([sys.executable, __file__, '--render-child'], input=markup.encode(),
                              capture_output=True, timeout=15, check=True,
                              env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'})
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return dict(result, reason='renderer failed or timed out')
    preview.write_bytes(proc.stdout)
    result.update(rendered=True, strict_pass=result['compliance']['pass'],
                  preview_sha256=ledger.fingerprint(preview))
    return result


if __name__ == '__main__':
    if sys.argv[1:] == ['--render-child']:
        render_child()
    else:
        from benchmarks.svg_workload import CATALOG
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument('response', type=Path)
        p.add_argument('preview', type=Path)
        p.add_argument('--task', choices=CATALOG, default='rope_simd')
        args = p.parse_args()
        if args.preview.exists():
            p.error('use a fresh preview path')
        print(json.dumps(score(args.response.read_text(), args.task, args.preview), indent=2))
