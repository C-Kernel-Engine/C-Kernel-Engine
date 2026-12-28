"""Archive trusted standalone IR reports independently of model directories."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from version.v8.tools.visualizer_components import build_circuit_catalog

CACHE = Path.home() / '.cache/ck-engine-v8'
MARKER = 'window.EMBEDDED_IR_DATA = {'


def embedded(report):
    start = report.rfind(MARKER)
    if start < 0:
        raise ValueError('missing standalone CKE payload')
    payload, _ = json.JSONDecoder().raw_decode(report, start + len(MARKER) - 1)
    if not isinstance(payload.get('files'), dict):
        raise ValueError('missing embedded files')
    return payload


def classify(hint, fallback):
    if 'multimodal_composition' in hint:
        return 'Vision bridge'
    if 'speculative' in hint or 'assistant' in hint:
        return 'Speculative decoding'
    if 'audio_transformer' in hint and 'whisper' not in hint:
        return 'Audio'
    if any(x in hint for x in ('whisper', 'parakeet', 'transcribe', 'asr')):
        kind = 'ASR'
    elif any(x in hint for x in ('kokoro', 'tts', 'waveform')):
        kind = 'TTS'
    elif any(x in hint for x in ('clef', 'decision')):
        kind = 'Decision'
    elif any(x in hint for x in ('vision', 'siglip', 'vit_')):
        kind = 'Vision'
    elif any(x in hint for x in ('nemotron_h', 'qwen3.5', 'qwen3.8', 'qwen35', 'qwen38', 'rwkv')):
        kind = 'Recurrent / hybrid'
    elif 'moe' in hint or 'mixtral' in hint:
        kind = 'MoE'
    else:
        kind = fallback
    return kind


def describe(payload, fallback):
    files = payload['files']
    config = files.get('run_config') or {}
    aliases = payload.get('meta', {}).get('training_aliases', [])
    phases = []
    model = ''
    for mode in ('prefill', 'decode'):
        key = f'lowered_{mode}_call'
        if key in aliases:
            continue
        call = files.get(key) or {}
        cfg = call.get('config') or {}
        model = model or cfg.get('model_name') or cfg.get('model') or cfg.get('arch')
        if call:
            phases.append(str(call.get('mode') or mode))
    if files.get('train_exec_plan') or files.get('ir1_train'):
        phases.append('training')
    model = str(model or config.get('model') or config.get('template') or fallback)
    hint = model.lower()
    if files.get('multimodal_bridge_report'):
        kind = 'Vision bridge'
    elif 'training' in phases:
        kind = 'Training'
    else:
        kind = classify(hint, 'Decoder' if 'decode' in phases else 'Other')
    entries = (files.get('manifest') or {}).get('entries') or []
    types = sorted({str(e['dtype']) for e in entries if isinstance(e, dict) and e.get('dtype')})
    return dict(kind=kind, model=model, phases=' / '.join(dict.fromkeys(phases)) or '—',
                precision=', '.join(types) or '—', scope='Fixture' if 'fixture' in hint or 'synthetic' in hint else 'IR snapshot')


def archive(root, out):
    reports = out / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        return
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if (Path(directory) / d).resolve() != out]
        if 'ir_report.html' not in names:
            continue
        src = Path(directory) / 'ir_report.html'
        if src.is_symlink() or not src.is_file() or out in src.parents:
            continue
        try:
            raw = src.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            dest = reports / (digest + '.html')
            info = dest.with_suffix('.json')
            row = describe(embedded(raw.decode()), src.parent.name)
            labels = src.with_name('ir_gallery.json')
            if labels.is_file() and not labels.is_symlink():
                override = json.loads(labels.read_text())
                if not isinstance(override, dict) or any(k not in ('kind','model','scope') or not isinstance(v, str)
                                                        for k, v in override.items()):
                    raise ValueError('invalid ir_gallery.json labels')
                row.update(override)
        except (ValueError, AttributeError, TypeError, RecursionError) as exc:
            print(f'Skipping {src}: {exc}', file=sys.stderr)
            continue
        if not dest.exists():
            dest.write_bytes(raw)
        info.write_text(json.dumps(row))


def build(root, out):
    out.mkdir(parents=True, exist_ok=True)
    archive(root.resolve(), out.resolve())
    # Template browsing belongs to the gallery, outside any model report.
    catalog, issues = build_circuit_catalog(Path(__file__).resolve().parents[1] / 'circuits')
    for issue in issues:
        print(issue, file=sys.stderr)
    viewer = Path(__file__).with_name('ir_templates.html').read_text()
    encoded = json.dumps(catalog).replace('<', r'\u003c')
    (out / 'templates.html').write_text(viewer.replace('CATALOG_JSON', encoded))
    rows = []
    for path in sorted((out / 'reports').glob('*.json')):
        report = path.with_suffix('.html')
        if report.is_file():
            rows.append(dict(json.loads(path.read_text()), link=report.relative_to(out).as_posix(),
                             bytes=report.stat().st_size))
    rows.sort(key=lambda r: (r['kind'], r['model']))
    (out / 'index.json').write_text(json.dumps(rows, indent=2))
    table = []
    print(f"{'Type':20} {'Report':42} {'Evidence':24} MiB")
    esc = html.escape
    for row in rows:
        size = row['bytes'] / 2**20
        print(f"{row['kind']:20} {row['model']:42} {row['scope']:24} {size:.1f}")
        cells = ''.join(f'<td>{esc(row[key])}</td>' for key in ('scope','phases','precision'))
        table.append(f"""<tr><td>{esc(row['kind'])}</td><td><a href="{esc(row['link'])}">{esc(row['model'])}</a></td>
            {cells}<td>{size:.1f}</td></tr>""")
    tagged = [(classify(f"{c['name']} {c['family']}".lower(), 'Decoder'), i, c)
              for i, c in enumerate(catalog)]
    templates = ''.join(f"""<tr><td>{esc(kind)}</td><td>{esc(c['family'] or '—')}</td>
        <td><a href="templates.html#circuit={i}">{esc(c['name'])}</a></td></tr>""" for kind, i, c in sorted(tagged))
    index = out / 'index.html'
    index.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CKE · IR gallery</title>
<style>
body{{background:#191c21;color:#e9edf2;font:16px/1.5 system-ui;max-width:1200px;margin:auto;padding:3vw}}
a,h1{{color:#ffbf45}}a:hover{{color:white}}section{{overflow:auto}}table{{width:100%;border-collapse:collapse}}
td,th{{text-align:left;border-bottom:1px solid #3e4651;padding:.75rem}}th{{background:#27303b}}
input{{font:inherit;width: min(90%,30rem);padding:.6rem}}tr:hover{{background:#293340}}p{{color:#bbc7d4}}
</style><h1>CKE · IR gallery</h1>
<p>{len(rows)} archived reports · {sum(r['bytes'] for r in rows)/2**20:.1f} MiB of reports · {len(catalog)} circuit templates</p>
<p><a href="#templates">Jump to circuit templates</a> · <a href="index.json">Snapshot index (JSON)</a></p>
<input type="search" aria-label="Search both tables" placeholder="Search by model, type, precision or stage">
<h2>Standalone reports</h2><p>Types are inferred or supplied by the curator. Precision lists manifest data types.
Snapshots can include fixtures and do not establish model certification.</p>
<section><table><thead><tr><th>Type</th><th>Open visualizer</th><th>Scope</th><th>Stages</th><th>Precision</th><th>MiB</th></tr></thead>
<tbody>{''.join(table)}</tbody></table></section>
<h2 id="templates">Built-in circuit templates</h2><p>Declared paths only. Select a circuit to inspect its blocks without a checkpoint.</p>
<section><table><thead><tr><th>Type</th><th>Family</th><th>Open template</th></tr></thead><tbody>{templates}</tbody></table></section>
<script>document.querySelector('input').oninput=e=>document.querySelectorAll('tbody tr').forEach(
r=>r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase().trim()))</script></html>""")
    print(f'{len(catalog)} circuit templates · {index.resolve().as_uri()}')
    return index


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=CACHE / 'models')
    parser.add_argument('--out', type=Path, default=CACHE / 'ir-gallery')
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    index = build(args.root, args.out)
    if args.open:
        webbrowser.open(index.resolve().as_uri())
