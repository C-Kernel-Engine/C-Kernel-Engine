#!/usr/bin/env python3
"""Run a bounded, opt-in LiteParse CPU reference on public OCR fixtures.

This does not install models, serve documents, or run generated CKE arithmetic.
The exit status gates OCR text and page order; table relations are scored separately.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


LIT_VERSION = 'lit 2.21.4'
FIXTURES = Path(__file__).resolve().parents[1] / 'tests/fixtures/nano_vl_ocr'
RECEIPT = ('NORTH MARKET', 'DATE 2026-11-28', 'SUBTOTAL 12.75', 'TAX 0.64', 'TOTAL 13.39',
           'OAT MILK 4.25', 'RYE BREAD 5.50', 'PEARS 3.00')
CHEQUE = ('CHEQUE NO. 0142', '2026-11-28', 'MIRA CHEN', '$27.50')
TABLE_ITEMS = (('OAT MILK', '4.25'), ('RYE BREAD', '5.50'), ('PEARS', '3.00'))


def normalized(text):
    return ' '.join(text.upper().split())


def assess(document, expected_pages):
    pages = document['pages']
    if (len(pages) != len(expected_pages)
            or any(type(page.get('page')) is not int or page['page'] != i
                   for i, page in enumerate(pages, 1))):
        raise ValueError('unexpected page count or order')
    results = []
    for page, expected in zip(pages, expected_pages):
        items = page['text_items']
        if not items or any(item.get('font_name') != 'OCR' for item in items):
            raise ValueError('fixture must recover text from pixels, not a PDF text layer')
        text = normalized(page['text'])
        missing = [fact for fact in expected
                   if not re.search(r'(?<![\w$])' + re.escape(fact) + r'(?![\w.])', text)]
        results.append({'page': page['page'], 'matched': len(expected) - len(missing),
                        'expected': len(expected), 'missing': missing})
    return results


def assess_receipt_table(page):
    observed = set()
    for block in page.get('blocks', []):
        if block.get('kind') in ('table', 'merged_table'):
            for row in block['rows']:
                observed.add(tuple(normalized(cell['text']) for cell in row))
    missing = [list(pair) for pair in TABLE_ITEMS if pair not in observed]
    return {'status': 'FAIL' if missing else 'PASS',
            'matched': len(TABLE_ITEMS) - len(missing), 'expected': len(TABLE_ITEMS), 'missing': missing}


def run(lit, output):
    from PIL import Image

    output.mkdir(parents=True, exist_ok=False)
    report = {'backend': 'LiteParse / OCRia-nano', 'status': 'INCOMPLETE',
              'native_cke': 'NOT_TESTED', 'checkbox_states': 'NOT_TESTED', 'cases': {}}
    try:
        version = subprocess.run([lit, '--version'], check=True, capture_output=True,
                                 text=True, timeout=10).stdout.strip()
        report['liteparse_version'] = version
        if version != LIT_VERSION:
            raise ValueError(f'expected {LIT_VERSION}')
        pdf = output / 'scanned.pdf'
        with Image.open(FIXTURES / 'receipt.png') as receipt, Image.open(FIXTURES / 'cheque.png') as cheque:
            receipt.convert('RGB').save(pdf, save_all=True, append_images=[cheque.convert('RGB')], resolution=150)
        for name, source, expected in (
            ('receipt', FIXTURES / 'receipt.png', (RECEIPT,)),
            ('cheque', FIXTURES / 'cheque.png', (CHEQUE,)),
            ('scanned', pdf, (RECEIPT, CHEQUE)),
        ):
            result = output / f'{name}.json'
            start = time.monotonic()
            completed = subprocess.run([lit, 'parse', str(source), '--ocr-backend', 'ocria-nano',
                '--num-workers', '1', '--max-pages', str(len(expected)), '--format', 'json',
                '--extract-blocks', '--quiet', '--output', str(result)], capture_output=True, timeout=60)
            if completed.returncode:
                raise ValueError(f'{name}: LiteParse failed with exit {completed.returncode}')
            seconds = time.monotonic() - start
            with result.open('rb') as stream:
                raw = stream.read((4 << 20) + 1)
            if len(raw) > 4 << 20:
                raise ValueError(f'{name}: oversized parser output')
            document = json.loads(raw)
            pages = assess(document, expected)
            report['cases'][name] = {'pages': pages, 'wall_seconds': seconds,
                                      'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
            if name == 'scanned':
                report['receipt_table_rows'] = assess_receipt_table(document['pages'][0])
        passed = all(not page['missing'] for case in report['cases'].values() for page in case['pages'])
        report['status'] = 'PASS' if passed else 'FAIL'
    except subprocess.TimeoutExpired as error:
        report['error'] = str(error)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        report.update(status='FAIL', error=str(error))
    finally:
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lit', type=Path, required=True, help='Path to an installed LiteParse 2.21.4 executable')
    parser.add_argument('--output', type=Path, required=True, help='New report directory')
    args = parser.parse_args()
    report = run(str(args.lit.resolve()), args.output.resolve())
    print(json.dumps({'status': report['status'], 'report': str(args.output / 'report.json')}))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
