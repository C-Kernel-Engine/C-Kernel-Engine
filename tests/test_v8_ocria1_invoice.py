"""Set CK_OCRIA1_GGUF to llamaindex/OCRia-1-GGUF snapshot 95798d024f7142f49de8ac9806cf7610b1d41c75."""
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(not os.getenv('CK_OCRIA1_GGUF'), reason='requires OCRia-1 Q8_0 and F16 projector')
@pytest.mark.parametrize('number', ['12345', '98765'])
def test_invoice_from_pixels(tmp_path, number):
    from PIL import Image, ImageDraw

    checkpoint = Path(os.environ['CK_OCRIA1_GGUF']).resolve()
    image = Image.new('RGB', (320, 96), 'white')
    ImageDraw.Draw(image).text((12, 20), 'Invoice ' + number, fill='black', font_size=32)
    text = run_page(tmp_path, image, checkpoint, 24)
    assert text == f'```markdown\n# Invoice {number}\n```'


def run_page(tmp_path, image, checkpoint, budget):
    root = Path(__file__).resolve().parents[1]
    image.save(tmp_path / 'page.png')
    work = tmp_path / 'run'
    subprocess.run([
        sys.executable, 'version/v8/scripts/run_multimodal_bridge_v8.py',
        '--decoder-gguf', checkpoint / 'OCRia-1-Q8_0.gguf',
        '--encoder-gguf', checkpoint / 'mmproj-OCRia-1-f16.gguf',
        '--composition-circuit', 'qwen36vl', '--workdir', work,
        '--image-path', tmp_path / 'page.png', '--prompt', 'Read the text.',
        '--thinking-mode', 'suppressed', '--max-tokens', str(budget),
    ], cwd=root, check=True, timeout=600)
    report = json.loads((work / 'bridge_report.json').read_text())
    assert report['status'] == 'ok'
    assert report['generation_stop_reason'] == 'stop_token'
    return report['generated_text'].strip()


@pytest.mark.skipif(not os.getenv('CK_OCRIA1_GGUF'), reason='requires OCRia-1 Q8_0 and F16 projector')
def test_itemized_receipt(tmp_path):
    from PIL import Image, ImageDraw

    page = Image.new('RGB', (480, 352), 'white')
    draw = ImageDraw.Draw(page)
    draw.text((28, 15), 'Oak Street Market', fill='black', font_size=32)
    draw.text((28, 60), 'Receipt 8274', fill='black', font_size=24)
    rows = [('Item', 'Qty', 'Amount'), ('Apples', '2', '4.50'), ('Milk', '1', '3.25')]
    for i, row in enumerate(rows):
        for x, value in zip((32, 218, 315), row):
            draw.text((x, 110 + i * 48), value, fill='black', font_size=24)
    for x in (20, 196, 295, 460):
        draw.line((x, 100, x, 244), 'black', 2)
    for y in (100, 148, 196, 244):
        draw.line((20, y, 460, y), 'black', 2)
    draw.text((28, 270), 'Total: 7.75', fill='black', font_size=28)
    text = run_page(tmp_path, page, Path(os.environ['CK_OCRIA1_GGUF']).resolve(), 256)
    document = re.fullmatch(r'```markdown\s+# Oak Street Market\s+Receipt 8274\s+(<table>.*</table>)\s+```',
                            text, re.DOTALL)
    assert document, text
    table = ET.fromstring(document[1])
    assert [row.tag for row in table] == ['tr'] * 4
    for index, expected in enumerate(rows):
        cells = table[index]
        assert [cell.tag for cell in cells] == ['th' if index == 0 else 'td'] * 3
        assert tuple(cell.text.strip() for cell in cells) == expected
    assert len(table[3]) == 1
    total = table[3][0]
    assert total.tag == 'td' and total.get('colspan') == '3'
    assert total.text.strip() == 'Total: 7.75'
