"""Set CK_OCRIA1_GGUF to llamaindex/OCRia-1-GGUF snapshot 95798d024f7142f49de8ac9806cf7610b1d41c75."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(not os.getenv('CK_OCRIA1_GGUF'), reason='requires OCRia-1 Q8_0 and F16 projector')
@pytest.mark.parametrize('number', ['12345', '98765'])
def test_invoice_from_pixels(tmp_path, number):
    from PIL import Image, ImageDraw

    root = Path(__file__).resolve().parents[1]
    checkpoint = Path(os.environ['CK_OCRIA1_GGUF']).resolve()
    image = Image.new('RGB', (320, 96), 'white')
    ImageDraw.Draw(image).text((12, 20), 'Invoice ' + number, fill='black', font_size=32)
    image.save(tmp_path / 'page.png')
    work = tmp_path / 'run'
    subprocess.run([
        sys.executable, 'version/v8/scripts/run_multimodal_bridge_v8.py',
        '--decoder-gguf', checkpoint / 'OCRia-1-Q8_0.gguf',
        '--encoder-gguf', checkpoint / 'mmproj-OCRia-1-f16.gguf',
        '--composition-circuit', 'qwen36vl', '--workdir', work,
        '--image-path', tmp_path / 'page.png', '--prompt', 'Read the text.',
        '--thinking-mode', 'suppressed', '--max-tokens', '24',
    ], cwd=root, check=True, timeout=600)
    report = json.loads((work / 'bridge_report.json').read_text())
    assert report['status'] == 'ok'
    assert report['generation_stop_reason'] == 'stop_token'
    assert report['generated_text'].strip() == f'```markdown\n# Invoice {number}\n```'
