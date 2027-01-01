import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from version.v8.tools.ir_gallery import build


class GalleryTest(unittest.TestCase):
    def test_display_name_is_not_a_capability(self):
        from version.v8.tools.ir_gallery import describe
        report = describe({'files': {'run_config': {'model': 'whisper-fixture'}}}, '')
        self.assertEqual(report['kind'], 'Other')
        self.assertEqual(report['scope'], 'IR snapshot')

    def test_portable_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'runs'
            root.mkdir()
            out = Path(tmp) / 'gallery'
            payload = {'files': {'run_config': {'model': 'whisper-encoder-fixture', 'modality': 'ASR', 'fixture': True}}}
            snapshot = 'window.EMBEDDED_IR_DATA = ' + json.dumps(payload) + ';'
            (root / 'ir_report.html').write_text(snapshot)
            (root / 'weights.bump').write_bytes(b'private')
            (root / 'ir_gallery.json').write_text('{"scope":"<bounded>"}')
            shutil.copytree(root, root / 'second', ignore=shutil.ignore_patterns('second'))
            before = {p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            index = build(root, out)
            self.assertEqual(before, {p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()})
            viewer = (out / 'templates.html').read_text()
            self.assertIn('qwen3_vl_vision', viewer)
            self.assertNotIn('window.EMBEDDED_IR_DATA', viewer)
            self.assertNotIn('whisper-encoder-fixture', viewer)
            shutil.rmtree(root)
            build(root, out)
            rows = json.loads((out / 'index.json').read_text())
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['kind'], 'ASR')
            self.assertEqual((out / rows[0]['link']).read_text(), snapshot)
            self.assertFalse(list(out.rglob('*.bump')))
            self.assertIn('&lt;bounded&gt;', index.read_text())
            self.assertIn('templates.html#circuit=', index.read_text())
            self.assertIn('qwen3_vl_vision', index.read_text())
