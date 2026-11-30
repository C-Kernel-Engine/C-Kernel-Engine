#!/usr/bin/env python3
"""Experimental upright Latin image OCR with CKE convolution providers.

This runs the released detector and Latin recognizer. ONNX executes operations
other than Conv, and Python owns image geometry and CTC decoding. This is not
generated-native OCR, LiteParse parity, or a multilingual or table parser.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from .replay_ocria_detector_conv_v8 import DETECTOR_SHA256, TOLERANCE, native_conv_override
else:
    from replay_ocria_detector_conv_v8 import DETECTOR_SHA256, TOLERANCE, native_conv_override


ASSETS = {
    'det.onnx': DETECTOR_SHA256,
    'rec_latin.onnx': '7ac8f6815b4b127f244c14f86c51f65224c82e022c1ee71f867f2be955be4da4',
    'rec_latin.charset.json': 'd386eea5691a4f3d9e40f48a3979cf859caf626c3ec43214c7911a713e1f4ed0',
}


def read_assets(directory):
    assets = {}
    for name, digest in ASSETS.items():
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'wrong OCRia-nano 1.0.0 asset: {name}')
        assets[name] = data
    return assets


def decode_ctc(ids, charset):
    text, previous = [], 0
    for index in ids:
        if not 0 <= index <= len(charset):
            raise ValueError('recognizer returned a token outside its charset')
        if index and index != previous:
            text.append(charset[index - 1])
        previous = index
    return ''.join(text).strip()


def read_rows(regions):
    rows = []
    for region in sorted(regions, key=lambda item: sum(item['box'][1::2])):
        _, top, _, bottom = region['box']
        center = (top + bottom) / 2
        if not rows or abs(center - rows[-1][0]) > (bottom - top) / 2:
            rows.append((center, []))
        rows[-1][1].append(region)
    return [' '.join(item['text'] for item in sorted(row, key=lambda item: item['box'][0]))
            for _, row in rows]


def score_facts(text, facts):
    if not facts or any(not fact.strip() for fact in facts):
        raise ValueError('expected facts must be nonempty text')
    lines = [' '.join(line.upper().split()) for line in text.splitlines()]
    missing = []
    for fact in facts:
        expected = ' '.join(fact.upper().split())
        pattern = r'(?<![\w$])' + re.escape(expected) + r'(?![\w.])'
        if not any(re.search(pattern, line) for line in lines):
            missing.append(fact)
    return {'matched': len(facts) - len(missing), 'expected': len(facts), 'missing': missing}


def crop_boxes(heatmap, width, height):
    from scipy.ndimage import find_objects, label

    labels, count = label(heatmap > 0.55)
    if count > 2048:
        raise ValueError('too many detector components for the bounded evaluation')
    sx, sy = width / heatmap.shape[1], height / heatmap.shape[0]
    boxes = []
    for key, (y, x) in enumerate(find_objects(labels), 1):
        selected = labels[y, x] == key
        if selected.sum() < 2 or heatmap[y, x][selected].mean() < 0.6:
            continue
        # Expand the detector's shrunken text kernels into axis-aligned crops.
        pad = 0.75 * (y.stop - y.start)
        boxes.append((max(0, math.floor((x.start - pad) * sx)),
                      max(0, math.floor((y.start - pad) * sy)),
                      min(width, math.ceil((x.stop + pad) * sx)),
                      min(height, math.ceil((y.stop + pad) * sy))))
    if len(boxes) > 128:
        raise ValueError('too many text regions for the bounded evaluation')
    return boxes


def run(assets, engine, image):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx.reference import ReferenceEvaluator
    from PIL import Image, ImageOps

    det_raw, rec_raw = assets['det.onnx'], assets['rec_latin.onnx']
    charset = json.loads(assets['rec_latin.charset.json'])
    groups = []
    override = native_conv_override(engine, groups)
    det = ReferenceEvaluator(onnx.load_model_from_string(det_raw), new_ops=[override])
    # Q/DQ with this export's attributes is unchanged; Python's reference lacks
    # the opset-17 implementation. ORT below consumes the original model bytes.
    rec = ReferenceEvaluator(onnx.version_converter.convert_version(
        onnx.load_model_from_string(rec_raw), 19), new_ops=[override])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    providers = ['CPUExecutionProvider']
    det_oracle = ort.InferenceSession(det_raw, sess_options=opts, providers=providers)
    rec_oracle = ort.InferenceSession(rec_raw, sess_options=opts, providers=providers)

    with Image.open(image) as source:
        if source.format not in ('PNG', 'JPEG') or source.width * source.height > 4_000_000:
            raise ValueError('expected a bounded PNG or JPEG image')
        rgb = ImageOps.exif_transpose(source).convert('RGB')
    cap = min(1, 768 / max(rgb.size))
    size = tuple(max(32, round(edge * cap / 32) * 32) for edge in rgb.size)
    input_rgb = np.asarray(rgb.resize(size, Image.Resampling.BOX), dtype=np.float32)
    data = (input_rgb / 127.5 - 1).transpose(2, 0, 1)[None]
    heat, = det.run(None, {'x': data})
    expected, = det_oracle.run(None, {'x': data})
    if len(groups) != 40:
        raise ValueError('not all detector convolutions ran in CKE')
    maximum = float(np.max(np.abs(heat - expected)))
    heat_ok = bool(np.allclose(heat, expected, atol=TOLERANCE, rtol=TOLERANCE))
    boxes = crop_boxes(heat[0, 0], *rgb.size)
    boxes_match = boxes == crop_boxes(expected[0, 0], *rgb.size)
    regions, agree, max_conf = [], True, 0.0
    for box in boxes:
        gray = rgb.crop(box).convert('L')
        width = min(1024, max(16, round(gray.width * 32 / gray.height)))
        padded = (width + 31) // 32 * 32
        crop = np.ones((1, 1, 32, padded), dtype=np.float32)
        resample = Image.Resampling.BOX if gray.height > 32 else Image.Resampling.BILINEAR
        crop[0, 0, :, :width] = np.asarray(gray.resize((width, 32), resample), dtype=np.float32) / 127.5 - 1
        before = len(groups)
        ids, confidence = rec.run(None, {'x': crop})
        oracle_ids, oracle_conf = rec_oracle.run(None, {'x': crop})
        if len(groups) - before != 29 or not ids.shape[-1] or padded % ids.shape[-1]:
            raise ValueError('incomplete CKE recognizer execution or invalid time axis')
        steps = width // (padded // ids.shape[-1])
        agree &= bool(np.array_equal(ids[0, :steps], oracle_ids[0, :steps]))
        max_conf = max(max_conf, float(np.max(np.abs(confidence[0, :steps] - oracle_conf[0, :steps]))))
        text = decode_ctc(ids[0, :steps], charset)
        if text:
            regions.append({'box': box, 'text': text})
    rows = read_rows(regions)
    return {'status': 'PASS' if heat_ok and boxes_match and agree and rows else 'FAIL',
            'scope': 'Hybrid CKE Conv with ONNX non-Conv operations; upright Latin image only',
            'generated_native': 'NOT_TESTED', 'known_answer_accuracy': 'NOT_SCORED',
            'text': '\n'.join(rows), 'regions': regions, 'detector_max_abs': maximum,
            'detector_boxes_match': boxes_match, 'recognizer_used_ids_exact': agree,
            'recognizer_used_confidence_max_abs': max_conf,
            'detector_convs': 40, 'recognizer_convs': len(groups) - 40,
            'model_sha256': ASSETS, 'engine_sha256': hashlib.sha256(engine.read_bytes()).hexdigest(),
            'image_sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
            'onnxruntime_version': ort.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('models', 'engine', 'image', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--expect', action='append', help='Optional known text fact; repeat to gate a fixture')
    args = parser.parse_args()
    with args.output.open('x') as output:
        try:
            report = run(read_assets(args.models), args.engine.resolve(), args.image)
            if args.expect:
                report['known_answer_accuracy'] = score_facts(report['text'], args.expect)
                if report['known_answer_accuracy']['missing']:
                    report['status'] = 'FAIL'
        except (ImportError, OSError, ValueError, RuntimeError, TypeError) as error:
            report = {'status': 'FAIL', 'error': str(error)}
        json.dump(report, output, indent=2)
        output.write('\n')
    if 'text' in report:
        print(report['text'])
    print(report['status'])
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
