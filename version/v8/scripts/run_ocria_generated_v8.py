#!/usr/bin/env python3
"""Build or run bounded upright Latin OCR with generated CKE models."""

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from version.v8.scripts.ocria_generated_detector_v8 import DETECTOR_SHA256, import_detector, sha
from version.v8.scripts.ocria_generated_latin_v8 import CHARSET_SHA256, LATIN_SHA256, import_latin


def read_pinned(path, digest):
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError(f'unexpected asset identity: {path.name}')
    return raw


def pack(folder, graph, weights, declarations, ports, isa, config=None):
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    folder.mkdir()
    _, arena, _, _ = compile_checked_weight_graph(folder, graph, weights, declarations,
        source_config=config, provider_warnings='report', c_standard='gnu11', target_isa=isa)
    memory = json.loads((folder/'layout.json').read_text())['memory']
    offsets = {row['name']: row for row in memory['activations']['buffers']}
    start, count = memory['weights']['base_offset'], memory['weights']['size']
    weights = ctypes.string_at(ctypes.addressof(arena) + start, count)
    (folder/'weights.bin').write_bytes(weights)
    result = {}
    for name, shape, dtype in ports:
        row = offsets[name]
        if row['size'] < math.prod(shape) * 4 or row['dtype'] != dtype:
            raise ValueError(f'generated buffer disagrees with the runtime port: {name}')
        result[name] = {'offset': row['abs_offset'], 'shape': shape, 'dtype': dtype}
    return {'arena_bytes': len(arena), 'weights_offset': start, 'weights_bytes': count,
            'weights_sha256': sha(weights), 'ports': result,
            'build_sha256': sha((folder/'build-identity.json').read_bytes()),
            'generated_c_bytes': (folder/'generated.c').stat().st_size}


def build(assets, bundle, height, width, rec_width, isa, *, packed_pointwise=False, byte_activations=False,
          bucket_widths=(), detector_channel_layout=False):
    det = read_pinned(assets/'det.onnx', DETECTOR_SHA256)
    rec = read_pinned(assets/'rec_latin.onnx', LATIN_SHA256)
    charset = read_pinned(assets/'rec_latin.charset.json', CHARSET_SHA256)
    dg, dw, dd, heat, shape = import_detector(det,height,width,channel_layout=detector_channel_layout)
    rg, rw, rd, classes, config = import_latin(rec, rec_width, packed_pointwise=packed_pointwise,
                                              byte_activations=byte_activations)
    if len(json.loads(charset)) + 1 != classes:
        raise ValueError('charset does not cover recognizer classes')
    bucket_widths = sorted(set(bucket_widths))
    if bucket_widths and (not byte_activations or len(bucket_widths) > 4 or any(
            type(w) is not int or w % 32 or not 32 <= w < rec_width for w in bucket_widths)):
        raise ValueError('byte crop buckets must be at most four distinct smaller multiples of 32')
    if bucket_widths:
        from version.v8.scripts.ocria_byte_circuit_v8 import horizontal_crop_guard
        step, right = horizontal_crop_guard(rec)
        if step != 4:
            raise ValueError('unexpected crop time stride')
    bundle.mkdir(parents=True)
    specs = {}
    specs['detector'] = pack(bundle/'detector', dg, dw, dd,
        [('pixels', [1, 3, height, width], 'fp32'), (heat, [1, *shape], 'fp32')], isa)
    specs['latin'] = pack(bundle/'latin', rg, rw, rd,
        [('pixels', [1, 1, 32, rec_width], 'fp32'), ('ids', [1, rec_width//4], 'i32'),
         ('confidence', [1, rec_width//4], 'fp32')], isa, config)
    if bucket_widths:
        specs['crop_guard'] = {'step': step, 'right': right}
        specs['buckets'] = {}
        for w in bucket_widths:
            bg, bw, bd, _, cfg = import_latin(rec,w,byte_activations=True)
            specs['buckets'][str(w)] = pack(bundle/f'latin-{w}',bg,bw,bd,
                [('pixels',[1,1,32,w],'fp32'),('ids',[1,w//4],'i32'),
                 ('confidence',[1,w//4],'fp32')],isa,cfg)
    (bundle/'charset.json').write_bytes(charset)
    (bundle/'ocria.json').write_text(json.dumps({'version': 1, 'heat': heat, **specs}, indent=2) + '\n')


class NativeStage:
    def __init__(self, folder, spec, symbol, ports):
        import numpy as np
        from version.v8.scripts.checked_bundle_evidence_v8 import load_verified_checked_bundle

        n, offset, count = (spec[k] for k in ('arena_bytes', 'weights_offset', 'weights_bytes'))
        if (any(type(x) is not int for x in (n, offset, count)) or not 0 < n <= 1 << 30
                or offset < 0 or not 0 < count <= n - offset or spec['ports'].keys() != ports.keys()):
            raise ValueError('invalid native stage extent or ports')
        ranges = [(offset, offset + count)]
        for name, (axes, dtype) in ports.items():
            port = spec['ports'][name]
            pos, shape = port['offset'], port['shape']
            if (type(pos) is not int or pos < 0 or pos % 4 or not isinstance(shape, list)
                    or len(shape) != len(axes) or port['dtype'] != dtype
                    or any(type(x) is not int or x <= 0 or expected not in (None, x)
                           for x, expected in zip(shape, axes))):
                raise ValueError(f'invalid native port: {name}')
            end = pos + math.prod(shape) * 4
            if end > n or any(pos < right and left < end for left, right in ranges):
                raise ValueError(f'out-of-bounds or overlapping native port: {name}')
            ranges.append((pos, end))
        # Bind the runtime ports to the actual build layout, not just to a plausible extent.
        identity = read_pinned(folder/'build-identity.json', spec['build_sha256'])
        metadata = json.loads(identity)
        layout = json.loads(read_pinned(folder/'layout.json', metadata['layout_sha256']))['memory']
        by_name = {row['name']: row for row in layout['activations']['buffers']}
        if (n, offset, count) != (layout['arena']['total_size'], layout['weights']['base_offset'],
                                   layout['weights']['size']):
            raise ValueError('native arena disagrees with the generated layout')
        for name, port in spec['ports'].items():
            row = by_name[name]
            if (port['offset'] != row['abs_offset'] or row['dtype'] != port['dtype']
                    or math.prod(port['shape']) != math.prod(json.loads(row['shape']))):
                raise ValueError(f'native port disagrees with the generated layout: {name}')
        with (folder/'weights.bin').open('rb') as stream:
            data = stream.read(count + 1)
        if len(data) != count or sha(data) != spec['weights_sha256']:
            raise ValueError('native weights disagree with bundle manifest')
        self.library = load_verified_checked_bundle(folder/'generated.so', folder/'build-identity.json',
                                                   spec['build_sha256'])
        self.fn = getattr(self.library, symbol)
        self.fn.argtypes, self.fn.restype = [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int
        self.raw = (ctypes.c_uint8 * (n + 63))()
        delta = (-ctypes.addressof(self.raw)) & 63
        self.address, self.size = ctypes.addressof(self.raw) + delta, n
        ctypes.memmove(self.address + offset, data, count)
        self.views = {}
        for name, (_, dtype) in ports.items():
            port = spec['ports'][name]
            self.views[name] = np.ndarray(port['shape'], np.float32 if dtype == 'fp32' else np.int32,
                                          buffer=self.raw, offset=delta+port['offset'])

    def run(self, values):
        if values.dtype != self.views['pixels'].dtype or values.shape != self.views['pixels'].shape:
            raise ValueError('input geometry disagrees with generated bundle')
        self.views['pixels'][...] = values
        if self.fn(self.address, self.size):
            raise ValueError('generated OCR stage failed')
        return tuple(arr for name, arr in self.views.items() if name != 'pixels')


def crop_boxes(heatmap, width, height):
    from scipy.ndimage import find_objects, label

    labels, count = label(heatmap > 0.55)
    if count > 2048:
        raise ValueError('too many detector components')
    sx, sy = width / heatmap.shape[1], height / heatmap.shape[0]
    boxes = []
    for key, (y, x) in enumerate(find_objects(labels), 1):
        selected = labels[y, x] == key
        if selected.sum() < 2 or heatmap[y, x][selected].mean() < 0.6:
            continue
        pad = 0.75 * (y.stop - y.start)
        boxes.append((max(0, math.floor((x.start-pad)*sx)), max(0, math.floor((y.start-pad)*sy)),
                      min(width, math.ceil((x.stop+pad)*sx)), min(height, math.ceil((y.stop+pad)*sy))))
    if len(boxes) > 128:
        raise ValueError('too many text regions')
    return boxes


def decode_ctc(ids, charset):
    text, previous = [], 0
    for index in ids:
        if not 0 <= index <= len(charset):
            raise ValueError('recognizer returned a token outside its charset')
        if index and index != previous:
            text.append(charset[index-1])
        previous = index
    return ''.join(text).strip()


def read_rows(regions):
    rows = []
    for box, text in sorted(regions, key=lambda item: item[0][1]+item[0][3]):
        center = (box[1]+box[3])/2
        if not rows or abs(center-rows[-1][0]) > (box[3]-box[1])/2:
            rows.append((center, []))
        rows[-1][1].append((box[0], text))
    return '\n'.join(' '.join(text for _, text in sorted(row, key=lambda item: item[0]))
                     for _, row in rows)


def score_facts(text, facts):
    lines = [' '.join(line.upper().split()) for line in text.splitlines()]
    missing = [fact for fact in facts if not any(
        re.search(r'(?<![\w$])' + re.escape(' '.join(fact.upper().split())) + r'(?![\w.])', line)
        for line in lines)]
    return {'matched': len(facts)-len(missing), 'expected': len(facts), 'missing': missing}


def choose_rec_width(width, rec_width, bucket_widths, guard):
    if width > rec_width:
        raise ValueError('text crop exceeds generated Latin width')
    if not bucket_widths:
        return rec_width
    step, right = guard
    # A shorter graph must retain the white right context of the full graph
    # for the last CTC position actually read by the caller.
    reach = (width//step-1)*step+right+1
    return next((w for w in sorted(bucket_widths) if w >= max(width,reach)),rec_width)


def ocr(image, detector, recognizer, input_size, rec_width, charset, *, buckets=None, guard=None):
    import numpy as np
    from PIL import Image, ImageOps

    start = time.perf_counter()
    with Image.open(image) as source:
        if source.format not in ('PNG', 'JPEG') or source.width * source.height > 4_000_000:
            raise ValueError('expected a bounded PNG or JPEG image')
        rgb = ImageOps.exif_transpose(source).convert('RGB')
    factor = min(1, 768 / max(rgb.size))
    size = tuple(max(32, round(edge * factor / 32) * 32) for edge in rgb.size)
    if size != input_size:
        raise ValueError(f'image rounds to {size}, but the bundle requires {input_size}')
    pixels = np.ascontiguousarray((np.asarray(rgb.resize(size, Image.Resampling.BOX),
                                            dtype=np.float32)/127.5 - 1).transpose(2, 0, 1)[None])
    tick = time.perf_counter()
    heat, = detector(pixels)
    detector_ms = (time.perf_counter()-tick)*1000
    boxes = crop_boxes(heat[0, 0], *rgb.size)
    regions, ids_by_box, confidences, widths, rec_ms = [], [], [], [], 0.0
    for box in boxes:
        gray = rgb.crop(box).convert('L')
        width = min(1024, max(16, round(gray.width * 32 / gray.height)))
        padded = choose_rec_width(width,rec_width,buckets,guard)
        widths.append(padded)
        crop = np.ones((1, 1, 32, padded), dtype=np.float32)
        resample = Image.Resampling.BOX if gray.height > 32 else Image.Resampling.BILINEAR
        crop[0, 0, :, :width] = np.asarray(gray.resize((width, 32), resample), dtype=np.float32)/127.5 - 1
        tick = time.perf_counter()
        ids, confidence = (buckets[padded] if padded != rec_width else recognizer)(crop)
        rec_ms += (time.perf_counter()-tick)*1000
        if (ids.shape != (1, padded//4) or ids.shape != confidence.shape
                or not np.isfinite(confidence).all()):
            raise ValueError('invalid CTC outputs')
        used = ids[0, :width//4].tolist()
        ids_by_box.append(used)
        confidences.append(confidence[0, :width//4].copy())
        text = decode_ctc(used, charset)
        if text:
            regions.append((box, text))
    text = read_rows(regions)
    elapsed = (time.perf_counter()-start)*1000
    return {'text': text, 'boxes': boxes, 'ids': ids_by_box, 'confidences': confidences,
            'widths': widths, 'heat': heat.copy(),
            'ms': {'full_ocr': elapsed, 'detector': detector_ms, 'latin': rec_ms}}


def benchmark(pair, image, size, width, charset, repeats, **routing):
    first = ocr(image, *pair, size, width, charset, **routing)
    samples = []
    wall, cpu = time.perf_counter(), time.process_time()
    for _ in range(repeats):
        value = ocr(image, *pair, size, width, charset, **routing)
        if any(value[k] != first[k] for k in ('text', 'boxes', 'ids', 'widths')):
            raise ValueError('unstable OCR result on repeated execution')
        samples.append(value['ms'])
    elapsed = time.perf_counter() - wall
    first['busy_core_equivalents'] = (time.process_time() - cpu) / elapsed
    first['timing'] = {stage: {'median_ms': statistics.median(s[stage] for s in samples),
                               'samples_ms': [s[stage] for s in samples]} for stage in samples[0]}
    return first


def oracle_pair(assets, threads):
    import onnxruntime as ort

    det = read_pinned(assets/'det.onnx', DETECTOR_SHA256)
    rec = read_pinned(assets/'rec_latin.onnx', LATIN_SHA256)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    sessions = [ort.InferenceSession(data, sess_options=options, providers=['CPUExecutionProvider'])
                for data in (det, rec)]
    pair = tuple((lambda values, session=session: session.run(None, {'x': values})) for session in sessions)
    return pair, {'onnxruntime_version': ort.__version__, 'worker_spinning': False,
                  'detector_onnx_bytes': len(det), 'latin_onnx_bytes': len(rec)}


def run(bundle, image, threads, repeats, facts, oracle=None, *, oracle_only=False):
    import numpy as np

    spec = json.loads((bundle/'ocria.json').read_text())
    if type(spec.get('version')) is not int or spec['version'] != 1:
        raise ValueError('unsupported OCR bundle version')
    charset = json.loads(read_pinned(bundle/'charset.json', CHARSET_SHA256))

    def summary(lane):
        output = {k: lane[k] for k in ('text', 'timing', 'busy_core_equivalents')}
        output.update({'crop_count': len(lane['boxes']), 'ctc_steps': sum(map(len, lane['ids']))})
        if 'widths' in lane:
            output['crop_widths'] = lane['widths']
        if facts:
            output['facts'] = score_facts(lane['text'], facts)
        return output

    result = {'scope': 'bounded PNG/JPEG, upright Latin only; no router or PDF pipeline',
              'threads': threads, 'cpu_affinity': sorted(os.sched_getaffinity(0))}
    bucket_specs = spec.get('buckets', {})
    if not isinstance(bucket_specs, dict):
        raise ValueError('invalid crop bucket manifest')
    if bucket_specs:
        declared = spec.get('crop_guard')
        full_width = spec['latin']['ports']['pixels']['shape'][-1]
        if (not isinstance(declared, dict) or declared != {'step': 4, 'right': 79}
                or any(type(n) is not int for n in declared.values()) or len(bucket_specs) > 4
                or any(not re.fullmatch(r'[1-9][0-9]{1,3}', k) for k in bucket_specs)):
            raise ValueError('invalid pinned crop bucket spec')
        widths = sorted(map(int,bucket_specs))
        if any(not 32 <= w < full_width or w % 32 for w in widths):
            raise ValueError('invalid pinned crop bucket spec')
        guard = (declared['step'], declared['right'])

    def routing_for(recognizer):
        return {'buckets': {w: recognizer for w in widths}, 'guard': guard} if bucket_specs else {}

    if oracle_only:
        if oracle is None:
            raise ValueError('oracle-only measurement requires pinned ONNX assets')
        size = tuple(spec['detector']['ports']['pixels']['shape'][:1:-1])
        width = spec['latin']['ports']['pixels']['shape'][-1]
        pair, identity = oracle_pair(oracle, threads)
        result['oracle'] = {**summary(benchmark(pair, image, size, width, charset, repeats,
                                                **routing_for(pair[1]))), **identity}
        return result

    os.environ['CK_NUM_THREADS'] = os.environ['CK_THREADPOOL_CAPACITY'] = str(threads)
    detector = NativeStage(bundle/'detector', spec['detector'], 'ck_ocria_detector', {
        'pixels': ((1, 3, None, None), 'fp32'), spec['heat']: ((1, 1, None, None), 'fp32')})
    latin = NativeStage(bundle/'latin', spec['latin'], 'ck_ocria_latin', {
        'pixels': ((1, 1, 32, None), 'fp32'), 'ids': ((1, None), 'i32'),
        'confidence': ((1, None), 'fp32')})
    size = detector.views['pixels'].shape[:1:-1]
    width = latin.views['pixels'].shape[-1]
    native_routing = {}
    if bucket_specs:
        native_routing = {'guard': guard, 'buckets': {w: NativeStage(
            bundle/f'latin-{w}',bucket_specs[str(w)],'ck_ocria_latin',{
                'pixels': ((1,1,32,w),'fp32'),'ids': ((1,w//4),'i32'),
                'confidence': ((1,w//4),'fp32')}).run for w in widths}}
    native = benchmark((detector.run, latin.run), image, size, width, charset, repeats, **native_routing)
    if any(k == 'onnx' or k.startswith(('onnx.', 'onnxruntime')) for k in sys.modules):
        raise ValueError('native runtime unexpectedly loaded ONNX')
    result.update({'native': summary(native), 'native_onnx_loaded': False,
              'native_footprint': {stage: {
                  'weight_bytes': spec[stage]['weights_bytes'],
                  'workspace_bytes': spec[stage]['arena_bytes']-spec[stage]['weights_bytes'],
                  'generated_c_bytes': spec[stage]['generated_c_bytes'],
                  'library_bytes': (bundle/stage/'generated.so').stat().st_size}
                  for stage in ('detector', 'latin')}})
    if bucket_specs:
        result['additional_bucket_footprint'] = {w: {
            'weight_bytes': bucket_specs[str(w)]['weights_bytes'],
            'workspace_bytes': bucket_specs[str(w)]['arena_bytes']-bucket_specs[str(w)]['weights_bytes'],
            'library_bytes': (bundle/f'latin-{w}'/'generated.so').stat().st_size} for w in widths}
    if oracle is not None:
        pair, identity = oracle_pair(oracle, threads)
        reference = benchmark(pair, image, size, width, charset, repeats, **routing_for(pair[1]))
        same_boxes = reference['boxes'] == native['boxes']
        result['oracle'] = {**summary(reference), **identity}
        result['comparison'] = {
            'detector_max_abs': float(np.max(np.abs(reference['heat'] - native['heat']))),
            'boxes_exact': same_boxes,
            'used_ctc_ids_exact': reference['ids'] == native['ids'] if same_boxes else None,
            'used_confidence_max_abs': max((float(np.max(np.abs(a-b))) for a, b in
                zip(reference['confidences'], native['confidences'], strict=True)), default=0.0) if same_boxes else None,
            'text_exact': reference['text'] == native['text']}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('build')
    create.add_argument('assets', type=Path)
    create.add_argument('bundle', type=Path)
    create.add_argument('--height', type=int, default=512)
    create.add_argument('--width', type=int, default=512)
    create.add_argument('--latin-width', type=int, default=512)
    create.add_argument('--latin-bucket-width', type=int, action='append', default=[])
    create.add_argument('--detector-channel-layout', action='store_true',
                        help='use the detector channel-contiguous FP32 circuit with fused ReLU')
    create.add_argument('--target-isa', choices=('portable', 'avx2_fma', 'avx_vnni', 'avx512_vnni'),
                        default='portable')
    modes = create.add_mutually_exclusive_group()
    modes.add_argument('--packed-pointwise', action='store_true',
                        help='opt in to the affine INT8 recognizer pointwise provider')
    modes.add_argument('--byte-activations', action='store_true',
                       help='opt in to UINT8 activations across the full recognizer backbone')
    execute = sub.add_parser('run')
    execute.add_argument('bundle', type=Path)
    execute.add_argument('image', type=Path)
    execute.add_argument('--threads', type=int, default=1)
    execute.add_argument('--repeats', type=int, default=5)
    execute.add_argument('--fact', action='append', default=[])
    execute.add_argument('--oracle', type=Path)
    execute.add_argument('--oracle-only', action='store_true',
                         help='measure the ONNX lane in a process without loading generated libraries')
    args = parser.parse_args()
    if args.command == 'build':
        build(args.assets, args.bundle, args.height, args.width, args.latin_width, args.target_isa,
              packed_pointwise=args.packed_pointwise, byte_activations=args.byte_activations,
              bucket_widths=args.latin_bucket_width, detector_channel_layout=args.detector_channel_layout)
    else:
        if not 1 <= args.threads <= len(os.sched_getaffinity(0)) or not 1 <= args.repeats <= 100:
            parser.error('invalid thread or repeat count')
        if any(not fact.strip() for fact in args.fact):
            parser.error('facts must not be empty')
        if args.oracle_only and args.oracle is None:
            parser.error('--oracle-only requires --oracle')
        result = run(args.bundle, args.image, args.threads, args.repeats, args.fact, args.oracle,
                     oracle_only=args.oracle_only)
        print(json.dumps(result, indent=2))
        if args.fact and any(result[lane]['facts']['missing'] for lane in ('native', 'oracle') if lane in result):
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
