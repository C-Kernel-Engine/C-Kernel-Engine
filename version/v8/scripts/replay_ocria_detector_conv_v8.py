#!/usr/bin/env python3
"""Compare OCRia detector heatmaps with only ONNX Conv delegated to CKE.

Requires operator-installed onnx, numpy, Pillow and the pinned detector weights.
This hybrid replay does not run a generated detector or LiteParse preprocessing.
"""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path


DETECTOR_SHA256 = '70ea641d74c4d7d3acb734002cc1507350d8350ad44aeedc6f8ac6017dbcff7a'
TOLERANCE = 2e-5


def replay(detector, engine, image):
    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator
    from onnx.reference.op_run import OpRun
    from PIL import Image

    packed = detector.read_bytes()
    if hashlib.sha256(packed).hexdigest() != DETECTOR_SHA256:
        raise ValueError('not the pinned OCRia-nano 1.0.0 detector')
    model = onnx.load_model_from_string(packed)
    library = C.CDLL(str(engine))
    native = library.audio_conv2d_whc_grouped_f32
    fp32 = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    native.argtypes = [fp32] * 4 + [C.c_int] * 11
    native.restype = C.c_int
    library.ck_set_num_threads.argtypes = [C.c_int]
    library.ck_set_num_threads(1)

    def with_native_convs(values, *, mutate=False):
        groups_seen = []

        class Conv(OpRun):
            op_domain = ''

            def _run(self, x, w, b=None, auto_pad=None, dilations=None, group=None,
                     kernel_shape=None, pads=None, strides=None):
                if (auto_pad not in (None, 'NOTSET') or list(dilations or [1, 1]) != [1, 1]
                        or x.ndim != 4 or w.ndim != 4 or x.shape[0] != 1):
                    raise ValueError('unsupported detector Conv contract')
                _, channels, height, width = x.shape
                filters, channels_per_group, kh, kw = w.shape
                py, px, bottom, right = pads or (0, 0, 0, 0)
                sy, sx = strides or (1, 1)
                groups = 1 if group is None else group
                if ((py, px) != (bottom, right) or min(sx, sy, groups) <= 0
                        or channels_per_group * groups != channels
                        or (kernel_shape is not None and list(kernel_shape) != [kh, kw])
                        or (b is not None and b.shape != (filters,))):
                    raise ValueError('unsupported detector Conv geometry')
                oh, ow = (height + 2 * py - kh) // sy + 1, (width + 2 * px - kw) // sx + 1
                if min(oh, ow) <= 0:
                    raise ValueError('invalid detector Conv output shape')
                weights = np.ascontiguousarray(w)
                if mutate and not groups_seen:
                    weights = weights.copy()
                    weights.flat[0] += 1
                bias = np.zeros(filters, dtype=np.float32) if b is None else np.ascontiguousarray(b)
                out = np.empty((1, filters, oh, ow), dtype=np.float32)
                # The provider's WHC name describes its axes, with W contiguous as in NCHW.
                if native(np.ascontiguousarray(x), weights, bias, out, width, height, channels,
                          filters, kw, kh, sx, sy, px, py, groups, ow, oh):
                    raise RuntimeError('CKE rejected detector Conv')
                groups_seen.append(groups)
                return (out,)

        output, = ReferenceEvaluator(model, new_ops=[Conv]).run(None, {'x': values})
        if len(groups_seen) != 40 or not any(g > 1 for g in groups_seen):
            raise ValueError('incomplete native detector convolution coverage')
        return output, groups_seen

    with Image.open(image) as source:
        rgb = source.convert('RGB').resize((96, 64), Image.Resampling.BICUBIC)
        values = (np.asarray(rgb, dtype=np.float32) / 255).transpose(2, 0, 1)[None]
    reference, = ReferenceEvaluator(model).run(None, {'x': values})
    candidate, groups = with_native_convs(values)
    changed, _ = with_native_convs(values, mutate=True)
    matches = bool(np.allclose(candidate, reference, atol=TOLERANCE, rtol=TOLERANCE))
    mutation_detected = not bool(np.allclose(changed, reference, atol=TOLERANCE, rtol=TOLERANCE))
    return {'status': 'PASS' if matches and mutation_detected else 'FAIL',
            'scope': 'ONNX detector; only Conv executes in CKE',
            'detector_sha256': DETECTOR_SHA256, 'engine_sha256': hashlib.sha256(engine.read_bytes()).hexdigest(),
            'image_sha256': hashlib.sha256(image.read_bytes()).hexdigest(), 'heatmap_shape': list(reference.shape),
            'native_convs': len(groups), 'grouped_convs': sum(g > 1 for g in groups),
            'atol': TOLERANCE, 'rtol': TOLERANCE, 'max_abs': float(np.max(np.abs(candidate - reference))),
            'mutation_detected': mutation_detected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('detector', 'engine', 'image', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    with args.output.open('x') as output:
        try:
            report = replay(args.detector.resolve(), args.engine.resolve(), args.image)
        except (ImportError, OSError, ValueError, RuntimeError, TypeError) as error:
            report = {'status': 'FAIL', 'error': str(error)}
        json.dump(report, output, indent=2)
        output.write('\n')
    print(report['status'])
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
