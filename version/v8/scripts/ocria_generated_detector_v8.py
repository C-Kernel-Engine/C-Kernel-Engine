#!/usr/bin/env python3
"""Import the pinned OCRia detector into an ordinary checked CKE circuit.

ONNX is used to read weights and resolve static shapes at build time. Its
evaluator is not used. The optional ONNX Runtime oracle is a separate lane.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DETECTOR_SHA256 = '70ea641d74c4d7d3acb734002cc1507350d8350ad44aeedc6f8ac6017dbcff7a'
TOLERANCE = 2e-5


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked_graph_builder(buffers):
    import numpy as np
    used_weights, declarations, ops = {}, {}, []

    def op(kind, kernel, inputs, shape, constants=None, refs=None, **dims):
        name = f'v{len(ops)}'
        c, h, w = shape
        buffers[name] = {'shape': [c, h*w]}
        node = {'id': name, 'op': kind, 'kernel': kernel, 'returns_status': True,
                'graph_slots': {'inputs': inputs, 'outputs': {'output': name}},
                'params': dims}
        if constants:
            node['params']['call_constants'] = constants
        if refs:
            node['weight_refs'] = refs
        ops.append(node)
        return name

    def weight(values):
        key = f'tensor_{len(used_weights)}'
        if values.dtype != np.float32:
            raise ValueError('expected FP32 convolution weights')
        used_weights[key] = np.ascontiguousarray(values)
        declarations[key] = (list(values.shape), 'F32')
        return key

    def conv(source, dims, output, kernel, bias, sy, sx, py, px, groups):
        ic, ih, iw = dims
        oc, oh, ow = output
        filters, channels, kh, kw = kernel.shape
        if (filters != oc or groups <= 0 or channels * groups != ic or oc % groups
                or min(sy, sx) <= 0 or min(py, px) < 0 or bias.shape != (oc,)
                or (oh, ow) != ((ih + 2*py - kh)//sy + 1, (iw + 2*px - kw)//sx + 1)):
            raise ValueError('invalid convolution geometry')
        return op('audio_conv2d', 'audio_conv2d_whc_grouped_f32', {'input': source}, output,
                  refs={'weight': weight(kernel), 'bias': weight(bias)},
                  input_width=iw, input_height=ih, input_channels=ic, output_channels=oc,
                  kernel_width=kw, kernel_height=kh, stride_width=sx, stride_height=sy,
                  padding_width=px, padding_height=py, groups=groups, output_width=ow, output_height=oh,
                  C_in=ic, H_in=ih, W_in=iw, C_out=oc, H_out=oh, W_out=ow,
                  C_in_per_group=channels, K_h=kh, K_w=kw)

    return op, conv, ops, used_weights, declarations


def checked_circuit(name, buffers, ops):
    return {
        'version': 3, 'name': name, 'family': 'bounded_graph', 'checked_native_entry': True,
        'activation_buffers': buffers, 'activation_bindings': {name: name for name in buffers},
        'contract': {'runtime_invariants': {'inference_only': True, 'tokens': 1,
                      'width': 1, 'heads': 1, 'inner': 1, 'mult': 1}},
        'sequence': ['block'],
        'block_types': {'block': {'sequence': ['header', 'body', 'footer'], 'header': [], 'footer': [],
                        'body': {'type': 'dense', 'ops': ops}}},
        'native_entry': {'function': f'ck_{name}', 'params': [
            {'c_type': 'uint8_t *', 'name': 'arena'}, {'c_type': 'size_t', 'name': 'arena_bytes'}],
            'arena': {'pointer': 'arena', 'bytes': 'arena_bytes'}},
    }


def import_detector(packed, height, width, *, channel_layout=False):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    if sha(packed) != DETECTOR_SHA256:
        raise ValueError('not the pinned OCRia-nano 1.0.0 detector')
    if any(type(n) is not int or not 32 <= n <= 768 or n % 32 for n in (height, width)):
        raise ValueError('detector dimensions must be multiples of 32 between 32 and 768')
    model = onnx.load_model_from_string(packed)
    shape = model.graph.input[0].type.tensor_type.shape
    for dim, size in zip(shape.dim, (1, 3, height, width), strict=True):
        dim.dim_value = size
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    shapes = {}
    for value in (*graph.input, *graph.value_info, *graph.output):
        dims = tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        if len(dims) == 4 and dims[0] == 1 and min(dims) > 0:
            shapes[value.name] = dims[1:]
    constants = {n.output[0]: numpy_helper.to_array(n.attribute[0].t)
                 for n in graph.node if n.op_type == 'Constant'}
    weights = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    buffers = {'pixels': {'shape': [3, height * width]}}
    names = {graph.input[0].name: 'external:pixels'}
    op, conv, ops, used_weights, declarations = checked_graph_builder(buffers)

    nodes = list(graph.node)
    # The two arithmetic nodes at ingress are a per-pixel RGB weighted sum.
    # A 1x1 convolution implements that reduction without materializing RGB products.
    if [n.op_type for n in nodes[:4]] != ['Constant', 'Mul', 'Constant', 'ReduceSum']:
        raise ValueError('unexpected detector ingress')
    mul, reduce = nodes[1], nodes[3]
    if mul.input[0] not in names or reduce.input[0] != mul.output[0] or constants[reduce.input[1]].tolist() != [1]:
        raise ValueError('unexpected detector channel reduction')
    projection = constants[mul.input[1]].reshape(1, 3, 1, 1)
    names[reduce.output[0]] = conv(names[mul.input[0]], shapes[mul.input[0]], shapes[reduce.output[0]],
                                  projection, np.zeros(1, dtype=np.float32), 1, 1, 0, 0, 1)

    fused = set()
    consumers = {}
    for node in nodes:
        for key in node.input:
            consumers.setdefault(key,[]).append(node)

    def store(value):
        key = f'tensor_{len(used_weights)}'
        used_weights[key] = np.ascontiguousarray(value)
        declarations[key] = (list(value.shape),'F32')
        return key

    def hwc(kernel, inputs, shape, sizes, refs=None, **dims):
        result = op(kernel+'_checked',kernel,inputs,shape,sizes,refs,**dims)
        c,h,w = shape
        buffers[result]['shape'] = [h*w,c]
        return result

    for node in nodes[4:]:
        if node.domain:
            raise ValueError('unexpected ONNX domain')
        if node.op_type == 'Constant':
            continue
        target, = node.output
        original = node.input[0]
        src, inp, out = names[original], shapes[original], shapes[target]
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        c, h, w = out
        n = math.prod(out)
        if node.op_type == 'Conv':
            py, px, pbottom, pright = attrs['pads']
            if attrs['dilations'] != [1, 1] or (py, px) != (pbottom, pright) or len(node.input) not in (2, 3):
                raise ValueError(f'unsupported detector convolution: {node.name}')
            sy, sx = attrs['strides']
            bias = weights[node.input[2]] if len(node.input) == 3 else np.zeros(c, dtype=np.float32)
            filt = weights[node.input[1]]
            if channel_layout:
                ic, ih, iw = inp
                oc, oh, ow = out
                _, kc, kh, kw = filt.shape
                groups = attrs['group']
                if (oc != filt.shape[0] or bias.shape != (oc,) or
                        (kh,kw,sy,sx,py,px,groups) != (1,1,1,1,0,0,1) and not (
                            kc == 1 and ((groups == ic == oc) or (groups == ic == 1)))):
                    raise ValueError('unsupported HWC convolution geometry')
                followers = consumers.get(target,[])
                relu = len(followers)==1 and followers[0].op_type=='Relu' and not followers[0].domain
                if relu:
                    fused.add(target)
                wf = filt.reshape(oc,-1).T
                names[target] = hwc('image_conv_hwc_f32',{'input': src},out,
                    {'ih':ih,'iw':iw,'ic':ic,'oh':oh,'ow':ow,'oc':oc,'kh':kh,'kw':kw,
                     'sy':sy,'sx':sx,'py':py,'px':px,'groups':groups,'relu':int(relu),
                     'ni':math.prod(inp),'nw':wf.size,'no':n},
                    {'weight':store(wf),'bias':store(bias)},IH=ih,IW=iw,IC=ic,
                    WK=wf.shape[0],OC=oc,OP=oh*ow)
            else:
                names[target] = conv(src,inp,out,filt,bias,sy,sx,py,px,attrs['group'])
        elif node.op_type == 'Relu' and inp == out:
            if original in fused:
                names[target] = src
                continue
            rows, stride = (h*w,c) if channel_layout else (c,h*w)
            names[target] = op('leaky_relu_strided_checked', 'leaky_relu_strided_f32_checked',
                               {'input': src}, out, {'leaky_input_elements': n, 'leaky_input_stride': stride,
                               'leaky_output_elements': n, 'leaky_output_stride': stride,
                               'leaky_rows': rows, 'leaky_columns': stride},
                               R=rows, C=stride, negative_slope=0.0)
        elif node.op_type == 'Add' and inp == out == shapes[node.input[1]]:
            names[target] = op('add_rows_checked', 'add_rows_checked_f32',
                               {'left': src, 'right': names[node.input[1]]}, out,
                               {'left_elements': n, 'right_elements': n, 'output_elements': n, 'elements': n}, N=n)
        elif node.op_type == 'Resize':
            if (attrs['mode'], attrs['coordinate_transformation_mode'], attrs['nearest_mode']) != (
                    b'nearest', b'asymmetric', b'floor') or list(node.input[1:2]) != [''] or (
                    constants[node.input[2]].tolist() != [1, 1, 2, 2] or out != (inp[0], inp[1]*2, inp[2]*2)):
                raise ValueError('unsupported detector resize')
            count = math.prod(inp)
            if channel_layout:
                names[target] = hwc('image_nearest2x_hwc_f32',{'input':src},out,
                                    {'h':inp[1],'w':inp[2],'c':c,'ni':count,'no':n},
                                    H=inp[1],W=inp[2],C=c,OP=h*w)
            else:
                names[target] = op('image_nearest2x_chw_checked', 'image_nearest2x_chw_f32', {'input': src},
                               out, {'input_elements': count, 'output_elements': n,
                                     'rows': inp[0]*inp[1], 'columns': inp[2]}, N=count, O=n)
        elif node.op_type == 'Concat' and attrs['axis'] == 1:
            frames, left = h*w, inp[0]
            for key in node.input[1:]:
                right, rh, rw = shapes[key]
                if (rh, rw) != (h, w) or inp[1:] != (h, w):
                    raise ValueError('concat plane geometry disagrees')
                total = left + right
                if channel_layout:
                    src = hwc('image_concat_hwc_f32',{'left':src,'right':names[key]},(total,h,w),
                              {'p':frames,'l':left,'r':right,'oc':total,
                               'nl':frames*left,'nr':frames*right,'no':frames*total},
                              P=frames,L=left,R=right,O=total)
                    left = total
                    continue
                call = {'concat_left_elements': left*frames, 'concat_left_stride': frames,
                             'concat_right_elements': right*frames, 'concat_right_stride': frames,
                             'concat_output_elements': total*frames, 'concat_output_stride': frames,
                             'concat_left_channels': left, 'concat_right_channels': right,
                             'concat_output_channels': total, 'concat_frames': frames}
                src = op('audio_concat_channels_checked', 'audio_concat_channels_checked_f32',
                         {'left': src, 'right': names[key]}, (total, h, w), call,
                         L=left, R=right, O=total, T=frames)
                left = total
            if left != c:
                raise ValueError('concat channel count disagrees')
            names[target] = src
        elif node.op_type == 'Sigmoid' and inp == out:
            names[target] = op('image_sigmoid_checked', 'image_sigmoid_f32', {'input': src}, out,
                               {'input_elements': n, 'output_elements': n, 'elements': n}, N=n)
        else:
            raise ValueError(f'unsupported detector operation {node.op_type}')
        if channel_layout:
            buffers[names[target]]['shape'] = [h*w,c]

    key = graph.output[0].name
    if channel_layout and shapes[key][0] != 1:
        raise ValueError('HWC detector host requires a single output plane')
    circuit = checked_circuit('ocria_detector', buffers, ops)
    return circuit, used_weights, declarations, names[key], shapes[key]


def save_replay(folder, arena, values, heatmap, heat):
    memory = json.loads((folder/'layout.json').read_text())['memory']
    offsets = {row['name']: row['abs_offset'] for row in memory['activations']['buffers']}
    start, size = memory['weights']['base_offset'], memory['weights']['size']
    weights = ctypes.string_at(ctypes.addressof(arena) + start, size)
    pixels = values.tobytes()
    (folder/'weights.bin').write_bytes(weights)
    (folder/'pixels.f32').write_bytes(pixels)
    spec = {'arena_bytes': len(arena), 'build_identity_sha256': sha((folder/'build-identity.json').read_bytes()),
            'weights': [start, len(weights), sha(weights)], 'pixels': [offsets['pixels'], len(pixels), sha(pixels)],
            'heatmap': [offsets[heatmap], heat.nbytes, sha(heat.tobytes())]}
    (folder/'native-replay.json').write_text(json.dumps(spec, indent=2) + '\n')


def replay_native(folder):
    from version.v8.scripts.checked_bundle_evidence_v8 import load_verified_checked_bundle

    os.environ['CK_NUM_THREADS'] = '1'
    spec = json.loads((folder/'native-replay.json').read_text())
    n = spec['arena_bytes']
    regions = [spec[key] for key in ('weights', 'pixels', 'heatmap')]
    if type(n) is not int or not 0 < n <= (1 << 30):
        raise ValueError('invalid replay arena')
    last_end = 0
    for start, count, _ in sorted(regions):
        if type(start) is not int or type(count) is not int or start < last_end or not 0 < count <= n - start:
            raise ValueError('invalid replay region')
        last_end = start + count
    payloads = []
    for key, filename in (('weights', 'weights.bin'), ('pixels', 'pixels.f32')):
        start, count, digest = spec[key]
        with (folder/filename).open('rb') as stream:
            payload = stream.read(count + 1)
        if len(payload) != count or sha(payload) != digest:
            raise ValueError(f'invalid replay payload: {key}')
        payloads.append((start, payload))
    lib = load_verified_checked_bundle(folder/'generated.so', folder/'build-identity.json',
                                       spec['build_identity_sha256'])
    raw = (ctypes.c_uint8 * (n + 63))()
    address = (ctypes.addressof(raw) + 63) & ~63
    for start, payload in payloads:
        ctypes.memmove(address + start, payload, len(payload))
    fn = lib.ck_ocria_detector
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    code = fn(address, n)
    start, count, digest = spec['heatmap']
    if code or sha(ctypes.string_at(address + start, count)) != digest:
        raise ValueError('native replay did not reproduce its heatmap')
    onnx_loaded = any(k == 'onnx' or k.startswith(('onnx.', 'onnxruntime')) for k in sys.modules)
    if onnx_loaded:
        raise ValueError('native replay unexpectedly loaded ONNX')
    return {'status': 'PASS', 'heatmap_sha256': digest, 'onnx_loaded': onnx_loaded}


def run(detector, image, output, repeats, oracle, *, threads=1, target_isa='portable'):
    import numpy as np
    from PIL import Image, ImageOps
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    os.environ['CK_NUM_THREADS'] = os.environ['CK_THREADPOOL_CAPACITY'] = str(threads)
    with Image.open(image) as source:
        if source.format not in ('PNG', 'JPEG') or source.width * source.height > 4_000_000:
            raise ValueError('expected a bounded PNG or JPEG image')
        rgb = ImageOps.exif_transpose(source).convert('RGB')
    scale = min(1, 768/max(rgb.size))
    width, height = [max(32, round(edge*scale/32)*32) for edge in rgb.size]
    values = np.ascontiguousarray((np.asarray(rgb.resize((width, height), Image.Resampling.BOX),
                                              dtype=np.float32)/127.5 - 1).transpose(2, 0, 1)[None])
    packed = detector.read_bytes()
    start = time.perf_counter()
    circuit, weights, declarations, heatmap, shape = import_detector(packed, height, width)
    fn, arena, view, _ = compile_checked_weight_graph(output, circuit, weights, declarations,
                                                     provider_warnings='report', c_standard='gnu11',
                                                     target_isa=target_isa)
    build_seconds = time.perf_counter() - start
    view('pixels')[:] = values.reshape(3, -1)

    def native():
        status = fn(arena, len(arena))
        if status:
            raise RuntimeError(f'generated detector failed: {status}')

    def time_runs(execute):
        execute()
        trials = []
        cpu0 = time.process_time()
        for _ in range(repeats):
            before = time.perf_counter()
            execute()
            trials.append((time.perf_counter() - before) * 1000)
        return statistics.median(trials), (time.process_time() - cpu0) * 1000 / sum(trials)

    candidate_ms, cke_cores = time_runs(native)
    heat = view(heatmap).reshape(1, *shape).copy()
    if not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1:
        raise ValueError('invalid generated detector heatmap')
    np.save(output/'heatmap.npy', heat)
    save_replay(output, arena, values, heatmap, heat)
    report = {'status': 'PASS', 'scope': 'generated detector only', 'oracle': 'NOT_TESTED',
              'heatmap_shape': list(heat.shape), 'geometry': [width, height],
              'build_load_seconds': build_seconds, 'cke_warm_median_ms': candidate_ms,
              'cke_cpu_core_equivalents': cke_cores,
              'arena_bytes': ctypes.sizeof(arena), 'weight_payload_bytes': sum(w.nbytes for w in weights.values()),
              'generated_c_bytes': (output/'generated.c').stat().st_size,
              'library_bytes': (output/'generated.so').stat().st_size,
              'weight_file_bytes': (output/'weights.bin').stat().st_size,
              'onnx_bytes': len(packed), 'threads': threads, 'cke_target': target_isa, 'repeats': repeats,
              'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
              'conv_width_simd_override': os.environ.get('CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD'),
              'detector_sha256': sha(packed), 'image_sha256': sha(image.read_bytes()),
              'prepared_pixels_sha256': sha(values.tobytes())}
    if oracle:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        start = time.perf_counter()
        session = ort.InferenceSession(packed, sess_options=opts, providers=['CPUExecutionProvider'])
        report['ort_load_seconds'] = time.perf_counter() - start
        evaluate = lambda: session.run(None, {'x': values})[0]
        report['ort_warm_median_ms'], report['ort_cpu_core_equivalents'] = time_runs(evaluate)
        expected = evaluate()
        mask_match = expected.shape == heat.shape and bool(np.array_equal(heat > .55, expected > .55))
        close = mask_match and bool(np.allclose(heat, expected, atol=TOLERANCE, rtol=TOLERANCE))
        report['oracle'] = 'PASS' if close else 'FAIL'
        report['detector_mask_exact'] = mask_match
        report['ort_version'] = ort.__version__
        report['ort_intra_op_spinning'] = False
        report['max_abs'] = float(np.max(np.abs(heat - expected))) if expected.shape == heat.shape else None
        report['status'] = report['oracle']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('detector', 'image', 'output'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--replay', type=Path, help='Replay saved preprocessed input, without ONNX or NumPy')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--target-isa', choices=('portable', 'avx2', 'avx2_fma'), default='portable')
    parser.add_argument('--oracle', action='store_true')
    args = parser.parse_args()
    if args.replay:
        if any((args.detector, args.image, args.output, args.oracle)):
            parser.error('--replay cannot be combined with build arguments')
        try:
            report = replay_native(args.replay)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
            report = {'status': 'FAIL', 'error': str(error)}
        print(json.dumps(report))
        return 0 if report['status'] == 'PASS' else 1
    if not all((args.detector, args.image, args.output)):
        parser.error('building requires --detector, --image, and --output')
    if not 1 <= args.repeats <= 100:
        parser.error('repeats must be between 1 and 100')
    if not 1 <= args.threads <= 64 or (hasattr(os, 'sched_getaffinity') and
                                      args.threads > len(os.sched_getaffinity(0))):
        parser.error('threads must fit the process CPU affinity and be at most 64')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        report = run(args.detector, args.image, args.output, args.repeats, args.oracle,
                     threads=args.threads, target_isa=args.target_isa)
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        report = {'status': 'FAIL', 'error': str(error)}
    (args.output/'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
