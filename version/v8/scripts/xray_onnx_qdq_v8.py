"""Replay a checked affine U8 Q/DQ operation packet against ONNX Runtime."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

try:
    from .xray_operation_bundle_v8 import BundleError, load_bundle
except ImportError:
    from xray_operation_bundle_v8 import BundleError, load_bundle


def compare_packet(path):
    manifest, tensors = load_bundle(path)
    if (manifest['operation'], manifest['provider'], manifest['contract']) != (
            'affine_qdq_u8_checked', 'affine_qdq_u8_f32', 'affine_u8_per_tensor_nearest_even_fp32'):
        raise BundleError('unsupported ONNX Q/DQ operation contract')
    context = manifest['context']
    scale, zero_point = context.get('scale'), context.get('zero_point')
    if (type(scale) not in (int, float) or not 0 < scale <= float(np.finfo(np.float32).max)/255
            or type(zero_point) is not int or not 0 <= zero_point <= 255):
        raise BundleError('invalid Q/DQ affine parameters')
    scale_f32 = np.float32(scale)
    if not math.isfinite(scale_f32) or scale_f32 <= 0:
        raise BundleError('scale is not positive FP32')
    if set(tensors) != {'input', 'output'}:
        raise BundleError('Q/DQ requires observed input and output')
    values, observed = tensors['input'], tensors['output']
    if (values.dtype != np.float32 or observed.dtype != np.float32 or values.shape != observed.shape
            or manifest['tensors']['input']['axes'] != manifest['tensors']['output']['axes']):
        raise BundleError('Q/DQ input and output layouts disagree')

    import onnx
    from onnx import TensorProto, helper
    import onnxruntime as ort

    graph = helper.make_graph([
        helper.make_node('QuantizeLinear', ['x', 'scale', 'zp'], ['q']),
        helper.make_node('DequantizeLinear', ['q', 'scale', 'zp'], ['y']),
    ], 'affine_u8_qdq_replay', [
        helper.make_tensor_value_info('x', TensorProto.FLOAT, list(values.shape)),
    ], [
        helper.make_tensor_value_info('y', TensorProto.FLOAT, list(values.shape)),
    ], initializer=[
        helper.make_tensor('scale', TensorProto.FLOAT, [], [float(scale_f32)]),
        helper.make_tensor('zp', TensorProto.UINT8, [], [zero_point]),
    ])
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid('', 13)])
    raw = model.SerializeToString()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(raw, sess_options=options, providers=['CPUExecutionProvider'])
    actual, = session.run(['y'], {'x': values})
    different = np.flatnonzero(actual.view(np.uint32) != observed.view(np.uint32))
    error = np.abs(actual.astype(np.float64) - observed)
    first = None
    if different.size:
        index = np.unravel_index(different[0], values.shape)
        first = {'index': list(map(int, index)), 'input': float(values[index]),
                 'native': float(observed[index]), 'oracle': float(actual[index])}
    return {'status': 'PASS' if not different.size else 'FAIL',
            'scope': 'identical-input operation comparison; not connected or replay-fidelity evidence',
            'oracle': {'backend': 'onnxruntime', 'version': ort.__version__, 'provider': 'CPUExecutionProvider',
                       'opset': 13, 'graph_optimizations': False, 'model_sha256': hashlib.sha256(raw).hexdigest()},
            'runtime_sha256': manifest['runtime']['sha256'],
            'mismatched_elements': int(different.size), 'max_abs': float(error.max()), 'first_mismatch': first}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet', type=Path)
    result = compare_packet(parser.parse_args().packet)
    print(json.dumps(result, indent=2))
    return int(result['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
