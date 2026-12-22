"""Build the pinned Latin recognizer with position-major byte graph edges."""

import math

from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit


def horizontal_crop_guard(packed):
    """Trace the rightmost input dependency of each output position."""
    import onnx
    from onnx import helper
    from version.v8.scripts.ocria_generated_latin_v8 import LATIN_SHA256, sha

    if sha(packed) != LATIN_SHA256:
        raise ValueError('crop guard requires the pinned Latin graph')
    graph = onnx.load_model_from_string(packed).graph
    reach = {graph.input[0].name: (1, 0)}
    for node in graph.node:
        if not node.input or node.input[0] not in reach:
            continue
        step, right = reach[node.input[0]]
        if node.op_type == 'Conv':
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            rank = len(attrs['kernel_shape'])
            if attrs['dilations'] != [1]*rank or attrs['pads'] != [
                    k//2 for k in attrs['kernel_shape']]*2 or any(k % 2 == 0 for k in attrs['kernel_shape']):
                raise ValueError('crop guard requires centered odd-kernel convolutions')
            right += step*(attrs['kernel_shape'][-1]//2)
            step *= attrs['strides'][-1]
        elif node.op_type in ('Add', 'Sub'):
            other_step, other_right = reach[node.input[1]]
            if other_step != step:
                raise ValueError('crop guard requires aligned local branches')
            right = max(right, other_right)
        elif node.op_type in ('ReduceMax','ReduceLogSumExp','ArgMax'):
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if attrs.get('axis', attrs.get('axes', [None])[0]) != 1:
                raise ValueError('crop guard cannot cross a width reduction')
        elif node.op_type not in ('QuantizeLinear','DequantizeLinear','Squeeze','Exp'):
            raise ValueError('unexpected operation in crop guard')
        reach[node.output[0]] = step, right
    guards = {reach[o.name] for o in graph.output}
    if len(guards) != 1:
        raise ValueError('crop guard disagrees across recognizer outputs')
    return guards.pop()


def import_byte_circuit(graph, shapes, stored):
    import numpy as np
    from onnx import helper, numpy_helper
    from version.v8.scripts.ocria_generated_latin_v8 import LATIN_CONFIG, pack_pointwise

    nodes = list(graph.node)
    consumers = {}
    for node in nodes:
        for edge in node.input:
            consumers.setdefault(edge, []).append(node)
    model_input = graph.input[0].name
    if shapes[model_input][0] != 1:
        raise ValueError('byte ingress requires one image channel')
    buffers = {'pixels': {'shape': [1, math.prod(shapes[model_input])]}}
    dtypes = {'ids': 'i32'}
    weights, formats, ops, named, quant, stored_dq, constants = {}, {}, [], {}, {}, {}, {}

    def affine(scale_key, zero_key):
        scale, zero = stored[scale_key], stored[zero_key]
        if (scale.shape != () or scale.dtype != np.float32 or not np.isfinite(scale)
                or scale <= 0 or zero.shape != () or zero.dtype != np.uint8):
            raise ValueError('unsupported byte edge quantization')
        return scale, int(zero)

    def weight(array, dtype):
        key = f'w{len(weights)}'
        weights[key] = np.ascontiguousarray(array)
        formats[key] = (list(array.shape), dtype)
        return key

    def call(kernel, inputs, shape, dtype, sizes, dims, refs=None):
        key = f'b{len(ops)}'
        buffers[key] = {'shape': list(shape)}
        if dtype != 'fp32':
            dtypes[key] = dtype
        item = {'id': key, 'op': f'{kernel}_checked', 'kernel': kernel,
                'returns_status': True, 'graph_slots': {'inputs': inputs, 'outputs': {'output': key}},
                'params': {**dims, 'call_constants': sizes}}
        if refs:
            item['weight_refs'] = refs
        ops.append(item)
        return key

    def output_quant(edge):
        followers = consumers[edge]
        if len(followers) != 1 or followers[0].op_type != 'QuantizeLinear':
            raise ValueError('byte operator output must go directly to QuantizeLinear')
        node = followers[0]
        return node.output[0], affine(*node.input[1:])

    for node in nodes[:-5]:
        kind, attrs = node.op_type, {a.name: helper.get_attribute_value(a) for a in node.attribute}
        target, = node.output
        if node.domain:
            raise ValueError('unsupported byte node domain')
        if kind == 'Constant':
            constants[target] = numpy_helper.to_array(attrs['value'])
            continue
        origin = node.input[0]
        if kind == 'QuantizeLinear':
            scale, zero = affine(*node.input[1:])
            if origin == model_input:
                n = math.prod(shapes[origin])
                quant[target] = (call('affine_quantize_f32_u8', {'input': 'external:pixels'},
                    (n, 1), 'u8', {'n': n, 'zero': zero}, {'N': n, 'scale': float(scale)}), scale, zero)
            elif origin in named and named[origin][1:] == (scale, zero):
                quant[target] = named[origin]
            if target not in quant:
                raise ValueError('unexpected standalone quantization in byte region')
            if quant[target][1:] != (scale, zero):
                raise ValueError('byte producer quantization disagrees with its consumer')
            continue
        if kind == 'DequantizeLinear':
            if origin in stored:
                scale, zero = (stored[k] for k in node.input[1:])
                data = stored[origin]
                if (attrs.get('axis') != 0 or scale.dtype != np.float32 or zero.dtype != data.dtype
                        or scale.shape != (data.shape[0],) or zero.shape != scale.shape
                        or np.any(zero) or not np.isfinite(scale).all() or np.any(scale <= 0)):
                    raise ValueError('unsupported stored byte circuit parameters')
                stored_dq[target] = data, scale
            else:
                value = quant[origin]
                if value[1:] != affine(*node.input[1:]):
                    raise ValueError('byte edge dequantization disagrees')
                named[target] = value
            continue
        src, xs, xz = named[origin]
        if kind == 'Squeeze':
            if shapes[origin] != shapes[target] or shapes[origin][1] != 1 or constants[node.input[1]].tolist() != [2]:
                raise ValueError('unsupported byte squeeze')
            named[target] = named[origin]
            continue
        qedge, (ys, yz) = output_quant(target)
        oc, oh, ow = shapes[target]
        if kind == 'Add':
            right, rs, rz = named[node.input[1]]
            if shapes[origin] != shapes[target] or shapes[node.input[1]] != shapes[target]:
                raise ValueError('broadcasting is not supported in byte add')
            n = oh*ow*oc
            result = call('affine_add_u8', {'left': src, 'right': right}, (oh*ow,oc), 'u8',
                {'n': n, 'left_zero': xz, 'right_zero': rz, 'output_zero': yz},
                {'N': n, 'left_ratio': float(xs/ys), 'right_ratio': float(rs/ys)})
        elif kind == 'Conv':
            qw, ws = stored_dq[node.input[1]]
            qb, bs = stored_dq[node.input[2]]
            rank = qw.ndim - 2
            pads, strides = attrs['pads'], attrs['strides']
            ic, ih, iw = shapes[origin]
            if (rank not in (1, 2) or attrs['dilations'] != [1]*rank or pads[:rank] != pads[rank:]
                    or list(qw.shape[2:]) != attrs['kernel_shape'] or qw.dtype != np.int8
                    or qb.dtype != np.int32 or qb.shape != (oc,) or not np.array_equal(xs*ws, bs)):
                raise ValueError('unsupported byte convolution weights or geometry')
            py, px = [0]*(2-rank) + pads[:rank]
            sy, sx = [1]*(2-rank) + strides
            kh, kw = [1]*(2-rank) + list(qw.shape[2:])
            common = {'input': src}
            out = (oh*ow, oc)
            if (kh,kw,sy,sx,py,px,attrs['group']) == (1,1,1,1,0,0,1) and (ih,iw) == (oh,ow):
                packed = pack_pointwise(qw.reshape(oc,ic), ws, qb, bs, xs, xz, ys)
                if packed is None:
                    raise ValueError('invalid packed byte pointwise parameters')
                panel, bias, ratios = packed
                blocks = panel.shape[0]
                result = call('affine_pointwise_u8_i8_u8',common,out,'u8',
                    {'input_bytes': ih*iw*ic,'weight_bytes': panel.nbytes,'bias_elements': bias.size,
                     'scale_elements': ratios.size,'output_bytes': oh*ow*oc,'channels': ic,
                     'outputs': oc,'positions': oh*ow,'blocks': blocks,'output_zero': yz},
                    {'K': ic,'O': oc,'P': oh*ow,'B': blocks},
                    {'weights': weight(panel,'I8'),'bias': weight(bias,'I32'),'scales': weight(ratios,'F32')})
            else:
                if (qw.shape[1] != 1 or qw.shape[0] != oc or not
                        ((ic == 1 and attrs['group'] == 1) or (ic == oc == attrs['group']))):
                    raise ValueError('byte spatial convolution supports single input or depthwise geometry')
                taps = qw.reshape(oc,kh,kw).transpose(1,2,0)
                result = call('affine_spatial_u8_i8_u8',common,out,'u8',
                    {'iw': iw,'ih': ih,'ic': ic,'ow': ow,'oh': oh,'oc': oc,'kh': kh,'kw': kw,
                     'sy': sy,'sx': sx,'py': py,'px': px,'input_zero': xz,'output_zero': yz,
                     'ni': ih*iw*ic,'nw': kh*kw*oc,'ny': oh*ow*oc},
                    {'IW': iw,'IH': ih,'IC': ic,'OW': ow,'OH': oh,'OC': oc,'KH': kh,'KW': kw},
                    {'weights': weight(taps,'I8'),'bias': weight(qb,'I32'),'scales': weight(xs*ws/ys,'F32')})
        else:
            raise ValueError(f'unsupported byte circuit operation: {kind}')
        quant[qedge] = result, ys, yz

    maximum, argmax, lse, sub, exp = nodes[-5:]
    source = maximum.input[0]
    if ([n.op_type for n in nodes[-5:]] != ['ReduceMax','ArgMax','ReduceLogSumExp','Sub','Exp']
            or [list(n.input) for n in (argmax,lse)] != [[source],[source]]
            or list(sub.input) != [maximum.output[0],lse.output[0]] or list(exp.input) != list(sub.output)
            or [o.name for o in graph.output] != [argmax.output[0],exp.output[0]]):
        raise ValueError('unexpected byte recognizer output head')
    classes, height, steps = shapes[source]
    if height != 1:
        raise ValueError('invalid byte output extent')
    src, scale, zero = named[source]
    logits = call('affine_dequantize_pc_u8_f32',{'input': src},(classes,steps),'fp32',
        {'n': classes*steps,'positions': steps,'channels': classes,'zero': zero},
        {'C': classes,'P': steps,'scale': float(scale)})
    buffers.update({'ids': {'shape': [steps]},'confidence': {'shape': [steps]}})
    ops.append({'id': 'top1','op': 'ctc_top1_confidence_checked','kernel': 'ctc_top1_confidence_f32',
                'returns_status': True,'graph_slots': {'inputs': {'input': logits},
                    'outputs': {'ids': 'ids','confidence': 'confidence'}},
                'params': {'C': classes,'T': steps,'call_constants': {
                    'input_elements': classes*steps,'ids_elements': steps,'confidence_elements': steps,
                    'classes': classes,'steps': steps}}})
    circuit = checked_circuit('ocria_latin', buffers, ops)
    circuit['required_numerical_contracts'] = byte_reduction_contracts()
    return (circuit, weights, formats, classes,
            {**LATIN_CONFIG, 'activation_buffer_dtypes': dtypes})


def byte_reduction_contracts():
    """Declare the two integer reductions shared by the recognizer and its fixture."""
    return {
        f'byte.{kind}': {'op': f'affine_{kind}_u8_i8_u8_checked',
                         'operation_interface': f'affine_{kind}_u8_i8_u8_checked.v1',
                         'template_ops': [f'affine_{kind}_u8_i8_u8_checked'],
                         'checkpoint': {'id': f'byte.{kind}.output',
                                        'producer': f'affine_{kind}_u8_i8_u8_checked',
                                        'logical_layout': 'positions_channels',
                                        'axis_names': ['position', 'channel']},
                         'phases': {'prefill': {
                             'contract_id': f'affine_{kind}_u8_i8_int32_requant_nearest_even',
                             'validation': 'validated',
                             'evidence': 'tests/test_v8_ocria_byte_activations.py'}}}
        for kind in ('pointwise', 'spatial')
    }
