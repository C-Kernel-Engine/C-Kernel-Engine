"""Translate pinned OCRia Latin Q/DQ recognition to a checked CKE circuit."""

import math

from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit, checked_graph_builder, sha

LATIN_SHA256 = '7ac8f6815b4b127f244c14f86c51f65224c82e022c1ee71f867f2be955be4da4'
CHARSET_SHA256 = 'd386eea5691a4f3d9e40f48a3979cf859caf626c3ec43214c7911a713e1f4ed0'


def pack_pointwise(weight, w_scale, bias, b_scale, x_scale, x_zero, y_scale):
    import numpy as np

    outputs, channels = weight.shape
    padded = (outputs + 15)//16*16
    if channels % 4 or not np.array_equal(x_scale*w_scale, b_scale):
        return None
    corrected = bias.astype(np.int64) - int(x_zero)*weight.sum(axis=1, dtype=np.int64)
    if np.any(np.abs(corrected) + channels*255*128 > np.iinfo(np.int32).max):
        return None
    panel = np.pad(weight, ((0, padded-outputs), (0, 0))).reshape(-1, 16, channels//4, 4)
    return (np.ascontiguousarray(panel.transpose(0, 2, 1, 3).reshape(-1, channels, 16)),
            np.pad(corrected.astype(np.int32), (0, padded-outputs)).reshape(-1, 16),
            np.pad((x_scale*w_scale)/y_scale, (0, padded-outputs)).reshape(-1, 16))


def import_latin(packed, width, *, packed_pointwise=False, byte_activations=False):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    if sha(packed) != LATIN_SHA256:
        raise ValueError('not the pinned OCRia-nano 1.0.0 Latin recognizer')
    if type(width) is not int or not 32 <= width <= 1024 or width % 32:
        raise ValueError('Latin width must be a multiple of 32 between 32 and 1024')
    model = onnx.load_model_from_string(packed)
    for dim, size in zip(model.graph.input[0].type.tensor_type.shape.dim,
                         (1, 1, 32, width), strict=True):
        dim.dim_value = size
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    raw_shapes = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
                  for v in (*graph.input, *graph.value_info, *graph.output)}
    shapes = {k: (s[1], 1, s[2]) if len(s) == 3 else s[1:]
              for k, s in raw_shapes.items()
              if len(s) in (3, 4) and s[0] == 1 and min(s) > 0}
    stored = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    if byte_activations:
        from version.v8.scripts.ocria_byte_circuit_v8 import import_byte_circuit
        return import_byte_circuit(graph, shapes, stored)
    constants, folded, quant = {}, {}, {}
    buffers = {'pixels': {'shape': [1, 32 * width]}}
    names = {graph.input[0].name: 'external:pixels'}
    op, conv, ops, weights, declarations = checked_graph_builder(buffers)
    nodes = list(graph.node)
    consumers = {}
    for node in nodes:
        for value in node.input:
            consumers.setdefault(value, []).append(node)
    parameters, affine, requantized = {}, {}, set()
    dtypes = {'ids': 'i32'}

    def attributes(node):
        return {a.name: helper.get_attribute_value(a) for a in node.attribute}

    for node in nodes[:-5]:
        if node.domain:
            raise ValueError('unexpected ONNX domain')
        target, = node.output
        kind, attrs = node.op_type, attributes(node)
        if kind == 'Constant':
            constants[target] = numpy_helper.to_array(attrs['value'])
            continue
        original = node.input[0]
        if kind == 'QuantizeLinear':
            quant[target] = tuple(node.input)
            continue
        if kind == 'DequantizeLinear':
            scale, zp = (stored[k] for k in node.input[1:])
            if original in stored:
                values = stored[original]
                if (attrs.get('axis') != 0 or scale.dtype != np.float32 or
                        scale.shape != zp.shape or scale.shape != (values.shape[0],) or
                        values.dtype != zp.dtype or values.dtype not in (np.int8, np.int32)):
                    raise ValueError('unexpected stored per-channel quantization')
                channels = (-1,) + (1,) * (values.ndim - 1)
                folded[target] = ((values.astype(np.int64) - zp.reshape(channels)).astype(np.float32)
                                  * scale.reshape(channels))
                parameters[target] = (values, scale, zp)
                continue
            source, *qargs = quant[original]
            if (qargs != list(node.input[1:]) or scale.shape != () or
                    scale.dtype != np.float32 or zp.shape != () or zp.dtype != np.uint8 or
                    not np.isfinite(scale) or scale <= 0 or shapes[source] != shapes[target]):
                raise ValueError('unexpected activation quantization')
            affine[target] = (scale, zp, names[source])
            if source in requantized:
                names[target] = names[source]
                continue
            n = math.prod(shapes[target])
            names[target] = op('affine_qdq_u8_checked', 'affine_qdq_u8_f32', {'input': names[source]},
                               shapes[target], {'input_elements': n, 'output_elements': n,
                                               'elements': n, 'zero_point': int(zp)},
                               N=n, scale=float(scale))
            continue
        src, inp, out = names[original], shapes[original], shapes[target]
        if kind == 'Squeeze' and inp == out and inp[1] == 1 and constants[node.input[1]].tolist() == [2]:
            names[target] = src
            if original in affine:
                affine[target] = affine[original]
        elif kind == 'Add' and inp == out == shapes[node.input[1]]:
            n = math.prod(out)
            names[target] = op('add_rows_checked', 'add_rows_checked_f32',
                               {'left': src, 'right': names[node.input[1]]}, out,
                               {'left_elements': n, 'right_elements': n, 'output_elements': n, 'elements': n}, N=n)
        elif kind == 'Conv':
            kernel, bias = (folded[k] for k in node.input[1:])
            rank = kernel.ndim - 2
            pads, strides = attrs['pads'], attrs['strides']
            if (rank not in (1, 2) or attrs['dilations'] != [1] * rank or
                    pads[:rank] != pads[rank:] or list(kernel.shape[2:]) != attrs['kernel_shape']):
                raise ValueError('unsupported Latin convolution')
            py, px = ([0] * (2 - rank) + pads[:rank])
            sy, sx = ([1] * (2 - rank) + strides)
            followers = consumers.get(target, [])
            if (packed_pointwise and original in affine and kernel.shape[2:] == (1,)*rank
                    and attrs['group'] == 1 and (py, px, sy, sx) == (0, 0, 1, 1)
                    and inp[1:] == out[1:] and len(followers) == 1
                    and followers[0].op_type == 'QuantizeLinear'):
                qnode = followers[0]
                next_nodes = consumers.get(qnode.output[0], [])
                yscale, yzero = (stored[k] for k in qnode.input[1:])
                xscale, xzero, unpacked_source = affine[original]
                qw, ws, wz = parameters[node.input[1]]
                qb, bs, bz = parameters[node.input[2]]
                if (len(next_nodes) == 1 and next_nodes[0].op_type == 'DequantizeLinear'
                        and list(next_nodes[0].input[1:]) == list(qnode.input[1:])
                        and yscale.shape == () and yscale.dtype == np.float32
                        and np.isfinite(yscale) and yscale > 0
                        and yzero.shape == () and yzero.dtype == np.uint8
                        and qw.dtype == np.int8 and qb.dtype == np.int32 and not np.any(wz) and not np.any(bz)):
                    och, ich, positions = out[0], inp[0], math.prod(inp[1:])
                    values = pack_pointwise(qw.reshape(och, ich), ws, qb, bs, xscale, xzero, yscale)
                    if values is not None:
                        refs = {}
                        for role, value, dtype in zip(('weights','corrected_bias','scales'), values,
                                                     ('I8','I32','F32'), strict=True):
                            key = f'tensor_{len(weights)}'
                            refs[role] = key
                            weights[key] = value
                            declarations[key] = (list(value.shape), dtype)
                        name, work = f'v{len(ops)}', f'qwork{len(ops)}'
                        buffers[name] = {'shape': [och, positions]}
                        buffers[work] = {'shape': [positions, ich]}
                        dtypes[work] = 'u8'
                        blocks = values[0].shape[0]
                        ops.append({'id': name, 'op': 'affine_pointwise_u8_i8_checked',
                                    'kernel': 'affine_pointwise_u8_i8_f32', 'returns_status': True,
                                    'graph_slots': {'inputs': {'input': unpacked_source}, 'outputs': {
                                        'workspace': work, 'output': name}}, 'weight_refs': refs,
                                    'params': {'K': ich, 'O': och, 'P': positions, 'B': blocks,
                                               'input_scale': float(xscale), 'output_scale': float(yscale),
                                               'call_constants': {'input_elements': ich*positions,
                                                   'weight_bytes': blocks*ich*16, 'bias_elements': blocks*16,
                                                   'scale_elements': blocks*16, 'workspace_bytes': ich*positions,
                                                   'output_elements': och*positions, 'channels': ich,
                                                   'outputs': och, 'positions': positions, 'blocks': blocks,
                                                   'input_zero': int(xzero), 'output_zero': int(yzero)}}})
                        names[target] = name
                        requantized.add(target)
                        continue
            if rank == 1:
                kernel = kernel[:, :, None, :]
            names[target] = conv(src, inp, out, kernel, bias, sy, sx, py, px, attrs['group'])
        else:
            raise ValueError(f'unsupported Latin operation {kind}')

    maximum, argmax, lse, subtract, confidence = nodes[-5:]
    source = maximum.input[0]
    reducers = [maximum, argmax, lse]
    if ([n.op_type for n in nodes[-5:]] != ['ReduceMax', 'ArgMax', 'ReduceLogSumExp', 'Sub', 'Exp']
            or any(n.domain for n in nodes[-5:])
            or any(list(n.input) != [source] for n in reducers)
            or [attributes(n) for n in reducers] != [
                {'axes': [1], 'keepdims': 0}, {'axis': 1, 'keepdims': 0}, {'axes': [1], 'keepdims': 0}]
            or list(subtract.input) != [maximum.output[0], lse.output[0]]
            or list(confidence.input) != list(subtract.output)
            or [o.name for o in graph.output] != [argmax.output[0], confidence.output[0]]):
        raise ValueError('unsupported Latin CTC head')
    classes, height, steps = shapes[source]
    if height != 1 or any(raw_shapes[k] != (1, steps) for k in (argmax.output[0], confidence.output[0])):
        raise ValueError('invalid CTC head geometry')
    buffers.update({'ids': {'shape': [steps]}, 'confidence': {'shape': [steps]}})
    ops.append({'id': 'top1', 'op': 'ctc_top1_confidence_checked', 'kernel': 'ctc_top1_confidence_f32',
                'returns_status': True, 'graph_slots': {'inputs': {'input': names[source]},
                    'outputs': {'ids': 'ids', 'confidence': 'confidence'}},
                'params': {'C': classes, 'T': steps, 'call_constants': {
                    'input_elements': classes * steps, 'ids_elements': steps, 'confidence_elements': steps,
                    'classes': classes, 'steps': steps}}})
    if packed_pointwise and not requantized:
        raise ValueError('no eligible packed pointwise projection in pinned graph')
    if requantized:
        # If every consumer quantizes the raw input itself, there is no FP32
        # consumer left for the standalone Q/DQ result.
        live = {'ids', 'confidence'}
        kept = []
        for call in reversed(ops):
            slots = call['graph_slots']
            if (call['op'] == 'affine_qdq_u8_checked' and
                    not live.intersection(slots['outputs'].values())):
                del buffers[slots['outputs']['output']]
                continue
            kept.append(call)
            live.update(slots['inputs'].values())
        ops = list(reversed(kept))
    return (checked_circuit('ocria_latin', buffers, ops), weights, declarations, classes,
            {**LATIN_CONFIG, 'activation_buffer_dtypes': dtypes})


LATIN_CONFIG = {'model': 'ocria_latin', 'arch': 'ocria_latin', 'num_layers': 1,
                'embed_dim': 1, 'num_heads': 1, 'num_kv_heads': 1, 'head_dim': 1,
                'intermediate_size': 1, 'context_length': 1, 'max_seq_len': 1, 'vocab_size': 1,
                'activation_buffer_dtypes': {'ids': 'i32'}}
