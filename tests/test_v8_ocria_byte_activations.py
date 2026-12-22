import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.ocria_byte_circuit_v8 import byte_reduction_contracts
from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit
from version.v8.scripts.ocria_generated_latin_v8 import LATIN_CONFIG, pack_pointwise


class ByteActivationsTest(unittest.TestCase):
    def test_generated_byte_graph_and_planned_sizes(self):
        for alias in (False, True):
            with self.subTest(alias=alias):
                self.check_byte_graph(alias)

    def check_byte_graph(self, alias):
        p, k, o = 19, 4, 17
        shapes = {'pixels': [1,p], 'quant': [p,1], 'spatial': [p,k], 'dot': [p,o],
                  'offset': [p,o], 'add': [p,o], 'result': [o,p]}
        if alias:
            del shapes['offset']
        ops = []

        def call(output, kernel, inputs, sizes, dims, weights=None):
            op = {'id': output, 'op': kernel+'_checked', 'kernel': kernel, 'returns_status': True,
                  'graph_slots': {'inputs': inputs, 'outputs': {'output': output}},
                  'params': {**dims, 'call_constants': sizes}}
            if weights:
                op['weight_refs'] = weights
            ops.append(op)

        taps = np.array([[[1,0,1,1],[1,1,0,-1],[0,1,1,0]]],dtype=np.int8)
        sbias = np.array([0,1,2,-1],dtype=np.int32)
        matrix = (np.arange(o*k).reshape(o,k)%9-4).astype(np.int8)
        ratio = np.ones(o,dtype=np.float32)
        panel, bias, scales = pack_pointwise(matrix,ratio,np.arange(o,dtype=np.int32),
                                              ratio,np.float32(1),128,np.float32(1))
        stored = {'taps': taps,'sbias': sbias,'sratio': np.ones(k,np.float32),
                  'panel': panel,'bias': bias,'ratio': scales}
        declarations = {name: (list(v.shape), {np.dtype('int8'): 'I8', np.dtype('int32'): 'I32',
                         np.dtype('float32'): 'F32'}[v.dtype]) for name,v in stored.items()}
        call('quant','affine_quantize_f32_u8',{'input': 'external:pixels'},
             {'n': p,'zero': 128},{'N': p,'scale': 1.0})
        call('spatial','affine_spatial_u8_i8_u8',{'input': 'quant'},
             {'iw': p,'ih': 1,'ic': 1,'ow': p,'oh': 1,'oc': k,'kh': 1,'kw': 3,
              'sy': 1,'sx': 1,'py': 0,'px': 1,'input_zero': 128,'output_zero': 128,
              'ni': p,'nw': 3*k,'ny': p*k},
             {'IW': p,'IH': 1,'IC': 1,'OW': p,'OH': 1,'OC': k,'KH': 1,'KW': 3},
             {'weights': 'taps','bias': 'sbias','scales': 'sratio'})
        call('dot','affine_pointwise_u8_i8_u8',{'input': 'spatial'},
             {'input_bytes': p*k,'weight_bytes': panel.nbytes,'bias_elements': bias.size,
              'scale_elements': scales.size,'output_bytes': p*o,'channels': k,'outputs': o,
              'positions': p,'blocks': 2,'output_zero': 128},
             {'K': k,'O': o,'P': p,'B': 2},{'weights': 'panel','bias': 'bias','scales': 'ratio'})
        call('add','affine_add_u8',{'left': 'dot','right': 'dot' if alias else 'external:offset'},
             {'n': p*o,'left_zero': 128,'right_zero': 128,'output_zero': 128},
             {'N': p*o,'left_ratio': 0.5,'right_ratio': 0.25})
        call('result','affine_dequantize_pc_u8_f32',{'input': 'add'},
             {'n': p*o,'positions': p,'channels': o,'zero': 128},
             {'C': o,'P': p,'scale': 0.25})
        graph = checked_circuit('byte_fixture',{k: {'shape': v} for k,v in shapes.items()},ops)
        graph['required_numerical_contracts'] = byte_reduction_contracts()
        config = {**LATIN_CONFIG,'activation_buffer_dtypes': {
            k: 'u8' for k in ('quant','spatial','dot','offset','add') if k in shapes}}
        targets = ['portable']
        for candidate in ('avx_vnni', 'avx512_vnni'):
            try:
                checked_target_flags(candidate)
            except ValueError:
                continue
            targets.append(candidate)
        inputs = (np.arange(p,dtype=np.float32)-9)*0.5
        qx = np.rint(inputs).astype(np.int64)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(qx,1),3)
        spatial = np.clip(windows @ taps[0].astype(np.int64) + sbias + 128,0,255)
        dot = np.clip((spatial-128) @ matrix.astype(np.int64).T + np.arange(o) + 128,0,255)
        # Unequal operands expose swapped inputs and incorrect per-input ratios.
        offset = dot if alias else (np.arange(p*o).reshape(p,o)*17) % 256
        add = np.clip(np.rint((dot-128)*0.5 + (offset-128)*0.25)+128,0,255)
        for target in targets:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                fn, arena, view, _ = compile_checked_weight_graph(folder,graph,stored,declarations,
                    source_config=config,c_standard='gnu11',target_isa=target)
                view('pixels')[:] = inputs
                if not alias:
                    view('offset',np.uint8)[:] = offset
                self.assertEqual(fn(arena,len(arena)),0)
                for name, expected in (('quant',(qx+128)[:,None]),('spatial',spatial),('dot',dot),('add',add)):
                    np.testing.assert_array_equal(view(name,np.uint8),expected)
                np.testing.assert_array_equal(view('result'),(add.T-128)*0.25)
                regions = json.loads((folder/'layout.json').read_text())['memory']['activations']['buffers']
                by_name = {b['name']: b for b in regions}
                for name in config['activation_buffer_dtypes']:
                    self.assertEqual(by_name[name]['dtype'],'u8')
                    self.assertEqual(by_name[name]['size'],int(np.prod(shapes[name])))
                original = view('result').copy()
                view('pixels')[0,-1] = np.nan
                self.assertNotEqual(fn(arena,len(arena)),0)
                np.testing.assert_array_equal(view('result'),original)


if __name__ == '__main__':
    unittest.main()
