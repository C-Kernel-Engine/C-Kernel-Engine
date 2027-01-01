"""Checked half-pixel interpolation: arithmetic, rejection, generated binding."""
import ctypes
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from version.v8.tts.build_ming3_flow_step_circuit import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph


def oracle(x, factor):
    out = np.empty((len(x)*factor, x.shape[1]), np.float32)
    for row in range(len(out)):
        pos = max(0., (row+.5)/factor-.5)
        left = int(pos); right = min(left+1,len(x)-1)
        w = np.float32(pos-left)
        out[row] = np.float32(1-w)*x[left] + w*x[right]
    return out

class LinearUpsampleTests(unittest.TestCase):
    def test_generated_binding(self):
        frames,channels,factor=3,7,4; n=frames*channels
        graph=build_circuit(n)
        graph['name']='linear_upsample_fixture'
        graph['activation_buffers']={'input':{'shape':[frames,channels]},'output':{'shape':[frames*factor,channels]}}
        graph['activation_bindings']={'input':'input','output':'output'}
        graph.pop('semantic_checkpoints')
        graph['block_types']['flow_step']['body']['ops']=[{'id':'upsample','op':'audio_upsample_linear_checked',
            'kernel':'audio_upsample_linear_frames_f32_checked','returns_status':True,
            'graph_slots':{'inputs':{'input':'external:input'},'outputs':{'output':'output'}},
            'params':{'T':frames,'C':channels,'factor':factor,'call_constants':{
                'linear_input_elements':n,'linear_output_elements':n*factor,
                'linear_frames':frames,'linear_channels':channels,'linear_factor':factor}}}]
        source={'config':{'model':graph['name'],'arch':graph['name'],'num_layers':1,'embed_dim':2,
            'num_heads':1,'num_kv_heads':1,'head_dim':2,'intermediate_size':2,
            'context_length':frames,'max_seq_len':frames,'vocab_size':1},'entries':[],
            'quant_summary':{},'template':graph}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'circuit.json';path.write_text(json.dumps(graph))
            layout,calls,library,loaded,fn=compile_native_graph(Path(d),source,path)
            size=layout['memory']['arena']['total_size']; raw=(ctypes.c_uint8*(size+63))()
            arena=(ctypes.c_uint8*size).from_buffer(raw,(-ctypes.addressof(raw))&63)
            buffers={b['name']:b for b in layout['memory']['activations']['buffers']}
            x=np.ndarray((frames,channels),np.float32,buffer=arena,offset=buffers['input']['abs_offset'])
            y=np.ndarray((frames*factor,channels),np.float32,buffer=arena,offset=buffers['output']['abs_offset'])
            x[:]=np.arange(n,dtype='f4').reshape(x.shape)/7
            self.assertEqual(fn(arena,size),0);np.testing.assert_array_equal(y,oracle(x,factor))
            x[-1,-1]=np.nan; before=y.copy()
            self.assertNotEqual(fn(arena,size),0);np.testing.assert_array_equal(y,before)

if __name__=='__main__': unittest.main()
