from pathlib import Path
import tempfile
import unittest

import numpy as np

from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit


class HWCDetectorTest(unittest.TestCase):
    def test_generated_depthwise_relu_resize_concat(self):
        h,w,c = 3,7,19
        src = (np.arange(h*w*c).reshape(h,w,c)%17-8).astype(np.float32)*0.5
        weights = (np.arange(9*c).reshape(9,c)%7-3).astype(np.float32)*0.25
        weights[4,-1] = 0.75
        bias = np.arange(c,dtype=np.float32)-8
        p = h*w
        stored = {'weights':weights,'bias':bias}
        dec = {key: (list(value.shape),'F32') for key,value in stored.items()}
        dims = {'pixels':[p,c],'conv':[p,c],'up':[4*p,c],'cat':[4*p,2*c],'out':[4*p,2*c]}
        ops = []

        def op(kernel, key, inputs, sizes, **extent):
            node = {'id':key,'op':kernel+'_checked','kernel':kernel,'returns_status':True,
                    'graph_slots':{'inputs':inputs,'outputs':{'output':key}},
                    'params':{**extent,'call_constants':sizes}}
            ops.append(node)
            return node

        conv = op('image_conv_hwc_f32','conv',{'input':'external:pixels'},
                  {'ih':h,'oh':h,'iw':w,'ow':w,'ic':c,'oc':c,'kh':3,'kw':3,'sy':1,'sx':1,
                   'py':1,'px':1,'groups':c,'relu':1,'ni':p*c,'nw':9*c,'no':p*c},
                  IH=h,IW=w,IC=c,OP=p,OC=c,WK=9)
        conv['weight_refs'] = {'weight':'weights','bias':'bias'}
        op('image_nearest2x_hwc_f32','up',{'input':'conv'},
           {'h':h,'w':w,'c':c,'ni':p*c,'no':4*p*c},H=h,W=w,C=c,OP=4*p)
        op('image_concat_hwc_f32','cat',{'left':'up','right':'up'},
           {'p':4*p,'l':c,'r':c,'oc':2*c,'nl':4*p*c,'nr':4*p*c,'no':8*p*c},P=4*p,L=c,R=c,O=2*c)
        n = 8*p*c
        add = op('add_rows_checked_f32','out',{'left':'cat','right':'cat'},
                 {'left_elements':n,'right_elements':n,'output_elements':n,'elements':n},N=n)
        add['op'] = 'add_rows_checked'
        circuit = checked_circuit('checked_image_hwc',{x:{'shape':s} for x,s in dims.items()},ops)
        padded = np.pad(src,((1,1),(1,1),(0,0)))
        expected = np.broadcast_to(bias,(h,w,c)).copy()
        for y in range(3):
            for x in range(3):
                expected += padded[y:y+h,x:x+w,:]*weights[y*3+x]
        expected = np.where(expected < 0,-np.float32(0),expected)
        up = expected.repeat(2,axis=0).repeat(2,axis=1)
        targets = ['portable']
        for candidate in ('avx2_fma', 'avx512_vnni'):
            try:
                checked_target_flags(candidate)
            except ValueError:
                continue
            targets.append(candidate)
        for isa in targets:
            with self.subTest(isa=isa), tempfile.TemporaryDirectory() as temp:
                fn, arena, view, _ = compile_checked_weight_graph(Path(temp),circuit,stored,dec,
                    target_isa=isa,c_standard='gnu11')
                view('pixels')[:] = src.reshape(p,c)
                self.assertEqual(fn(arena,len(arena)),0)
                np.testing.assert_array_equal(view('conv').view(np.uint32),expected.reshape(p,c).view(np.uint32))
                final = np.concatenate((up,up),axis=2).reshape(4*p,2*c)*2
                np.testing.assert_array_equal(view('out').view(np.uint32),final.view(np.uint32))
                view('pixels')[-1,-1] = np.inf
                self.assertNotEqual(fn(arena,len(arena)),0)
                np.testing.assert_array_equal(view('out').view(np.uint32),final.view(np.uint32))
                view('pixels')[-1,-1] = np.finfo(np.float32).max
                self.assertNotEqual(fn(arena,len(arena)),0)
                np.testing.assert_array_equal(view('out').view(np.uint32),final.view(np.uint32))


if __name__ == '__main__':
    unittest.main()
