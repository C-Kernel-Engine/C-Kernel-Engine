from pathlib import Path
import tempfile
import unittest

import numpy as np

from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit


class HWCDetectorTest(unittest.TestCase):
    def test_generated_spatial_relu_resize_concat(self):
        for ic, stride, px, alias in ((19, 1, 1, True), (1, 2, 0, True), (19, 1, 1, False)):
            with self.subTest(ic=ic, stride=stride, px=px, alias=alias):
                self.check_spatial_graph(ic, stride, px, alias)

    def check_spatial_graph(self, ic, stride, px, alias):
        h,w,c = 5,7,19
        oh, ow = (h-1)//stride + 1, (w+2*px-3)//stride + 1
        src = (np.arange(h*w*ic).reshape(h,w,ic)%17-8).astype(np.float32)*0.5
        weights = (np.arange(9*c).reshape(9,c)%7-3).astype(np.float32)
        weights[4,0] = weights[4,-1] = 2
        bias = np.arange(c,dtype=np.float32)-8
        p = oh*ow
        stored = {'weights':weights,'bias':bias}
        dec = {key: (list(value.shape),'F32') for key,value in stored.items()}
        dims = {'pixels':[h*w,ic],'conv':[p,c],'up':[4*p,c],'other':[4*p,c],'cat':[4*p,2*c],'out':[4*p,2*c]}
        if alias:
            del dims['other']
        ops = []

        def op(kernel, key, inputs, sizes, **extent):
            node = {'id':key,'op':kernel+'_checked','kernel':kernel,'returns_status':True,
                    'graph_slots':{'inputs':inputs,'outputs':{'output':key}},
                    'params':{**extent,'call_constants':sizes}}
            ops.append(node)
            return node

        conv = op('image_conv_hwc_f32','conv',{'input':'external:pixels'},
                  {'ih':h,'oh':oh,'iw':w,'ow':ow,'ic':ic,'oc':c,'kh':3,'kw':3,'sy':stride,'sx':stride,
                   'py':1,'px':px,'groups':ic,'relu':1,'ni':h*w*ic,'nw':9*c,'no':p*c},
                  IH=h,IW=w,IC=ic,OP=p,OC=c,WK=9)
        conv['weight_refs'] = {'weight':'weights','bias':'bias'}
        op('image_nearest2x_hwc_f32','up',{'input':'conv'},
           {'h':oh,'w':ow,'c':c,'ni':p*c,'no':4*p*c},H=oh,W=ow,C=c,OP=4*p)
        op('image_concat_hwc_f32','cat',{'left':'up','right':'up' if alias else 'external:other'},
           {'p':4*p,'l':c,'r':c,'oc':2*c,'nl':4*p*c,'nr':4*p*c,'no':8*p*c},P=4*p,L=c,R=c,O=2*c)
        n = 8*p*c
        add = op('add_rows_checked_f32','out',{'left':'cat','right':'cat'},
                 {'left_elements':n,'right_elements':n,'output_elements':n,'elements':n},N=n)
        add['op'] = 'add_rows_checked'
        circuit = checked_circuit('checked_image_hwc',{x:{'shape':s} for x,s in dims.items()},ops)
        padded = np.pad(src,((1,1),(px,px),(0,0)))
        expected = np.broadcast_to(bias,(oh,ow,c)).copy()
        for y in range(3):
            for x in range(3):
                expected += padded[y:y+oh*stride:stride,x:x+ow*stride:stride,:]*weights[y*3+x]
        expected = np.where(expected < 0,-np.float32(0),expected)
        up = expected.repeat(2,axis=0).repeat(2,axis=1)
        # Distinguish left/right wiring even when the convolution returns zeros.
        other = up.reshape(4*p,c) if alias else -np.arange(1,4*p*c+1,dtype=np.float32).reshape(4*p,c)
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
                view('pixels')[:] = src.reshape(h*w,ic)
                if not alias:
                    view('other')[:] = other
                self.assertEqual(fn(arena,len(arena)),0)
                np.testing.assert_array_equal(view('conv').view(np.uint32),expected.reshape(p,c).view(np.uint32))
                np.testing.assert_array_equal(view('up'), up.reshape(4*p,c))
                cat = np.concatenate((up.reshape(4*p,c),other),axis=1)
                np.testing.assert_array_equal(view('cat'), cat)
                final = cat*2
                np.testing.assert_array_equal(view('out').view(np.uint32),final.view(np.uint32))
                interior = stride*w + (1+stride-px)
                for channel in sorted({0,ic-1}):
                    for value in (np.inf,np.finfo(np.float32).max):
                        view('pixels')[interior,channel] = value
                        self.assertNotEqual(fn(arena,len(arena)),0)
                        np.testing.assert_array_equal(view('out').view(np.uint32),final.view(np.uint32))
                        view('pixels')[interior,channel] = src.reshape(h*w,ic)[interior,channel]


if __name__ == '__main__':
    unittest.main()
