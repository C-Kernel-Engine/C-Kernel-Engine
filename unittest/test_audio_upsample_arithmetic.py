"""Standalone C arithmetic under strict and contraction-enabled compiler flags."""
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from tests.test_v8_audio_linear_upsample import oracle

ROOT = Path(__file__).resolve().parents[1]
PTR = ctypes.POINTER(ctypes.c_float)


class AudioArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.libs=[]; cls.functions=[]
        for opt, flags in (
            ('debug', ['-O0', '-ffp-contract=off']),
            ('optimized', ['-O3', '-ffp-contract=off']),
            ('native', ['-O3', '-march=native', '-ffp-contract=fast']),
        ):
            path=Path(cls.tmp.name)/(opt+'.so')
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-pedantic',
                *flags,'-shared','-fPIC',str(ROOT/'src/kernels/audio_upsample_linear_checked.c'),
                '-lm','-o',str(path)],check=True,capture_output=True)
            lib=ctypes.CDLL(str(path)); cls.libs.append(lib)
            fn=lib.audio_upsample_linear_frames_f32_checked
            fn.argtypes=[PTR,ctypes.c_size_t,PTR,*([ctypes.c_size_t]*4)]
            fn.restype=ctypes.c_int; cls.functions.append(fn)
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def call(self,fn,x,y,factor,ni=None,no=None,frames=None):
        return fn(x.ctypes.data_as(PTR),x.size if ni is None else ni,
            y.ctypes.data_as(PTR),y.size if no is None else no,
            len(x) if frames is None else frames,x.shape[1],factor)
    def test_shapes_and_padding(self):
        rng=np.random.default_rng(731)
        for frames,channels in ((1,1),(2,7),(3,64),(31,896)):
            x=rng.normal(size=(frames,channels)).astype('f4')
            for factor in (1,2,3,4,7):
                expected=oracle(x,factor)
                for fn in self.functions:
                    y=np.full(expected.size+13,-999.,np.float32)
                    self.assertEqual(self.call(fn,x,y,factor),0)
                    np.testing.assert_array_equal(y[:expected.size],expected.ravel())
                    self.assertTrue((y[expected.size:]==-999).all())
    def test_captured_publisher_values_and_wrong_mode_control(self):
        fixture=json.loads((ROOT/'tests/fixtures/ming3_flow/publisher_linear_upsample.json').read_text())
        x=np.array(fixture['input'],dtype='f4'); expected=np.array(fixture['expected'],dtype='f4')
        for fn in self.functions:
            y=np.zeros_like(expected)
            self.assertEqual(self.call(fn,x,y,fixture['factor']),0)
            np.testing.assert_array_equal(y,expected)
            self.assertFalse(np.array_equal(np.repeat(x,fixture['factor'],axis=0),expected))

    def test_rejection_and_recovery(self):
        x=np.arange(21,dtype='f4').reshape(3,7); y=np.full(84,-999.,np.float32)
        for fn in self.functions:
            for kwargs in ({'ni':20},{'no':83},{'frames':0},{'frames':2**63}):
                self.assertNotEqual(self.call(fn,x,y,4,**kwargs),0)
                self.assertTrue((y==-999).all())
            for factor in (0,65537):
                self.assertNotEqual(self.call(fn,x,y,factor),0)
                self.assertTrue((y==-999).all())
            for bad in (np.nan,np.inf,-np.inf):
                x[-1,-1]=bad
                self.assertNotEqual(self.call(fn,x,y,4),0)
                self.assertTrue((y==-999).all())
            x[-1,-1]=20
            before=x.copy()
            self.assertNotEqual(self.call(fn,x,x,1),0)
            np.testing.assert_array_equal(x,before)
            self.assertEqual(self.call(fn,x,y,4),0)
            np.testing.assert_array_equal(y,oracle(x,4).ravel()); y.fill(-999)
