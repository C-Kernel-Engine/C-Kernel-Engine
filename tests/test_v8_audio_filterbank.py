"""Independent transform checks and generated speech against FFmpeg (test only)."""
import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = os.getenv("CK_TEST_FFMPEG") or shutil.which("ffmpeg")
AUDIO = ROOT / "version/v8/test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav"
F = ct.POINTER(ct.c_float)
N = ct.c_size_t


class Filterbank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        binary = Path(temp.name) / "filter.so"
        from version.v8.scripts import compile_worker_v8 as compiler
        profiles = json.loads((compiler.V8 / "contracts/worker_profiles.json").read_text())
        profile = next(p for p in profiles if "mp3_pcm16" in p.get("input_adapters", []))
        circuit = json.loads((compiler.V8 / "circuits" / (profile["circuit"] + ".json")).read_text())
        profile["serving"] = compiler.serving_contract(profile, circuit)
        compiler.bind_input_adapter(profile, "mp3_pcm16")
        kernels = profile["serving"]["frontend"]["compressed"]["kernels"]
        binding = Path(temp.name) / "dispatch.c"
        binding.write_text(compiler.mp3_binding(kernels))
        subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-std=c11", "-Wall", "-Werror",
                        "-Iinclude", binding, "src/kernels/audio_filterbank.c", "version/v8/src/ck_mp3_v8.c",
                        "-lm", "-o", binary], cwd=ROOT, check=True)
        cls.lib = ct.CDLL(str(binary))
        cls.lib.audio_filterbank_project_f32.argtypes = [F, N, F, N, F, N]
        cls.lib.audio_overlap_add_f32.argtypes = [F, F, F, N]
        cls.lib.ck_mp3_mono.argtypes = [ct.c_char_p, N, ct.c_uint, ct.c_uint, ct.POINTER(F),
                                        ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]

    def test_projection_and_overlap(self):
        rng = np.random.default_rng(123)
        for n in (6, 18, 32):
            x = (ct.c_float*n)(*rng.standard_normal(n))
            basis = (ct.c_float*(2*n*n))(*rng.standard_normal(2*n*n))
            y = (ct.c_float*(2*n))()
            project = self.lib.audio_filterbank_project_f32
            self.assertNotEqual(project(x, n, basis, len(basis)-1, y, 2*n), 0)
            self.assertEqual(project(x, n, basis, len(basis), y, 2*n), 0)
            for row in range(2*n):
                acc = 0.
                for col in range(n):
                    acc += x[col]*basis[row*n+col]
                self.assertEqual(y[row], ct.c_float(acc).value)
            z = (ct.c_float*n)()
            self.assertEqual(self.lib.audio_overlap_add_f32(x, y, z, n), 0)
            self.assertEqual(list(z), [ct.c_float(x[i]+y[i]).value for i in range(n)])

    def decode(self, clip, limit=448000):
        pcm, frames, rate = F(), ct.c_int(), ct.c_int()
        if self.lib.ck_mp3_mono(clip, len(clip), 16000, limit, ct.byref(pcm),
                                ct.byref(frames), ct.byref(rate)):
            return None
        try:
            return rate.value, np.ctypeslib.as_array(pcm, shape=(frames.value,)).copy()
        finally:
            ct.CDLL(None).free(pcm)

    def test_bounded_stream(self):
        frame = b"\xff\xfb\x90\x00" + bytes(413)
        bad = [b"", frame[:-1], frame + b"partial", b"ID3"+bytes(3)+b"\xff"*4,
               frame[:4]+b"\xff"+frame[5:], frame[:3]+b"\x50"+frame[4:],
               frame[:1]+b"\xfa"+frame[2:]]
        for clip in bad:
            self.assertIsNone(self.decode(clip))
        self.assertIsNone(self.decode(frame, limit=1))
        rate, samples = self.decode(frame*2)
        self.assertEqual((rate, len(samples)), (44100, 2304))
        self.assertFalse(samples.any())

    @unittest.skipUnless(FFMPEG, "install FFmpeg for the speech oracle")
    def test_speech(self):
        with tempfile.TemporaryDirectory() as td:
            mp3 = Path(td) / "recording.mp3"
            for hz in (16000, 22050, 24000, 32000, 44100, 48000):
                for channels in (1, 2):
                    for quality in (["-q:a", "3"], ["-b:a", "64k" if hz < 32000 else "128k"]):
                        with self.subTest(rate=hz, channels=channels, quality=quality):
                            stereo = ["-af", "pan=stereo|c0=c0|c1=0.35*c0"] if channels == 2 else []
                            subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", AUDIO,
                                            *stereo, "-ar", str(hz), "-ac", str(channels),
                                            "-c:a", "libmp3lame", *quality, mp3], check=True)
                            mix = ["-af", "pan=mono|c0=0.5*c0+0.5*c1"] if channels == 2 else []
                            raw = subprocess.check_output([FFMPEG, "-loglevel", "error", "-i",
                                                           mp3, *mix, "-f", "f32le", "-"])
                            clip = mp3.read_bytes()
                            self.assertIsNone(self.decode(clip[:-1]))
                            rate, actual = self.decode(clip)
                            expected = np.frombuffer(raw, "<f4")
                            self.assertEqual(rate, hz)
                            self.assertEqual(actual.shape, expected.shape)
                            error = actual.astype(float) - expected
                            self.assertLess(float(np.max(np.abs(error))), 2e-6)
                            self.assertLess(float(np.sqrt(np.mean(error**2))), 1e-7)
