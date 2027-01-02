"""Packaging tests run on the builder. The worker image has no test dependencies."""
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest

from server.native.stage_worker import dependencies, stage, stage_release

ROOT = Path(__file__).resolve().parents[2]


class NativeWorkerTests(unittest.TestCase):
    def test_loader_and_bundle_boundary(self):
        libs = dependencies("""
            linux-vdso.so.1 (0x1)
            libckernel_tokenizer.so => /tmp/build/libckernel_tokenizer.so (0x2)
            libc.so.6 => /usr/lib/libc.so.6 (0x3)
            /lib/ld-linux-aarch64.so.1 (0x4)
        """)
        self.assertEqual(libs, {Path("runtime/libc.so.6"): Path("/usr/lib/libc.so.6"),
                                Path("lib/ld-linux-aarch64.so.1"): Path("/lib/ld-linux-aarch64.so.1")})

    def test_invalid_dependency_fails_closed(self):
        for line in ["libfoo.so => not found", "/lib/../escape (0x2)",
                     "bad/name => /lib/bad (0x3)", "libc.so => /lib/a (0x1)\nlibc.so => /lib/b (0x2)"]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                dependencies("/lib64/ld-linux-x86-64.so.2 (0x1)\n" + line)
        with self.assertRaises(ValueError):
            dependencies("")

    @unittest.skipUnless(platform.system() == "Linux", "Linux ELF worker")
    def test_isolated_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "unrelated").write_text("private")
            host = work / "host"
            subprocess.run(["cc", "-x", "c", "-", "-o", host], input=b"int main(void){return 0;}", check=True)
            out = work / "worker"
            stage(host, out)
            self.assertEqual(host.read_bytes(), (out / "root/ck-host-v8").read_bytes())
            self.assertFalse(list(out.rglob("unrelated")))
            with self.assertRaises(FileExistsError):
                stage(host, out)

    @unittest.skipUnless(platform.system() == "Linux", "Linux ELF release")
    def test_python_linked_context_is_never_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            host = work / "host"
            subprocess.run(["cc", "-rdynamic", "-x", "c", "-", "-o", host],
                           input=b"void Py_Initialize(void){} int main(void){return 0;}", check=True)
            for control in (False, True):
                out = work / "output"
                with self.subTest(control=control), self.assertRaisesRegex(ValueError, "Python dependency"):
                    stage(host, out, control=control)
                self.assertFalse(out.exists())

    @unittest.skipUnless(platform.system() == "Linux", "Linux ELF release")
    def test_model_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            host = bundle / "ck-host-v8"
            adapter = bundle / "adapter"
            subprocess.run(["cc", "-x", "c", "-", "-o", host],
                           input=b"int main(void){return 0;}", check=True)
            adapter.write_bytes(host.read_bytes())
            (bundle / "weights.bump").write_bytes(b"private")
            (bundle / "SHA256SUMS").write_text("fixture")
            report = bundle / "ir_report.html"
            report.write_text("model-specific report")
            out = bundle / "deployment"
            with self.assertRaises(ValueError):
                stage_release(bundle / "weights.bump", adapter, bundle)
            with self.assertRaises(FileNotFoundError):
                stage_release(host, bundle / "missing", bundle)
            self.assertFalse(out.exists())
            model = bundle / "libmodel.so"
            alias = bundle / "ck-kernel-inference.so"
            alias.symlink_to("ck-host-v8")
            with self.assertRaisesRegex(ValueError, "linked worker asset"):
                stage_release(host, adapter, bundle)
            alias.unlink()
            alias.symlink_to(model.name)
            subprocess.run(["cc", "-shared", "-x", "c", "-", "-o", model],
                           input=b"void *PyInit_runtime(void){return 0;}", check=True)
            with self.assertRaisesRegex(ValueError, "Python dependency"):
                stage_release(host, adapter, bundle)
            self.assertFalse(out.exists())
            model.write_bytes(host.read_bytes())
            stage_release(host, adapter, bundle)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual((out / manifest["worker"]["report"]).read_bytes(), report.read_bytes())
            self.assertTrue(manifest["control"]["read_only"])
            self.assertEqual((out / manifest["control"]["executable"]).read_bytes(), adapter.read_bytes())
            self.assertFalse(list((out / "control").rglob("ir_report.html")))
            self.assertFalse(list(out.rglob("weights.bump")))
            subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=out, check=True)
            with self.assertRaises(FileExistsError):
                stage_release(host, adapter, bundle)

    @unittest.skipUnless(platform.machine() == "aarch64", "requires native AArch64 compiler")
    def test_arm_host_build_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            for march, dot in [("armv8-a", 0), ("armv8.2-a+dotprod", 1)]:
                exe = Path(tmp) / "features"
                subprocess.run(["cc", "-I", ROOT / "include", "-march=" + march, "-x", "c", "-", "-o", exe],
                               input=b'#include "ck_features.h"\nint main(void){ck_capability_t c=ck_get_capabilities();'
                                     b'return c.width!=128 || !c.has_fma || c.has_ai_accel!='
                                     + str(dot).encode() + b';}', check=True)
                subprocess.run([exe], check=True)
