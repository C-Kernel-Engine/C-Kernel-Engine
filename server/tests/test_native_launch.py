"""Native launcher policy, including checks against an actual HTTP process."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from server.tests.native_launch_policy import sites

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "version/v8/scripts/cks-v8-run"


class NativeLaunch(unittest.TestCase):
    def test_wrappers(self):
        for path, source in (
            ("scripts/demo", 'exec "$PY" "$ROOT/ck_serve_v8.py"'),
            ("Makefile", 'python -m server.main'),
            ("docker/Dockerfile", 'CMD ["uvicorn", "server.live:app"]'),
            ("server/native/launch.py", 'from server.live import create_app'),
            ("plugins/api.py", '@api.post("/v1/responses")'),
            ("worker.c", 'system("python3 -m http.server");'),
            ("demo.py", 'run(["ck_resident.py", "serve"])'),
        ):
            self.assertTrue(sites(path, source), path)
        self.assertFalse(sites("client.py", "urlopen(url)"))
        self.assertFalse(sites("worker.sh", 'exec ck-host-v8 --server "$dir"'))

    def test_build_executes_worker(self):
        from version.v8.scripts import ck_serve_runtime_v8 as runtime
        with patch.object(runtime, "_build_runtime", return_value=Path("/built")) as build, \
             patch.object(runtime, "_resolve_run_dir", return_value=Path("/built")), \
             patch.object(runtime.os, "execv", side_effect=SystemExit) as execute:
            with self.assertRaises(SystemExit):
                runtime.main(["--native-http", "local.gguf", "--port", "9876"])
            build.assert_called_once()
            host = ROOT / "build/ck-host-v8"
            execute.assert_called_once_with(host, [str(host), "--server", "/built", "--port", "9876"])

    def test_no_fallback(self):
        for flags in (["--runtime", "sigma"], ["--no-build"], ["--python-tokenizer"]):
            result = subprocess.run([RUN, "serve", "/missing", *flags], cwd=ROOT,
                                    capture_output=True, text=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Native serving requires", result.stderr)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires /proc")
    def test_real_launcher(self):
        from server.tests import test_native_responses as http
        fixture = http.NativeHTTP()
        self.addCleanup(fixture.doCleanups)
        fixture.start(False, launcher=RUN, PATH=os.environ["PATH"], PYTHON3=sys.executable,
                      CK_V8_PYTHON="/no/compiler/environment")
        pid = fixture.worker_pid
        self.assertTrue(Path(f"/proc/{pid}/exe").samefile(http.HOST))
        self.assertNotIn("libpython", Path(f"/proc/{pid}/maps").read_text())
        data = fixture.post(input="Hello", max_output_tokens=2)
        self.assertEqual(data["output"][0]["content"][0]["text"], "xx")
