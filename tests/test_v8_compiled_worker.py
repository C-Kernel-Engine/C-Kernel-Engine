"""Exercise real native bindings in CI and relocated speech releases when provisioned."""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from version.v8.scripts import compile_worker_v8 as compiler
from version.v8.scripts.compile_worker_v8 import ROOT, V8, header, resolve, sha


ENV = {"PATH": "/nonexistent", "CK_NUM_THREADS": "4", "OMP_NUM_THREADS": "4"}


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.worker = self.root / "worker"

    def invoke(self, *args, lines="", expected=0):
        proc = subprocess.run([self.worker, *args], cwd=self.root.parent, env=ENV, input=lines,
                              text=True, capture_output=True, timeout=120)
        self.assertEqual(proc.returncode, expected, proc.stderr)
        return proc.stdout

    def test_binding(self):
        asset = self.root / "weights"
        asset.write_bytes(b"original")
        profile = json.loads((V8 / "contracts/worker_profiles.json").read_text())[0]
        profile["serving"] = json.loads((V8 / "circuits" / (profile["circuit"] + ".json"))
                                        .read_text())["contract"]["serving"]
        manifest = json.dumps({"commands": [["--repl"], ["--audio", "*"], ["--server", "--port", "*"]]})
        (self.root / "binding.h").write_text(header(profile, manifest, {"weights": sha(asset)}))
        # Link only the selected provider. A dependency on CLI main or an unrelated
        # model adapter must break this build, even without installed checkpoints.
        stub = self.root / "stub.c"
        stub.write_text('''#include "ck_worker_v8.h"
#include <stdio.h>
int ck_worker_audio_pair(const CKWorkerPlanV8 *plan, const char *root, int port, int argc, char **argv) {
    printf("%d %s %s %d", argc, plan->route.path, root, port);
    return argv[argc] != NULL;
}
''')
        subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", self.root,
                        "-I", V8 / "src", V8 / "src/ck_worker_v8.c", stub, "-lcrypto",
                        "-o", self.worker], check=True)
        self.assertEqual(self.invoke("--capabilities").strip(), manifest)
        route = f"/v1/audio/transcriptions {self.root}/runtime"
        self.assertEqual(self.invoke("--repl"), f"1 {route} 0")
        self.assertEqual(self.invoke("--audio", "clip.wav"), f"2 {route} 0")
        self.assertEqual(self.invoke("--server", "--port", "4567"), f"3 {route} 4567")
        for args in [(), ("--asr", "/other"), ("--audio",), ("--repl", "--server"),
                     ("--server", "--port", "0"), ("--server", "--port", "99999")]:
            self.invoke(*args, expected=2)
        asset.write_bytes(b"modified")
        self.invoke("--repl", expected=1)
        asset.unlink()
        self.invoke("--verify", expected=1)

    def test_contract_rejection(self):
        for profile in json.loads((V8 / "contracts/worker_profiles.json").read_text()):
            circuit = json.loads((V8 / "circuits" / (profile["circuit"] + ".json")).read_text())
            service = circuit["contract"]["serving"]
            for invalid in ({"provider": "other"}, {"post": "/../api"}, {"max_bytes": True},
                            {"media": "text/plain"}, {"max_bytes": 2**40}, {"extra": 1},
                            {"alias": service["post"]}, {"max_frames": 9999999}):
                with self.subTest(invalid=invalid), patch.dict(service, invalid), self.assertRaises(ValueError):
                    compiler.serving_contract(profile, circuit)
            with patch.dict(profile["files"], {"missing": "../escape"}), self.assertRaises(ValueError):
                compiler.serving_contract(profile, circuit)

    @unittest.skipUnless((ROOT / "build/ck-host-v8").exists(), "make ck-host-v8 first")
    def test_circuit_controls_live_route(self):
        # Change only the fixture's contract. The real transport must obey it.
        profile = next(p for p in json.loads((V8 / "contracts/worker_profiles.json").read_text())
                       if p["provider"] == "lexicon")
        circuit = json.loads((V8 / "circuits" / (profile["circuit"] + ".json")).read_text())
        service = circuit["contract"]["serving"]
        original = service["post"]
        service.update(post="/fixture/speech", max_bytes=32, max_text_bytes=12)
        for folder in ("circuits", "contracts"):
            (self.root / folder).mkdir()
        (self.root / "contracts/worker_profiles.json").write_text(json.dumps([profile]))
        (self.root / "circuits" / (profile["circuit"] + ".json")).write_text(json.dumps(circuit))
        package = self.root / "package"
        for path in profile["assets"]:
            asset = package / path
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.write_bytes(b"fixture")
        # Echo a fixed WAV through the provider ABI. No inference claim.
        wav = (V8 / "test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav").read_bytes()
        (package / profile["files"]["lexicon"]).write_bytes(wav)
        stub = self.root / "frontend.c"
        stub.write_text('''#include <stdio.h>
int main(int argc, char **argv) {
    if (argc != 6) return 1;
    FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
    if (!in || !out) return 1;
    int c;
    while ((c = getc(in)) != EOF) putc(c, out);
    return fclose(out) || fclose(in);
}
''')
        subprocess.run(["cc", stub, "-o", package / profile["files"]["frontend"]], check=True)
        for path, fields in profile["match"].items():
            for name, field in profile["identities"].items():
                folder, key = field.split(".")
                if folder == Path(path).parent.name:
                    fields[key] = sha(package / name)
            (package / path).write_text(json.dumps(fields))
        release = self.root / "release"
        with patch.object(compiler, "V8", self.root):
            compiler.compile_worker(package, release, ROOT / "build/ck-host-v8", False)
        self.worker = release / "worker"
        self.assertEqual(json.loads(self.invoke("--capabilities"))["http"]["post"], service["post"])
        body = b'{"input":"hello"}'
        self.assertEqual(self.request(service["post"], body, service["media"]), wav)
        for path, payload, status in [(original, body, 404), (service["post"], b"x"*33, 413),
                                      (service["post"], b'{"input":"1234567890123"}', 400)]:
            with self.assertRaises(HTTPError) as error:
                self.request(path, payload, service["media"])
            self.assertEqual(error.exception.code, status)
            error.exception.close()

    def test_selection(self):
        profiles = json.loads((V8 / "contracts/worker_profiles.json").read_text())
        with self.assertRaises(ValueError):
            resolve(self.root)
        for profile in profiles:
            self.assertTrue((V8 / "circuits" / (profile["circuit"] + ".json")).is_file())
            package = self.root / profile["circuit"]
            metadata = {}
            for path, fields in profile["match"].items():
                file = package / path
                file.parent.mkdir(parents=True)
                metadata[file.parent.name] = (file, fields.copy())
                file.write_text(json.dumps(fields))
            if profile["equal"]:
                with self.assertRaisesRegex(ValueError, "dimensions"):
                    resolve(package)
            for pair in profile["equal"]:
                for field in pair:
                    name, key = field.split(".")
                    metadata[name][1][key] = 16
            for path, source in profile.get("identities", {}).items():
                asset = package / path
                asset.write_bytes(b"fixture")
                group, key = source.split(".")
                metadata[group][1][key] = sha(asset)
            for file, fields in metadata.values():
                file.write_text(json.dumps(fields))
            self.assertEqual(resolve(package)["circuit"], profile["circuit"])
            if profile.get("identities"):
                asset.write_bytes(b"stale")
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    resolve(package)
            for folder in package.iterdir():
                folder.rename(self.root / folder.name)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            resolve(self.root)

    def release(self, key):
        if not os.getenv(key):
            self.skipTest("provision " + key)
        dest = self.root / "compiled"
        subprocess.run(["make", "worker-v8", "PACKAGE=" + os.environ[key], "OUT=" + str(dest),
                        "IR=1"], cwd=ROOT, check=True, timeout=300)
        moved = self.root / "relocated worker"
        dest.rename(moved)
        self.worker = moved / "worker"
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=moved, check=True)
        self.invoke("--verify")
        info = json.loads(self.invoke("--capabilities"))
        self.assertEqual(info, json.loads((moved / "manifest.json").read_text()))
        self.assertTrue(info["reports"])
        for path in info["reports"]:
            self.assertGreater((moved / path).stat().st_size, 0)
        return info["http"]["post"]

    def request(self, route, data, media):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        worker = subprocess.Popen([self.worker, "--server", "--port", str(port)],
                                  env=ENV, cwd=self.root)
        try:
            for _ in range(300):
                self.assertIsNone(worker.poll())
                try:
                    with urlopen(url + "/v1/models", timeout=1):
                        break
                except OSError:
                    time.sleep(.1)
            else:
                self.fail("worker did not start")
            req = Request(url + route, data, {"Content-Type": media})
            with urlopen(req, timeout=90) as response:
                return response.read()
        finally:
            worker.terminate()
            worker.wait(timeout=15)

    def test_asr(self):
        route = self.release("CK_WORKER_ASR_PAIR")
        wav = V8 / "test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav"
        result = json.loads(self.request(route, wav.read_bytes(), "audio/wav"))
        self.assertTrue(result["text"].strip())
        self.assertIn(result["text"], self.invoke("--audio", wav))
        self.assertIn(result["text"], self.invoke("--repl", lines=f"{wav}\n/exit\n"))

    def test_tts(self):
        route = self.release("CK_WORKER_TTS_PACKAGE")
        data = self.request(route, b'{"input":"Hello there."}', "application/json")
        self.assertTrue(data.startswith(b"RIFF"))
        self.invoke("--prompt", "Hello there.", "--output", self.root / "out.wav")
        self.invoke("--output-dir", self.root, lines="Hello there.\n/exit\n")
        for name in ("out.wav", "speech-000001.wav"):
            self.assertEqual(data, (self.root / name).read_bytes())
