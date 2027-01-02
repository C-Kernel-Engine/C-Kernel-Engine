"""Exercise real native bindings in CI and relocated speech releases when provisioned."""
import json
import http.client
import sys
from tests import native_speech_trace
import hashlib
from contextlib import contextmanager
import io
import wave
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

    def command(self, *args):
        if os.environ.get("CK_TRACE_SPEECH") == "1":
            return native_speech_trace.command(self, *args)
        return [self.worker, *args]

    def invoke(self, *args, lines="", expected=0, timeout=120):
        proc = subprocess.run(self.command(*args), cwd=self.root.parent, env=ENV, input=lines,
                              text=True, capture_output=True, timeout=timeout)
        self.assertEqual(proc.returncode, expected, proc.stderr)
        return proc.stdout

    def test_binding(self):
        folder = self.root / "assets"
        folder.mkdir()
        asset = folder / "weights"
        asset.write_bytes(b"original")
        profile = json.loads((V8 / "contracts/worker_profiles.json").read_text())[0]
        profile["serving"] = json.loads((V8 / "circuits" / (profile["circuit"] + ".json"))
                                        .read_text())["contract"]["serving"]
        manifest = json.dumps({"commands": [["--repl"], ["--audio", "*"], ["--server", "--port", "*"]]})
        (self.root / "binding.h").write_text(header(profile, manifest, {"assets/weights": sha(asset)}))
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
        self.invoke("--verify")
        moved = folder.rename(self.root / "moved")
        folder.symlink_to(moved, target_is_directory=True)
        self.invoke("--verify", expected=1)
        folder.unlink()
        moved.rename(folder)
        original = asset.rename(self.root / "original")
        asset.symlink_to(original)
        self.invoke("--verify", expected=1)
        asset.unlink()
        os.mkfifo(asset)
        self.invoke("--verify", expected=1)
        asset.unlink()
        asset.write_bytes(b"modified")
        for argv in [("--capabilities",), ("--server", "--port", "4567")]:
            self.assertEqual(self.invoke(*argv, expected=1), "")
        self.invoke("--repl", expected=1)
        asset.unlink()
        self.invoke("--verify", expected=1)

    def test_generated_file_policy_matches_reference(self):
        import ctypes
        import numpy as np
        from version.v8.scripts import compile_worker_v8 as compiler
        from version.v8.scripts.run_whisper_v8 import apply_timestamp_logits_contract

        config = dict(decoder_start_token_id=6, eos_token_id=5, no_timestamps_token_id=9,
                      max_initial_timestamp_index=3, lang_to_id={"en": 7},
                      task_to_id={"transcribe": 8})
        source = self.root / "policy.c"
        profile = json.loads((V8 / "contracts/worker_profiles.json").read_text())[0]
        profile["serving"] = {}
        with self.assertRaisesRegex(ValueError, "unsupported timestamp policy"):
            compiler.file_generation_policy(dict(profile, timestamp_policy="invalid"), config)
        bound = compiler.file_generation_policy(profile, config)
        self.assertEqual(len(profile["serving"]["timestamp_policy"]["sha256"]), 64)
        source.write_text('#include <string.h>\n' + bound + '''
int policy(float *scores, int *history, int n) {
    int32_t prefix[3];
    if (ck_file_build_generation_prefix("en", "transcribe", CK_GENERATION_FLAG_TIMESTAMPS,
                                         prefix, 3) != 3 || prefix[2] != 8) return -1;
    return ck_file_apply_generation_policy(scores, 20, history, n, n, CK_GENERATION_FLAG_TIMESTAMPS);
}
''')
        lib = self.root / "policy.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-I", V8 / "src", "-I", ROOT / "include",
                        source, "-o", lib, "-lm"], check=True)
        policy = ctypes.CDLL(str(lib)).policy
        policy.argtypes = [np.ctypeslib.ndpointer(np.float32), np.ctypeslib.ndpointer(np.int32),
                           ctypes.c_int]
        rng = np.random.default_rng(1958)
        for history in ([], [10], [10, 2], [10, 2, 13], [10, 2, 13, 13], [10, 2, 19, 19]):
            for _ in range(12):
                logits = rng.standard_normal(20).astype(np.float32)
                expected = apply_timestamp_logits_contract(logits, history, config)
                self.assertEqual(policy(logits, np.array(history, np.int32), len(history)), 0)
                np.testing.assert_array_equal(logits, expected)

    def test_sequence_contracts_fail_closed(self):
        from version.v8.scripts.codegen_core_v8 import _validate_codegen_contract
        for name, scope, section, key in (
            ("parakeet_tdt", "audio_transducer", "transducer", "durations_config_key"),
            ("cohere_asr_v2", "audio_transcription", "decoder", "cross_attention"),
            ("audio_transformer_decoder", "audio_decoder", "audio_decoder", "encoder_memory"),
        ):
            with self.subTest(scope=scope):
                contract = json.loads((V8 / "circuits" / (name + ".json")).read_text())["contract"]
                config = dict(artifact_scope=scope, contract=contract)
                self.assertEqual(_validate_codegen_contract(config), [])
                del contract[section][key]
                self.assertIn(f"missing contract field: {section}.{key}", _validate_codegen_contract(config))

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
        service.update(post="/fixture/speech", max_bytes=32, max_text_bytes=12, stream_bytes=24,
                       family="fixture", schema="cke.fixture.capabilities.v1")
        for folder in ("circuits", "contracts"):
            (self.root / folder).mkdir()
        (self.root / "contracts/worker_profiles.json").write_text(json.dumps([profile]))
        (self.root / "circuits" / (profile["circuit"] + ".json")).write_text(json.dumps(circuit))
        package = self.root / "package"
        for path in profile["assets"]:
            asset = package / path
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.write_bytes(b"fixture")
        (package / profile["stream_identity"]).write_bytes(b"test bundle")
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
            if profile["provider"] == "audio_cached":
                metadata["model"][1]["vocab_size"] = 10
                (package / "model/processor_config.json").write_text(json.dumps({
                    "prompt_template": ["{transcript_mode}"],
                    "prompt_slots": {"transcript_mode": {"values": ["verbatim"]}}}))
                (package / "model/tokenizer.json").write_text(json.dumps({"model": {"vocab": {"verbatim": 3}}}))
            for file, fields in metadata.values():
                file.write_text(json.dumps(fields))
            self.assertEqual(resolve(package)["circuit"], profile["circuit"])
            if profile.get("identities"):
                asset.write_bytes(b"stale")
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    resolve(package)
            for folder in package.iterdir():
                if not (self.root / folder.name).exists():
                    folder.rename(self.root / folder.name)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            resolve(self.root)

    def release(self, key, input_adapter=""):
        if not os.getenv(key):
            self.skipTest("provision " + key)
        backend = os.getenv("CK_TEST_CACHED_BACKEND", "") if key == "CK_WORKER_CACHED" else ""
        dest = self.root / "compiled"
        subprocess.run(["make", "worker-v8", "PACKAGE=" + os.environ[key], "OUT=" + str(dest),
                        f"WORKER_BACKEND={backend}", "IR=1", f"INPUT_ADAPTER={input_adapter}"], cwd=ROOT, check=True, timeout=300)
        moved = self.root / "relocated worker"
        dest.rename(moved)
        self.worker = moved / "worker"
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=moved, check=True)
        self.invoke("--verify")
        info = json.loads(self.invoke("--capabilities"))
        self.assertEqual(info, json.loads((moved / "manifest.json").read_text()))
        self.assertTrue(info["reports"])
        if backend:
            self.assertEqual(info["http"]["native_backend"], backend)
        for path in info["reports"]:
            self.assertGreater((moved / path).stat().st_size, 0)
        self.release_identity = (info["circuit"], info["http"].get("frontend", {}).get("adapter", ""))
        self.assertEqual(self.release_identity[1], input_adapter)
        return info["http"]["post"]

    @contextmanager
    def service(self, keys=None, *, startup_seconds=30):
        env = dict(ENV)
        auth = {}
        if keys:
            env["CK_NATIVE_KEYS_FILE"] = str(keys)
            auth["Authorization"] = "Bearer " + "a"*64
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        worker = subprocess.Popen(self.command("--server", "--port", str(port)),
                                  env=env, cwd=self.root)
        try:
            for _ in range(10 * startup_seconds):
                self.assertIsNone(worker.poll())
                try:
                    with urlopen(Request(url + "/health", headers=auth), timeout=1) as response:
                        health = json.load(response)
                    break
                except OSError:
                    time.sleep(.1)
            else:
                self.fail("worker did not start")
            self.assertTrue(health["ready"])
            self.assertEqual(health["model_family"], health["http"]["family"])
            self.assertEqual(health["capabilities"]["schema"], health["http"]["schema"])
            self.assertEqual(health["http"], json.loads(self.invoke("--capabilities"))["http"])
            self.assertEqual(health["manifest_sha256"], sha(self.worker.parent / "manifest.json"))
            with urlopen(Request(url + "/v1/capabilities", headers=auth), timeout=2) as response:
                self.assertEqual(json.load(response), {key: health[key] for key in
                                 ("service_instance_id", "manifest_sha256", "http")})
            yield url, health
        finally:
            worker.terminate()
            worker.wait(timeout=15)

    def check_headers(self, url, route, media):
        for key, value in [("Content-Type", media), ("X-CKE-Request-ID", "ambiguous"),
                           ("X-CKE-Service-Instance-ID", "stale")]:
            conn = http.client.HTTPConnection(url.split("//")[1], timeout=5)
            try:
                conn.putrequest("POST", route)
                if key != "Content-Type":
                    conn.putheader("Content-Type", media)
                conn.putheader(key, value)
                conn.putheader(key.lower(), value)
                conn.putheader("Content-Length", "0")
                conn.endheaders()
                with conn.getresponse() as res:
                    self.assertEqual(res.status, 400)
                    self.assertIn(b"duplicate speech header", res.read())
            finally:
                conn.close()

    def request(self, route, data, media, timeout=90, startup_seconds=30):
        with self.service(startup_seconds=startup_seconds) as (url, _):
            self.check_headers(url, route, media)
            req = Request(url + route, data, {"Content-Type": media, "X-CKE-Request-ID": "probe"})
            with urlopen(req, timeout=timeout) as response:
                self.assertEqual(response.headers["X-CKE-Request-ID"], "probe")
                return response.read()

    def test_window_batch_scheduler(self):
        probe = self.root / "window_batch"
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pthread",
                        "-Iinclude", "-Iversion/v8/src", "tests/test_v8_window_batch.c",
                        "-o", probe], cwd=ROOT, check=True)
        subprocess.run([probe], check=True, timeout=15)

    def sequence_release(self, key, adapter):
        route = self.release(key, input_adapter=adapter)
        clip, media = {
            "": (V8 / "test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav", "audio/wav"),
            "g711_pcm16": (Path(os.getenv("CK_WORKER_ASR_G711", "")), "audio/wav"),
            "mp3_pcm16": (Path(os.getenv("CK_WORKER_ASR_MP3", "")), "audio/mpeg"),
        }[adapter]
        if key == "CK_WORKER_CACHED" and not adapter:
            engine = self.worker.parent / "runtime/model/libckernel_engine.so"
            dynamic = subprocess.check_output(["readelf", "-dW", engine], text=True)
            if os.getenv("CK_TEST_CACHED_BACKEND"):
                self.assertFalse((self.worker.parent / "runtime/math").exists())
                self.assertNotRegex(dynamic, r"lib(dnnl|mkl|sleef)")
            else:
                for library in ("libdnnl.so.3", "libmkl_rt.so.3", "libsleef.so.3"):
                    self.assertIn(f"[{library}]", dynamic)
                self.assertIn("$ORIGIN/../math", dynamic)
            override = subprocess.run(self.command("--audio", clip), cwd=self.root.parent,
                                      env=dict(ENV, CK_MKL_LIBRARY="/tmp/foreign.so"),
                                      capture_output=True, timeout=30)
            self.assertNotEqual(override.returncode, 0)
            self.assertFalse(override.stdout)
        # Cold scalar runs may spend minutes on one utterance. Only offline
        # replay opts into a larger deadline. Keep CI and server limits intact.
        budget = int(os.environ.get("CK_TEST_ASR_SECONDS_PER_CLIP", "0"))
        if not 0 <= budget <= 600:
            raise ValueError("invalid ASR replay budget")
        result = json.loads(self.request(route, clip.read_bytes(), media, timeout=max(90, budget),
                                         startup_seconds=max(30, budget)))
        self.assertEqual((result["id"], result["stop"], result["complete"]), ("probe", "eos", True))
        text = result["text"]
        self.assertTrue(text.strip())
        if not adapter:
            self.assertIn("old portrait", text.lower())
        self.assertEqual(json.loads(self.invoke("--audio", clip, timeout=max(120, budget)))["text"], text)
        replies = self.invoke("--repl", lines=f"{clip}\n{clip}\n/exit\n", timeout=max(120, 2 * budget))
        self.assertEqual([json.loads(line)["text"] for line in replies.splitlines()], [text, text])

    def test_wave_input(self):
        probe = self.root / "wave"
        (self.root / "audio_bindings.h").write_text(compiler.audio_header(compiler.audio_bindings("g711_pcm16")))
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Iinclude",
                        "-Iversion/v8/src", "-I", self.root, "src/kernels/audio_codec.c", "tests/test_v8_audio_input.c", "-lm", "-o", probe],
                       cwd=ROOT, check=True)
        data = subprocess.check_output([probe], env=ENV)
        self.assertEqual(len(data), 1024)
        # Independent golden PCM for bytes(range(256)) piped through
        # ffmpeg -f {alaw,mulaw} -ar 16000 -ac 1 -i - -f s16le -
        self.assertEqual([hashlib.sha256(chunk).hexdigest() for chunk in (data[:512], data[512:])], [
            "e04788d110e58ff8c70c93b8480190d973e3b67876b6119abbaec766cc75c174",
            "3dab54339e520bb2c924826e3b72a917a2b612e9fd12fc867500f1d983a75827",
        ])

    def test_adapter_contract(self):
        for profile in json.loads((V8 / "contracts/worker_profiles.json").read_text()):
            circuit = json.loads((V8 / "circuits" / (profile["circuit"] + ".json")).read_text())
            with patch.dict(profile, input_adapters=["unknown"]), self.assertRaises(ValueError):
                compiler.serving_contract(profile, circuit)
            profile["serving"] = compiler.serving_contract(profile, circuit)
            with self.assertRaises(ValueError):
                compiler.bind_input_adapter(profile, "unknown")
            if "g711_pcm16" not in profile.get("input_adapters", []):
                with self.assertRaises(ValueError):
                    compiler.bind_input_adapter(profile, "g711_pcm16")
                continue
            with patch.dict(profile["serving"], sample_rate=1), self.assertRaises(ValueError):
                compiler.bind_input_adapter(profile, "g711_pcm16")
            compiler.bind_input_adapter(profile, "g711_pcm16")
            self.assertEqual(profile["serving"]["wave_encodings"], ["pcm_s16_le", "alaw", "mulaw"])
            if "mp3_pcm16" in profile["input_adapters"]:
                from version.v8.scripts import resolve_numerical_execution_contracts_v8 as resolver
                with patch.object(resolver, "resolve_contract", return_value={"kernel": {"function": "other"}}):
                    with self.assertRaisesRegex(ValueError, "unexpected audio provider"):
                        compiler.bind_input_adapter(profile, "mp3_pcm16")
                compiler.bind_input_adapter(profile, "mp3_pcm16")
                compressed = profile["serving"]["frontend"]["compressed"]
                self.assertEqual([k["function"] for k in compressed["kernels"]],
                                 ["audio_filterbank_project_f32", "audio_overlap_add_f32", "audio_mid_side_f32",
                                  "audio_power_four_thirds_f32", "audio_alias_butterfly_f32",
                                  "audio_polyphase_window_f32", "audio_hybrid_basis_f32",
                                  "audio_frequency_invert_f32"])

    @unittest.skipUnless(os.getenv("CK_WORKER_ASR_G711"), "provide a short G711 speech sample")
    def test_g711(self):
        route = self.release("CK_WORKER_ASR_PAIR", input_adapter="g711_pcm16")
        path = Path(os.environ["CK_WORKER_ASR_G711"])
        clip = path.read_bytes()
        with self.service() as (url, health):
            self.assertIn("mulaw", health["http"]["wave_encodings"])
            with urlopen(url + "/audio/discovery") as response:
                item = json.load(response)["http_endpoints"][0]
                self.assertEqual(item["http"]["frontend"], health["http"]["frontend"])
            for bad, media in [(clip[:-1], "audio/wav"), (b"garbage", "audio/wav"),
                               (clip[:32], "audio/wav")]:
                with self.assertRaises(HTTPError) as failure:
                    urlopen(Request(url + route, bad, {"Content-Type": media}), timeout=90)
                self.assertEqual(failure.exception.code, 400)
                failure.exception.close()
            for endpoint in (route, health["http"]["full_file"]):
                with urlopen(Request(url + endpoint, clip, {"Content-Type": "audio/wav"}),
                             timeout=90) as response:
                    text = json.load(response)["text"]
                    self.assertTrue(text.strip())
                    if endpoint == route:
                        reference = text
                    else:
                        self.assertEqual(text, reference)
        self.assertIn(reference, self.invoke("--audio", path))
        self.assertIn(reference, self.invoke("--repl", lines=f"{path}\n/exit\n"))

    @unittest.skipUnless(os.getenv("CK_WORKER_ASR_MP3"), "provide a short MP3 speech sample")
    def test_mp3(self):
        route = self.release("CK_WORKER_ASR_PAIR", input_adapter="mp3_pcm16")
        path = Path(os.environ["CK_WORKER_ASR_MP3"])
        clip = path.read_bytes()
        with self.service() as (url, health):
            self.assertIn("audio/mpeg", health["http"]["input_types"])
            with urlopen(url + "/audio/discovery") as response:
                item = json.load(response)["http_endpoints"][0]
                self.assertEqual(item["http"]["frontend"], health["http"]["frontend"])
            for bad, media in [(clip[:-1], "audio/mpeg"), (clip, "audio/wav"),
                               (b"garbage", "audio/mpeg")]:
                with self.assertRaises(HTTPError) as failure:
                    urlopen(Request(url + route, bad, {"Content-Type": media}), timeout=90)
                self.assertEqual(failure.exception.code, 400)
                failure.exception.close()
            for endpoint in (route, health["http"]["full_file"]):
                headers = {"Content-Type": "audio/mpeg", "X-CKE-Request-ID": "compressed"}
                with urlopen(Request(url + endpoint, clip, headers), timeout=90) as response:
                    self.assertEqual(response.headers["X-CKE-Request-ID"], "compressed")
                    text = json.load(response)["text"]
                    self.assertTrue(text.strip())
                    if endpoint == route:
                        reference = text
                    else:
                        self.assertEqual(text, reference)
        self.assertIn(reference, self.invoke("--audio", path))
        self.assertIn(reference, self.invoke("--repl", lines=f"{path}\n/exit\n"))

    @unittest.skipUnless(os.getenv("CK_TZF3_ARCHIVE"), "provide the pinned stream archive")
    def test_window(self):
        self.window_release("")

    @unittest.skipUnless(os.getenv("CK_TZF3_ARCHIVE") and os.getenv("CK_WORKER_ASR_MP3"),
                         "provide the pinned stream archive and MP3")
    def test_window_mp3(self):
        self.window_release("mp3_pcm16")

    @unittest.skipUnless(os.getenv("CK_TZF3_ARCHIVE") and os.getenv("CK_WORKER_ASR_G711"),
                         "provide the pinned stream archive and G.711")
    def test_window_g711(self):
        self.window_release("g711_pcm16")

    def window_release(self, adapter):
        folder = self.root / "package/window"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text('{"archive":"tzf3","circuit":"zipformer_1s"}')
        (folder / "model.tzf").symlink_to(Path(os.environ["CK_TZF3_ARCHIVE"]).resolve())
        with patch.dict(os.environ, CK_WINDOW_PACKAGE=str(folder.parent)):
            route = self.release("CK_WINDOW_PACKAGE", adapter)
        fixtures = V8 / "test_assets/tzf3_stream"
        cases = json.loads((fixtures / "reference.json").read_text())["cases"]
        wav = V8 / "test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav"
        with self.service() as (url, health):
            self.assertEqual(set(health["http"]["languages"]), set(cases))
            def post(lang, data, media="audio/wav"):
                headers = {"Content-Type": media, "X-CKE-Request-ID": "stream-" + lang}
                request = Request(url + route + "?language=" + lang, data, headers)
                with urlopen(request, timeout=90) as res:
                    self.assertEqual(res.headers["X-CKE-Request-ID"], "stream-" + lang)
                    return json.load(res)
            for lang, data in [("zz", wav.read_bytes()), ("en", b"invalid")]:
                with self.assertRaises(HTTPError) as err:
                    post(lang, data)
                self.assertEqual(err.exception.code, 400)
                err.exception.close()
            if adapter:
                key, media = (("CK_WORKER_ASR_MP3", "audio/mpeg") if adapter == "mp3_pcm16"
                              else ("CK_WORKER_ASR_G711", "audio/wav"))
                path = Path(os.environ[key]).resolve()
                case = post("en", path.read_bytes(), media)
                cli = json.loads(self.invoke("--audio", path, "--language", "en"))
                self.assertTrue(cli["token_ids"])
                self.assertEqual(cli, json.loads(self.invoke("--repl", "--language", "en",
                                                             lines=f"{path}\n/exit\n")))
                self.assertEqual({key: case[key] for key in cli}, cli)
                return
            for lang, ref in cases.items():
                path = wav if lang == "en" else fixtures / (lang + ".wav")
                case = post(lang, path.read_bytes())
                self.assertEqual(case["token_ids"], ref["int8"]["ids"])
                self.assertEqual(case["frames"], ref["int8"]["frames"])
                self.assertEqual((case["frame_ms"], case["generated_tokens"]), (40, len(case["frames"])))
                cli = json.loads(self.invoke("--audio", path, "--language", lang))
                self.assertEqual({key: case[key] for key in cli}, cli)
                self.assertEqual(cli, json.loads(self.invoke("--repl", "--language", lang,
                                                             lines=f"{path}\n/exit\n")))
            # Return to English after three different languages in the same arena.
            with wave.open(str(wav)) as src:
                raw = src.readframes(src.getnframes())
            pcm = self.root / "raw.pcm"
            pcm.write_bytes(raw)
            case = post("en", raw, "audio/pcm")
            self.assertEqual(case["token_ids"], cases["en"]["int8"]["ids"])
            cli = json.loads(self.invoke("--pcm", pcm, "--language", "en"))
            self.assertEqual({key: case[key] for key in cli}, cli)

        if not adapter:
            self.window_cancel(route, wav)

    def window_cancel(self, route, wav):
        from concurrent.futures import ThreadPoolExecutor
        keys = self.root / "keys"
        keys.touch(mode=0o600)
        keys.write_text("".join(n*32 + " " + hashlib.sha256((c*64).encode()).hexdigest() + "\n"
                                for n, c in [("1", "a"), ("2", "b")]))
        with wave.open(str(wav)) as src:
            pcm = src.readframes(src.getnframes())
        with self.service(keys) as (url, health), ThreadPoolExecutor(1) as pool:
            def exchange(path, owner, ident, data=b""):
                headers = {"Authorization": "Bearer " + owner*64, "Content-Type": "audio/pcm",
                           "X-CKE-Request-ID": ident}
                try:
                    with urlopen(Request(url + path, data, headers), timeout=90) as res:
                        return res.status, json.load(res)
                except HTTPError as exc:
                    with exc:
                        return exc.code, json.load(exc)
            task = route + "?language=en"
            self.assertEqual(health["http"]["pcm_sessions"], 2)
            self.assertEqual(health["capabilities"]["active_capacity"], 2)
            self.assertEqual(health["http"]["window_batch"], {
                "policy": "round_robin", "quantum_windows": 1, "execution_width": 1,
            })
            def chunk(owner, seq, data, final=0, language="en", ident="same"):
                path = route + f"?language={language}&chunk={seq}&final={final}"
                return exchange(path, owner, ident, data)

            fixture = V8 / "test_assets/tzf3_stream"
            refs = json.loads((fixture / "reference.json").read_text())["cases"]
            with wave.open(str(fixture / "es.wav")) as src:
                spanish = src.readframes(src.getnframes())
            # A short peer finishes and a third request takes its place while
            # the long lane is live. Compare independent languages after resume.
            with wave.open(str(fixture / "it.wav")) as src:
                italian = src.readframes(src.getnframes())
            long_audio = pcm * 3
            isolated = exchange(task, "a", "isolated", long_audio)[1]
            self.assertEqual(isolated["window_batch"]["handoffs"], 0)
            live = pool.submit(exchange, task, "a", "long", long_audio)
            for language, clip in (("it", italian), ("es", spanish)):
                status, peer = exchange(route + "?language=" + language, "b", language, clip)
                self.assertEqual(status, 200)
                self.assertGreater(peer["window_batch"]["handoffs"], 0)
                self.assertFalse(live.done(), "long lane monopolized the worker")
                self.assertEqual(peer["token_ids"], refs[language]["int8"]["ids"])
                self.assertEqual(peer["frames"], refs[language]["int8"]["frames"])
            status, resumed = live.result()
            self.assertEqual(status, 200)
            self.assertGreater(resumed["window_batch"]["handoffs"], 1)
            self.assertEqual(resumed["window_batch"]["windows"], isolated["window_batch"]["windows"])
            for key in ("token_ids", "frames", "text"):
                self.assertEqual(resumed[key], isolated[key])
            expected = exchange(task, "a", "baseline", pcm)[1]
            self.assertEqual(chunk("a", 0, b"x", language="zz")[0], 400)
            self.assertEqual(chunk("a", "01", b"x")[0], 400)
            self.assertEqual(chunk("a", 1, b"x")[0], 404)
            self.assertEqual(chunk("a", 0, pcm[:1])[0], 200)
            self.assertEqual(chunk("a", 0, b"x")[0], 409)
            self.assertEqual(chunk("b", 1, b"x")[0], 404)
            self.assertEqual(chunk("a", 1, b"x", language="es")[0], 409)
            self.assertEqual(chunk("a", 1, b"", 1)[0], 400)
            self.assertEqual(chunk("a", 1, b"x" * 896000)[0], 413)
            split = len(pcm) * 3 // 4 | 1
            other = len(spanish) // 2 | 1
            concurrent = pool.submit(chunk, "b", 0, spanish[:other], 0, "es")
            status, partial = chunk("a", 1, pcm[1:split])
            self.assertEqual(concurrent.result()[0], 200)
            self.assertEqual(status, 200)
            self.assertEqual(partial["chunk"], 1)
            self.assertFalse(partial["complete"])
            self.assertEqual(partial["stop"], "partial")
            n = len(partial["token_ids"])
            self.assertGreater(n, 0)
            self.assertEqual(partial["token_ids"], expected["token_ids"][:n])
            self.assertEqual(exchange(task, "b", "overflow", pcm)[0], 429)
            self.assertEqual(chunk("a", 2, pcm[split:])[0], 200)
            status, other_final = chunk("b", 1, spanish[other:], 1, "es")
            self.assertEqual(status, 200)
            self.assertEqual(other_final["token_ids"], refs["es"]["int8"]["ids"])
            self.assertEqual(other_final["frames"], refs["es"]["int8"]["frames"])
            status, final = chunk("a", 3, b"", 1)
            self.assertEqual(status, 200)
            for key in ("text", "token_ids", "frames", "complete", "generated_tokens"):
                self.assertEqual(final[key], expected[key], key)
            self.assertEqual(chunk("a", 3, b"", 1)[0], 404)
            self.assertEqual(chunk("a", 0, pcm[:123])[0], 200)
            idle = health["http"]["cancel"].replace("{id}", "same")
            self.assertEqual(exchange(idle, "b", "wrong")[0], 404)
            self.assertEqual(exchange(idle, "a", "cancel")[0], 200)
            self.assertEqual(chunk("a", 1, pcm[123:], 1)[0], 404)
            # Hold one idle slot while the other request is cancelled in flight.
            self.assertEqual(chunk("b", 0, pcm[:400])[0], 200)
            pending = pool.submit(exchange, task, "a", "original", pcm*3)
            cancel = health["http"]["cancel"].replace("{id}", "original")
            for _ in range(100):
                if exchange(task, "b", "busy", b"x")[0] == 429:
                    break
                time.sleep(.01)
            else:
                self.fail("did not observe exclusive admission")
            self.assertEqual(exchange(cancel, "b", "wrong")[0], 404)
            self.assertEqual(exchange(cancel, "a", "owner")[0], 200)
            self.assertEqual(pending.result(), (409, {"status": "cancelled"}))
            self.assertEqual(exchange(cancel, "a", "expired")[0], 404)
            status, recovered = chunk("b", 1, pcm[400:], 1)
            self.assertEqual(status, 200)
            ref = json.loads((V8 / "test_assets/tzf3_stream/reference.json").read_text())
            self.assertEqual(recovered["token_ids"], ref["cases"]["en"]["int8"]["ids"])

    def test_asr(self):
        route = self.release("CK_WORKER_ASR_PAIR")
        wav = V8 / "test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav"
        result = json.loads(self.request(route, wav.read_bytes(), "audio/wav"))
        self.assertTrue(result["text"].strip())
        self.assertEqual((result["id"], result["stop"], result["complete"]), ("probe", "eos", True))
        with self.service() as (url, health):
            self.assertNotEqual(result["service_instance_id"], health["service_instance_id"])
            with urlopen(url + "/audio/discovery") as res:
                item = json.load(res)["http_endpoints"][0]
            self.assertEqual(item["path"], route)
            self.assertEqual(item["service_instance_id"], health["service_instance_id"])
            headers = {"Content-Type": "audio/wav"}
            stale = {**headers, "X-CKE-Service-Instance-ID": result["service_instance_id"]}
            with self.assertRaises(HTTPError) as err:
                urlopen(Request(url + route, wav.read_bytes(), stale))
            self.assertEqual(err.exception.code, 409)
            err.exception.close()
            alias = health["http"]["alias"]
            hinted = Request(url + alias + "?vocabulary_hint=portrait", wav.read_bytes(), headers)
            with urlopen(hinted, timeout=90) as response:
                self.assertTrue(json.load(response)["vocabulary_hint_applied"])
            for frames, expected in [(448000, 200), (448001, 400), (524288, 413)]:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as audio:
                    audio.setparams((1, 2, 16000, 0, "NONE", ""))
                    audio.writeframes(b"\0\0"*frames)
                try:
                    with urlopen(Request(url + route, buf.getvalue(), headers), timeout=90) as res:
                        self.assertEqual(res.status, expected)
                except HTTPError as exc:
                    exc.close()
                    self.assertEqual(exc.code, expected)
            with urlopen(Request(url + health["http"]["full_file"], wav.read_bytes(), headers),
                         timeout=90) as res:
                self.assertEqual(json.load(res)["text"], result["text"])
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
        keys = self.root / "keys"
        keys.touch(mode=0o600)
        keys.write_text("".join(n*32 + " " + hashlib.sha256((c*64).encode()).hexdigest() + "\n"
                                for n, c in [("1", "a"), ("2", "b")]))
        with self.service(keys) as (url, health):
            stream = url + health["http"]["stream"]
            def send(path, owner, body, ident):
                return urlopen(Request(path, body, {"Authorization": "Bearer " + owner*64,
                               "Content-Type": "application/json", "X-CKE-Request-ID": ident}), timeout=90)
            payload = b'{"text":"Hello there. Hello there."}'
            with send(stream, "a", payload, "abort") as response:
                self.assertEqual(json.loads(response.readline())["type"], "started")
                cancel = stream + "/abort/cancel"
                with self.assertRaises(HTTPError) as err:
                    send(cancel, "b", b"", "wrong")
                self.assertEqual(err.exception.code, 404)
                err.exception.close()
                with send(cancel, "a", b"", "owner") as reply:
                    self.assertEqual(json.load(reply)["status"], "cancelling")
                self.assertEqual(json.loads(response.readlines()[-1])["type"], "cancelled")
            with send(stream, "b", payload, "new") as response:
                self.assertEqual(response.headers["X-CKE-Request-ID"], "new")
                rows = [json.loads(line) for line in response]
            self.assertEqual([r["type"] for r in rows], ["started", "chunk", "chunk", "complete"])
            source = json.loads(payload)["text"]
            text_pos = audio_pos = 0
            for row in rows[1:-1]:
                self.assertEqual(row["source_start"], text_pos)
                self.assertEqual(row["audio_start_sample"], audio_pos)
                self.assertEqual(source[text_pos:row["source_end"]].strip(), row["source_text"].strip())
                text_pos = row["source_end"]
                audio_pos += row["samples"]
                self.assertEqual(row["audio_end_sample"], audio_pos)
            self.assertEqual((text_pos, audio_pos), (len(source), rows[-1]["samples"]))
            self.assertEqual(rows[-1]["bundle_identity_sha256"], health["http"]["bundle_identity_sha256"])
            self.assertTrue(all(r["id"] == "new" for r in rows))
        identity = self.worker.parent / "runtime/bundle/bundle_manifest.json"
        identity.chmod(0o600)
        identity.write_text("{}")
        self.invoke("--verify", expected=1)
        identity.unlink()
        self.invoke("--server", expected=1)

SEQUENCE_CASES = {}
for provider in ("transducer", "cross", "cached", "rnnt"):
    for adapter in ("", "g711_pcm16", "mp3_pcm16"):
        name = "test_" + provider + ("_" + adapter if adapter else "")
        SEQUENCE_CASES[name] = "CK_WORKER_" + provider.upper()
        def sequence_case(self, key=SEQUENCE_CASES[name], adapter=adapter):
            self.sequence_release(key, adapter)
        setattr(WorkerTests, name, sequence_case)


def required_speech_releases():
    releases = set()
    for profile in json.loads((V8 / "contracts/worker_profiles.json").read_text()):
        name = profile["circuit"]
        circuit = json.loads((V8 / "circuits" / (name + ".json")).read_text())
        service = circuit["contract"]["serving"]
        if service["media"].startswith("audio/") or "output_rate" in service:
            for adapter in ["", *profile.get("input_adapters", [])]:
                releases.add((name, adapter))
    return releases


class RetirementTests(unittest.TestCase):
    def test_legacy_warning_before_imports(self):
        for name in ("asr", "whisper", "kokoro"):
            proc = subprocess.run([sys.executable, "-S", "-m", f"server.{name}_http", "--help"],
                                  cwd=ROOT, env=ENV, capture_output=True, timeout=10)
            self.assertTrue(proc.stderr.startswith(b"DEPRECATED Python speech server"))
            self.assertIn(b"./worker --server", proc.stderr)

    def test_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, content in [("hidden.pyc", b""), ("frontend", b"#!/usr/bin/python"),
                                  ("hidden.egg", b""), ("library.pyd", b""), ("python3.14", b"")]:
                path = root / name
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    compiler.check_native_payload(root)
                path.unlink()
            subprocess.run(["cc", "-shared", "-o", root / "module.so", "-x", "c", "-"],
                           input=b"void *PyInit_embedded(void) { return 0; }", check=True)
            with self.assertRaisesRegex(ValueError, "Python dependency"):
                compiler.check_native_payload(root)
            (root / "module.so").unlink()
            subprocess.run(["cc", "-shared", "-Wl,-soname,libpython-test.so", "-o",
                            root / "hidden.so", "-x", "c", "-"], input=b"int x;", check=True)
            with self.assertRaisesRegex(ValueError, "Python dependency"):
                compiler.check_native_payload(root)

    def test_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "worker"
            worker.write_bytes(b"\x7fELF")
            trace = root / "process.1"
            for extra in ["", 'execve("/bin/sh", [], []) = 0', 'openat(0, "libpython3.so", 0) = 3',
                          'open("hidden.py", 0) = 4', 'open("/lib/site-packages/hidden.so", 0) = 5', 'execveat(3, "", [], [], 0) = 0']:
                trace.write_text(f'execve("{worker}", [], []) = 0\n{extra}\n+++ exited with 0 +++\n')
                if extra:
                    with self.assertRaises(AssertionError):
                        native_speech_trace.verify(root, worker)
                else:
                    native_speech_trace.verify(root, worker)
