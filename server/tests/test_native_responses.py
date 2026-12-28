"""Real HTTP requests to the C binary with a small deterministic ABI fixture."""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "build/ck-host-v8"


@unittest.skipUnless(HOST.exists(), "build make ck-host-v8 first")
class NativeHTTP(unittest.TestCase):
    def start(self, raw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        subprocess.run(["cc", "-shared", "-fPIC", "-I", ROOT / "include",
                        ROOT / "server/tests/fixtures/http_text_model.c",
                        "-o", folder / "libmodel.so"], check=True)
        for name in ("weights.bump", "weights_manifest.map"):
            (folder / name).touch()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen([HOST, "--server", folder, "--port", str(port)], cwd=folder,
                                env={"PATH": "/no-python", "CK_NATIVE_RAW_RESPONSES": str(int(raw)),
                                     "LD_LIBRARY_PATH": os.getenv("LD_LIBRARY_PATH", "")})
        self.addCleanup(proc.wait, 5)
        self.addCleanup(proc.terminate)
        for _ in range(100):
            if proc.poll() is not None:
                self.fail("worker exited")
            try:
                with urlopen(self.url + "/health", timeout=1) as f:
                    self.assertEqual(json.load(f)["status"], "ok")
                return
            except URLError:
                time.sleep(.03)
        self.fail("worker readiness timeout")

    def post(self, path="/v1/responses", **body):
        request = Request(self.url + path, data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as f:
            return json.load(f)

    def test_resident(self):
        self.start(True)
        def ask(prompt, owner="one"):
            return self.post(input=prompt, user=owner, max_output_tokens=3, temperature=0)
        first = ask("AB")
        self.assertEqual(first["output_text"], "xxx")
        self.assertEqual(first["performance"]["prefix_cache"]["committed_tokens"], 4)
        second = ask("ABxxx tool")
        state = second["performance"]["prefix_cache"]
        self.assertEqual(state["previous_request_id"], first["id"])
        self.assertEqual(state["reused_tokens"], 4)
        self.assertEqual(second["usage"]["input_tokens"], 10)
        self.assertEqual(second["usage"]["input_tokens_details"]["cached_tokens"], 4)
        for data in (dict(input="bad", stream=True), dict(input="x"*65),
                     dict(input="x"*63, max_output_tokens=2), dict(input="a\0b"),
                     dict(input="x", tools=[])):
            with self.assertRaises(HTTPError) as error:
                self.post(**data)
            self.assertEqual(error.exception.code, 400)
            error.exception.close()
        other = ask("ABxxx toolxxx more", "two")
        self.assertEqual(other["performance"]["prefix_cache"]["reused_tokens"], 0)
        self.assertEqual(ask("edited", "two")["performance"]["prefix_cache"]["reused_tokens"], 0)
        self.post("/v1/chat/completions", messages=[{"role":"user","content":"hi"}], max_tokens=2)
        self.assertEqual(ask("editedxxx more", "two")["performance"]["prefix_cache"]["reused_tokens"], 0)

    def test_default_chat(self):
        self.start(False)
        data = self.post(input="Hi", instructions="answer", max_output_tokens=2)
        self.assertEqual(data["output"][0]["content"][0]["text"], "xx")
        self.assertNotIn("prefix_cache", data["performance"])

    def stream(self, path="/v1/responses", **body):
        request = Request(self.url + path, data=json.dumps(dict(stream=True, **body)).encode(),
                          headers={"Content-Type": "application/json"})
        return urlopen(request, timeout=5)

    def test_stream_and_lookup(self):
        self.start(False)
        with self.stream(input="ab", max_output_tokens=3, store=True) as f:
            self.assertEqual(f.headers.get_content_type(), "text/event-stream")
            events = [json.loads(line[6:]) for line in f if line.startswith(b"data: ")]
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertEqual("".join(e.get("delta","") for e in events), "xxx")
        response = events[-1]["response"]
        with urlopen(self.url + "/v1/responses/" + response["id"], timeout=5) as f:
            self.assertEqual(json.load(f), response)
        with self.stream("/v1/chat/completions", messages=[{"role":"user","content":"Hi"}],
                         max_tokens=2) as f:
            parts = [line[6:].strip() for line in f if line.startswith(b"data: ")]
        self.assertEqual(parts.pop(), b"[DONE]")
        self.assertEqual("".join(json.loads(line)["choices"][0]["delta"].get("content", "")
                                 for line in parts), "xx")

    def test_cancel_busy_and_recovery(self):
        self.start(True)
        with self.stream(input="slow", max_output_tokens=54) as f:
            event = json.loads(next(line[6:] for line in f if line.startswith(b"data: ")))
            rid = event["response"]["id"]
            with urlopen(self.url + "/v1/cke/native-progress", timeout=5) as progress:
                self.assertEqual(json.load(progress)["schema"], "cke.native_progress.v1")
            with self.assertRaises(HTTPError) as error:
                self.post(input="other", max_output_tokens=1)
            self.assertEqual(error.exception.code, 429)
            error.exception.close()
            self.assertEqual(self.post(f"/v1/responses/{rid}/cancel")["status"], "cancelling")
            terminal = [json.loads(line[6:]) for line in f if line.startswith(b"data: ")][-1]
            self.assertEqual(terminal["type"], "response.cancelled")
        self.assertEqual(self.post(input="after", max_output_tokens=2)["output_text"], "xx")
