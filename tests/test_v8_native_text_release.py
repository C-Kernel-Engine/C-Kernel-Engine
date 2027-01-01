"""Opt-in Linux release test for text circuits with pinned publisher templates.

Set CK_NATIVE_TEXT_BUNDLE to a trusted staged ck-host-release-v8 directory
and CK_NATIVE_TEXT_CIRCUIT to the source circuit JSON. Requires strace and
pyzmq on the test host. Both the HTTP worker and ZeroMQ adapter run as ELF
processes from the deployment with executable search disabled.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
from urllib.request import Request, urlopen

from tests import native_speech_trace
from version.v8.scripts.compile_worker_v8 import check_native_payload


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def _check_contract(bundle, source):
    manifest = json.loads((bundle / "weights_manifest.json").read_bytes())
    config = json.loads((bundle / "config.json").read_bytes())
    circuit = json.loads(source.read_bytes())
    if manifest["model"] != circuit["name"] or manifest["template"] != circuit:
        raise ValueError("unexpected circuit")
    sidecar = (bundle / "chat_template.jinja").read_bytes()
    digest = hashlib.sha256(sidecar).hexdigest()
    if not sidecar or sidecar != config["chat_template"].encode():
        raise ValueError("template sidecar disagrees with generated configuration")
    serving = circuit["contract"].get("chat_contract_by_template_sha256", {})
    if digest not in serving:
        raise ValueError("unrecognized publisher template")
    metadata = circuit.get("serving", {})
    if metadata.get("publisher_template_sha256", digest) != digest or (
            metadata.get("chat_template", sidecar.decode()).encode() != sidecar):
        raise ValueError("inconsistent serving template")
    resolved = bundle / "serving.json"
    if resolved.exists():
        entry = json.loads(resolved.read_bytes())["assets"]["chat"]
        asset = bundle / entry["path"]
        if (entry["sha256"] != digest or not asset.resolve().is_relative_to(bundle.resolve())
                or asset.read_bytes() != sidecar):
            raise ValueError("resolved serving asset mismatch")
    chat = manifest["chat_contract"]
    required = {**circuit["contract"].get("chat_contract", {}), **serving[digest]}
    if config["chat_contract"] != chat or any(k not in chat or chat[k] != v for k, v in required.items()):
        raise ValueError("publisher chat contract mismatch")
    return dict(circuit=circuit["name"], template_sha256=digest,
                generated_c_sha256=hashlib.sha256((bundle / "model_v8.c").read_bytes()).hexdigest())


class NativeTextRelease(unittest.TestCase):
    def test_reject_template_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = "original publisher template"
            digest = hashlib.sha256(template.encode()).hexdigest()
            chat = {"thinking_mode_default": "suppressed"}
            circuit = {"name": "example", "contract": {"chat_contract_by_template_sha256": {
                digest: chat}}}
            source = root / "circuit.json"
            source.write_text(json.dumps(circuit))
            manifest = dict(model="example", template=circuit, chat_contract=chat)
            (root / "weights_manifest.json").write_text(json.dumps(manifest))
            (root / "model_v8.c").write_text("/* fixture */")
            sidecar = root / "chat_template.jinja"
            sidecar.write_text(template)
            config = root / "config.json"
            config.write_text(json.dumps(dict(chat_contract=chat, chat_template=template)))
            self.assertEqual(_check_contract(root, source)["template_sha256"], digest)
            sidecar.write_text("substituted")
            with self.assertRaisesRegex(ValueError, "sidecar"):
                _check_contract(root, source)
            config.write_text(json.dumps(dict(chat_contract=chat, chat_template="substituted")))
            with self.assertRaisesRegex(ValueError, "unrecognized publisher"):
                _check_contract(root, source)
            sidecar.write_text(template)
            config.write_text(json.dumps(dict(chat_contract={}, chat_template=template)))
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                _check_contract(root, source)

    def payload(self, source):
        # Keep generated sources, intermediate IR and build symlinks out of the
        # runtime mount. Hardlink immutable local weights when possible.
        self.bundle = self.root / "payload"
        self.bundle.mkdir()
        for name in ("libmodel.so", "libckernel_engine.so", "libckernel_tokenizer.so",
                     "weights.bump", "weights_manifest.map", "weights_manifest.json",
                     "config.json", "chat_template.jinja", "serving.json", "tokenizer.json"):
            asset = source / name
            self.assertFalse(asset.is_symlink())
            if asset.exists():
                try:
                    os.link(asset, self.bundle / name)
                except OSError:
                    shutil.copy2(asset, self.bundle / name)
        if (source / "serving").is_dir():
            self.assertFalse((source / "serving").is_symlink())
            shutil.copytree(source / "serving", self.bundle / "serving", symlinks=True)
        check_native_payload(self.bundle)

    def launch(self, binary, *args):
        self.worker = binary
        env = dict(PATH="/no-executable-search", CK_NUM_THREADS="4", OMP_NUM_THREADS="1",
                   LD_LIBRARY_PATH=f"{binary.parent / 'runtime'}:{self.bundle}")
        proc = subprocess.Popen(native_speech_trace.command(self, *args), cwd=binary.parent, env=env)
        self.addCleanup(self.stop, proc)
        return proc

    @staticmethod
    def stop(proc):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
                raise

    @unittest.skipUnless(os.getenv("CK_NATIVE_TEXT_BUNDLE"), "requires staged native text assets")
    def test_templated_response(self):
        import zmq

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        source = Path(os.environ["CK_NATIVE_TEXT_BUNDLE"]).resolve(strict=True)
        deployment = source / "deployment"
        check_native_payload(deployment)
        for root in (source, deployment):
            subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=root,
                           check=True, timeout=180)
        info = json.loads((deployment / "manifest.json").read_bytes())
        self.assertEqual(info["bundle_checksums_sha256"],
                         hashlib.sha256((source / "SHA256SUMS").read_bytes()).hexdigest())
        report = _check_contract(source, Path(os.environ["CK_NATIVE_TEXT_CIRCUIT"]))
        # Reserve space for the rendered prompt and system turns. Publisher
        # maxima can exceed the context compiled into a particular release.
        layout = json.loads((source / "layout_decode.json").read_bytes())
        capacity = layout["config"]["context_length"]
        self.assertIs(type(capacity), int)
        self.assertGreater(capacity, 128)
        output_budget = min(384, capacity - 128)
        self.payload(source)
        control, http = _port(), _port()
        while control == http:
            control = _port()
        self.launch(deployment / "control/root/node-adapter", "node", control, "model=" + http)
        worker = self.launch(deployment / "worker/root/ck-host-v8", "--server", self.bundle,
                             "--port", http)
        base = "http://127.0.0.1:" + http
        deadline = time.monotonic() + 120
        while True:
            self.assertIsNone(worker.poll())
            self.assertLess(time.monotonic(), deadline, "native host did not become ready")
            try:
                with urlopen(base + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except OSError:
                pass
            time.sleep(.1)

        with zmq.Context() as ctx, ctx.socket(zmq.REQ) as client:
            client.linger = 0
            client.rcvtimeo = client.sndtimeo = 5000
            client.connect("tcp://127.0.0.1:" + control)

            def status(label):
                client.send_json(dict(schema="cke.control.v1", node_id="node", request_id=label,
                                      operation="worker.status", params=dict(worker_id="model")))
                event = client.recv_json()
                self.assertTrue(event["ok"])
                self.assertEqual(event["request_id"], label)
                return event["data"]

            self.assertIs(status("online")["ready"], True)
            prompt = "In one sentence explain why saving a backup before editing a file is useful."
            body = dict(model="local", input=prompt, max_output_tokens=output_budget, temperature=0)
            request = Request(base + "/v1/responses", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
            with urlopen(request, timeout=180) as response:
                self.assertEqual(response.status, 200)
                reply = json.load(response)
            self.assertEqual(reply["status"], "completed")
            self.assertEqual(reply["performance"]["stop_reason"], "eos")
            self.assertTrue(reply["output_text"].strip())
            self.assertNotIn("\ufffd", reply["output_text"])
            self.assertGreater(reply["usage"]["output_tokens"], 0)
            self.assertLessEqual(reply["usage"]["output_tokens"], body["max_output_tokens"])
            self.stop(worker)
            self.assertEqual(status("offline")["observation_status"], "unavailable")
        print(json.dumps(dict(report, request=body, reply=reply)))
