"""Exercise a staged C worker over loopback and observe it from the C ZeroMQ adapter."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import Request, urlopen


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return str(probe.getsockname()[1])


@contextmanager
def process(binary, bundle, *args):
    env = dict(PATH="/no-python", CK_NUM_THREADS="4", OMP_NUM_THREADS="1",
               LD_LIBRARY_PATH=f"{binary.parent / 'runtime'}:{bundle}")
    child = subprocess.Popen([binary, *args], env=env, cwd=binary.parent)
    try:
        yield child
    finally:
        child.terminate()
        try:
            child.wait(5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


@contextmanager
def native_worker(bundle, worker=None, port=None):
    """Start only a compiled C host. Python acts as the client."""
    bundle = Path(bundle).resolve()
    if worker is None:
        worker = bundle / "ck-host-v8"
        if not worker.is_file():
            worker = Path(__file__).resolve().parents[1] / "build/ck-host-v8"
    port = port or free_port()
    endpoint = f"http://127.0.0.1:{port}"
    with process(worker, bundle, "--server", str(bundle), "--port", port) as child:
        deadline = time.monotonic() + 120
        while child.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(endpoint + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError("C worker failed readiness")
        yield endpoint


def responses(endpoint, **body):
    request = Request(endpoint + "/v1/responses", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    return urlopen(request, timeout=180)


def verify_circuit(bundle, expected):
    """Reject a fallback circuit even if the worker can answer the prompt."""
    circuit = json.loads(expected.read_bytes())
    manifest = json.loads((bundle / "weights_manifest.json").read_bytes())
    if manifest.get("model") != circuit["name"] or manifest.get("template") != circuit:
        raise ValueError("staged manifest does not match the requested circuit")
    serving = circuit["serving"]
    template = (bundle / "chat_template.jinja").read_bytes()
    digest = hashlib.sha256(template).hexdigest()
    if (digest != serving["publisher_template_sha256"]
            or template != serving["chat_template"].encode()):
        raise ValueError("staged Jinja differs from the requested circuit")
    return dict(circuit=circuit["name"], template_sha256=digest,
                generated_c_sha256=hashlib.sha256((bundle / "model_v8.c").read_bytes()).hexdigest())


def main():
    import zmq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expect-circuit", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    root = bundle / "deployment"
    for folder in (bundle, root):
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=folder, check=True)
    worker = root / "worker/root/ck-host-v8"
    adapter = root / "control/root/node-adapter"
    port = free_port()
    http = free_port()
    while http == port:
        http = free_port()
    report = verify_circuit(bundle, args.expect_circuit) if args.expect_circuit else {}
    with zmq.Context() as ctx, process(adapter, bundle, "node", port, "model=" + http):
        with ctx.socket(zmq.REQ) as client:
            client.linger = 0
            client.rcvtimeo = 5000
            client.connect(f"tcp://127.0.0.1:{port}")

            def observe(label):
                client.send_json(dict(schema="cke.control.v1", node_id="node", request_id=label,
                                      operation="worker.status", params=dict(worker_id="model")))
                event = client.recv_json()
                if not event.get("ok") or event.get("request_id") != label:
                    raise RuntimeError(event)
                report[label] = event["data"]

            with native_worker(bundle, worker, http) as endpoint:
                observe("online")
                prompt = "In one sentence explain why saving a backup before editing a file is useful."
                body = dict(model="local", input=prompt, max_output_tokens=48, temperature=0)
                with responses(endpoint, **body) as response:
                    report.update(request=body, http=response.status, reply=json.load(response))
            observe("offline")
    args.output.write_text(json.dumps(report, indent=2))
    if (report["online"].get("ready") is not True
            or report["offline"].get("observation_status") != "unavailable"
            or not report["reply"].get("output_text", "").strip()):
        raise RuntimeError("check worker response and discovery observations")


if __name__ == "__main__":
    main()
