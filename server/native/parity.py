"""Builder-side comparison of a trusted native worker and Python serving oracle."""
import argparse
import hashlib
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from server.live import create_app
from server.session_v8 import CK_SESSION_REQUEST_RAW_PROMPT, SessionV8
from version.v8.scripts.test_serve_localhost_e2e import _parse_sse, _validate_stream


def measure(client, body):
    response = client.post("/v1/responses", json=body)
    response.raise_for_status()
    if body["stream"]:
        _, text, _, result = _validate_stream(_parse_sse(response.text))
    else:
        result = response.json()
        text = result["output_text"]
    return dict(status=result["status"], output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                input_tokens=result["usage"]["input_tokens"], output_tokens=result["usage"]["output_tokens"])


def compare(oracle, worker, model):
    cases = {
        "question": "What is 8 plus 7?",
        "length": "Write two sentences about CPUs.",
        "follow_up": [
            {"role": "user", "content": "What is 8 plus 7?"},
            {"role": "assistant", "content": "8 plus 7 equals 15."},
            {"role": "user", "content": "Now add 5 to that result. Answer with just the number."},
        ],
    }
    failed = False
    for name, prompt in cases.items():
        baseline = None
        for stream in (False, True):
            body = dict(model=model, input=prompt, stream=stream, temperature=0,
                        max_output_tokens=4 if name == "length" else 24)
            expected = measure(oracle, body)
            actual = measure(worker, body)
            if baseline is None:
                baseline = expected
            passed = expected == actual == baseline
            failed |= not passed
            print(json.dumps(dict(case=name, stream=stream, python=expected,
                                  native=actual, passed=passed)), flush=True)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    capacity = json.loads((bundle / "layout_decode.json").read_text())["config"]["context_length"]
    session = SessionV8.open(bundle, context_length=capacity, num_threads=args.threads)
    try:
        app = create_app(session, model="local", context_length=capacity, temperature=0,
                         chat_template=(bundle / "chat_template.jinja").read_text(),
                         flags=CK_SESSION_REQUEST_RAW_PROMPT, stats=False)
        with TestClient(app) as oracle, httpx.Client(
                base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=180) as worker:
            return compare(oracle, worker, "local")
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
