"""Builder-side comparison of a trusted native worker and Python serving oracle."""
import argparse
import hashlib
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from server.batch_http import Batch2HTTPOwner
from server.live import create_app
from server.serving_bundle import runtime_auto_bos_token, runtime_renderer_tokens
from server.session_v8 import CK_SESSION_REQUEST_RAW_PROMPT, SessionV8
from version.v8.scripts.ck_chat_completions_v8 import add_chat_completions_route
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


def measure_chat(client, body):
    prompt = body["input"]
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    request = dict(model=body["model"], messages=messages, temperature=0,
                   max_tokens=body["max_output_tokens"], stream=body["stream"])
    if body["stream"]:
        request["stream_options"] = {"include_usage": True}
    response = client.post("/v1/chat/completions", json=request)
    response.raise_for_status()
    if body["stream"]:
        lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        if lines.pop() != "[DONE]":
            raise ValueError("missing Chat completion marker")
        tail = json.loads(lines.pop())
        usage = tail["usage"]
        chunks = [json.loads(line) for line in lines]
        if tail["choices"] or any(item["id"] != tail["id"] for item in chunks):
            raise ValueError("inconsistent Chat stream")
        choices = [item["choices"][0] for item in chunks]
        text = "".join(choice["delta"].get("content") or "" for choice in choices)
        finish = choices[-1]["finish_reason"]
    else:
        result = response.json()
        usage = result["usage"]
        choice = result["choices"][0]
        text = choice["message"]["content"]
        finish = choice["finish_reason"]
    return dict(status={"stop": "completed", "length": "incomplete"}[finish],
                output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"])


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
            for api, run in (("responses", measure), ("chat", measure_chat)):
                expected = run(oracle, body)
                actual = run(worker, body)
                if baseline is None:
                    baseline = expected
                passed = expected == actual == baseline
                failed |= not passed
                print(json.dumps(dict(api=api, case=name, stream=stream, python=expected,
                                      native=actual, passed=passed)), flush=True)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-replay-bytes", type=int,
                        help="compare with Python batch2 decode replay using this arena budget")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    capacity = json.loads((bundle / "layout_decode.json").read_text())["config"]["context_length"]
    session = SessionV8.open(bundle, context_length=capacity, num_threads=args.threads)
    batch = None
    try:
        if args.batch_replay_bytes is not None:
            batch = Batch2HTTPOwner(session, max_extra_bytes=args.batch_replay_bytes,
                                    max_prompt_tokens=capacity,
                                    stop_ids=session.generated_stop_ids(),
                                    decode_replay_chunk_tokens=1, mixed_one_row=True)
        app = create_app(session, model="local", context_length=capacity, temperature=0,
                         renderer_tokens=runtime_renderer_tokens(bundle),
                         auto_bos_token_text=runtime_auto_bos_token(bundle),
                         chat_template=(bundle / "chat_template.jinja").read_text(),
                         flags=CK_SESSION_REQUEST_RAW_PROMPT, stats=False,
                         batch_http=batch, extra_route_registrar=add_chat_completions_route)
        with TestClient(app) as oracle, httpx.Client(
                base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=180) as worker:
            return compare(oracle, worker, "local")
    finally:
        if batch is not None:
            batch.close()
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
