"""Asset-backed release smoke through both public launch commands on a Linux CPU."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import time

import requests

RUNNER = Path(__file__).resolve().parents[1] / "version/v8/scripts/cks-v8-run"
PROMPTS = ("What is the capital of France?", "What is 2+2?")
ANSWERS = ("The capital of France is Paris.", "2 + 2 = 4")


def exercise(base):
    for index, stream in ((0, False), (1, True), (0, True)):
        response = requests.post(
            base + "chat/completions",
            json=dict(
                model="zaya",
                messages=[dict(role="user", content=PROMPTS[index])],
                temperature=0,
                max_tokens=12,
                stream=stream,
            ),
            timeout=180,
        )
        response.raise_for_status()
        if stream:
            parts = []
            for event in response.text.splitlines():
                if event.startswith("data: {"):
                    for choice in json.loads(event[6:])["choices"]:
                        parts.append(choice["delta"].get("content") or "")
            assert "data: [DONE]" in response.text
            text = "".join(parts)
        else:
            text = response.json()["choices"][0]["message"]["content"]
        assert text.strip() == ANSWERS[index], repr(text)
    for options, code in (({"temperature": 1}, 400), ({"max_output_tokens": 600}, 400), ({}, 200)):
        response = requests.post(
            base + "responses", json=dict(model="zaya", input=PROMPTS[1], **options), timeout=180
        )
        assert response.status_code == code, response.text
        if code == 200:
            assert response.json()["status"] == "completed" and ANSWERS[1] in response.text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    common = [args.checkpoint, "--runtime", "zaya", "--context-len", "256", "--max-tokens", "12"]
    run = args.output / "repl"
    result = subprocess.run(
        [RUNNER, "run", *common, "--run", run, "--generate-visualizer"],
        input="\n".join((*PROMPTS, "/exit", "")),
        capture_output=True,
        text=True,
        timeout=600,
    )
    (args.output / "repl.log").write_text(result.stdout + "\n" + result.stderr)
    result.check_returncode()
    for answer in ANSWERS:
        assert answer in result.stdout, answer
    for folder in (run, run / "markov", next(run.glob("prefill-*"))):
        for name in ("generated.c", "call.json", "layout.json", "ir_report.html"):
            assert (folder / name).stat().st_size > 0, folder / name
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1/"
    with (args.output / "server.log").open("w") as log:
        server = subprocess.Popen(
            [RUNNER, "serve", *common, "--run", args.output / "serve", "--port", str(port)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 600
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    response = requests.get(base + "models", timeout=5)
                except requests.ConnectionError:
                    time.sleep(1)
                    continue
                response.raise_for_status()
                assert response.json()["data"][0]["id"] == "zaya"
                break
            else:
                raise RuntimeError("server did not start, inspect server.log")
            exercise(base)
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    print("PASS: REPL, generated artifacts, model discovery, HTTP, SSE, sampling and context admission")


if __name__ == "__main__":
    main()
