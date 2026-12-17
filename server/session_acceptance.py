"""Compare native CLI, REPL, session and HTTP with a pinned prompt fixture."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import Request, urlopen

from .session_http import SessionServer
from .session_v8 import SessionV8, stop_reason_name


def check(bundle, fixture):
    prompt = fixture["prompt"]
    limit = fixture.get("max_tokens", 16)
    reason = fixture.get("stop_reason", "eos")
    finish = {"eos": "stop", "token_limit": "length"}[reason]
    cli = Path(__file__).resolve().parents[1] / "build/ck-cli-v8"
    command = [str(cli), "--bundle", str(bundle), "--temperature", "0", "--max-tokens", str(limit)]
    system = fixture.get("system")
    messages = [{"role": "user", "content": prompt}]
    if system:
        command.extend(["--system", system])
        messages.insert(0, {"role": "system", "content": system})
    with TemporaryDirectory() as directory:
        trace = Path(directory) / "trace.json"
        for mode in ("cli", "repl"):
            args = command + ["--token-trace-json", str(trace)]
            if mode == "cli":
                args.extend(["--prompt", prompt])
            run = subprocess.run(args, input=prompt + "\n/exit\n", text=True, capture_output=True,
                                 timeout=600, check=True)
            if fixture["answer"] not in run.stdout or "Template: generated" not in run.stdout:
                raise ValueError(f"{mode} answer or template mismatch: {run.stdout[-500:]}")
            info = json.loads(trace.read_text())
            trace.unlink()
            if (info["prompt_tokens"] != len(fixture["ids"]) or info["stop_reason"] != reason
                    or info["token_ids"] != fixture["output"]):
                raise ValueError(f"{mode} trace mismatch: {info}")
    with closing(SessionV8.open(bundle)) as session:
        rendered = session.format_chat(system, prompt)
        if rendered != fixture["rendered"]:
            raise ValueError("generated chat bytes differ from reference")
        ids = session.encode_ids(rendered)
        if ids != fixture["ids"]:
            raise ValueError(f"tokenizer mismatch: {ids}")
        tokens, pieces = [], []

        def collect(token, piece):
            tokens.append(token)
            pieces.append(piece)

        result = session.generate(system, prompt, temperature=0, top_p=1, max_tokens=limit,
                                  on_token=collect)
        if (tokens != fixture["output"] or stop_reason_name(result["stop_reason"]) != reason
                or result["prompt_tokens"] != len(ids)):
            raise ValueError(f"session mismatch: {result}, {tokens}")
        with SessionServer(session, bundle.name) as server:
            thread = Thread(target=server.handle_request, daemon=True)
            server.timeout = 15
            thread.start()
            request = Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                              json.dumps({"messages": messages,
                                          "max_tokens": limit}).encode(),
                              {"Content-Type": "application/json"})
            with urlopen(request, timeout=600) as response:
                body = json.load(response)
            thread.join()
            choice = body["choices"][0]
            if (choice["message"]["content"] != "".join(pieces)
                    or choice["message"]["content"].strip() != fixture["answer"]
                    or choice["finish_reason"] != finish or body["usage"]["prompt_tokens"] != len(ids)
                    or body["usage"]["completion_tokens"] != len(tokens)):
                raise ValueError(f"HTTP mismatch: {body}")
    print(json.dumps({"bundle": str(bundle), "status": "passed", **result}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    check(args.bundle, json.loads(args.fixture.read_text()))
