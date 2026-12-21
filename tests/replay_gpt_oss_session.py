"""Exercise a provisioned checked bundle through the native CLI, REPL and loopback transport."""

import argparse
from contextlib import closing
from http.client import HTTPConnection
from http.server import HTTPServer
import json
from pathlib import Path
import subprocess
from threading import Thread
import time

from server.checked_chat import Handler, session_chat, Worker


def verify(bundle, *, task="arithmetic"):
    cases = {
        "arithmetic": ("What is 2 + 3? Reply with one digit.", ("5", "2 + 3 = 5")),
        "capital": ("What is the capital of France? Reply with one word.", ("Paris", "Paris.")),
    }
    prompt, accepted = cases[task]
    limit = 96
    report = {}
    args = ["./ck-chat", "--tokens", str(limit)]
    for name, tail, data in (("cli", [prompt], None), ("repl", [], prompt + "\n/exit\n")):
        start = time.monotonic()
        output = subprocess.check_output(args + tail, cwd=bundle, input=data, text=True, timeout=1800)
        if output.strip() not in accepted:
            raise ValueError(f"{name} answer mismatch")
        report[name] = dict(seconds=time.monotonic() - start, answer=output.strip())
        print(name, report[name], flush=True)
    with closing(Worker(bundle)) as worker, HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.chat = session_chat(worker)
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        body = dict(model=server.chat.model, max_tokens=limit, messages=[dict(role="user", content=prompt)])
        start = time.monotonic()
        with closing(HTTPConnection(*server.server_address, timeout=1800)) as client:
            client.request(
                "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
            )
            response = client.getresponse()
            result = json.load(response)
        thread.join(timeout=10)
        choice = result["choices"][0]
        if (
            thread.is_alive()
            or response.status != 200
            or choice["finish_reason"] != "stop"
            or choice["message"]["content"].strip() != report["cli"]["answer"]
            or report["repl"]["answer"] != report["cli"]["answer"]
        ):
            raise ValueError("server answer mismatch")
        report["http"] = dict(
            seconds=time.monotonic() - start, answer=report["cli"]["answer"], usage=result["usage"]
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--task", choices=("arithmetic", "capital"), default="arithmetic")
    print(json.dumps(verify(**vars(parser.parse_args()))))
