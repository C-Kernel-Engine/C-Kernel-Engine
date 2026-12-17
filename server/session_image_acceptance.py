"""Replay a fixed image intervention through the CLI, REPL, session and HTTP."""

import argparse
import base64
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import Request, urlopen

from .session_http import SessionServer
from .session_image import ImageEncoder
from .session_v8 import SessionV8, stop_reason_name


def check(decoder, encoder, fixture):
    system = fixture.get("system")
    width, height = fixture.get("width", 56), fixture.get("height", 56)
    prompt_tokens = fixture.get("prompt_tokens", 25)

    def pixels(case):
        columns = case["columns"] if "columns" in case else [case["rgb"]]
        if not columns or width % len(columns) or any(len(rgb) != 3 for rgb in columns):
            raise ValueError("expected equal-width RGB columns")
        row = b"".join(bytes(rgb) * (width // len(columns)) for rgb in columns)
        return f"P6\n{width} {height}\n255\n".encode() + row * height

    with TemporaryDirectory() as folder:
        path = Path(folder) / "input.ppm"
        for case in fixture["cases"]:
            prompt = case.get("prompt") or fixture["prompt"]
            path.write_bytes(pixels(case))
            command = [
                sys.executable,
                "-S",
                "-m",
                "server.session_image",
                str(decoder),
                str(encoder),
                str(path),
                "--max-tokens",
                "8",
            ]
            if system is not None:
                command.extend(["--system", system])
            for mode in ("cli", "repl"):
                args = command + (["--prompt", prompt] if mode == "cli" else [])
                result = subprocess.run(
                    args, input=prompt + "\n/exit\n", capture_output=True, text=True, timeout=900, check=True
                )
                if result.stdout.splitlines()[0].removeprefix("> ") != case["answer"]:
                    raise ValueError(f"{mode} mismatch: {result.stdout}")
    with closing(ImageEncoder(encoder, decoder)) as enc, closing(SessionV8.open(decoder)) as session:
        with SessionServer(session, "image", encoder=enc) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for case in fixture["cases"]:
                    prompt = case.get("prompt") or fixture["prompt"]
                    image = pixels(case)
                    emitted = []
                    result = enc.generate(
                        session, system, prompt, image, 8, lambda token, piece: emitted.append((token, piece))
                    )
                    if (
                        [t for t, _ in emitted] != case["ids"]
                        or "".join(piece for _, piece in emitted) != case["answer"]
                        or result["prompt_tokens"] != prompt_tokens
                        or stop_reason_name(result["stop_reason"]) != "eos"
                    ):
                        raise ValueError(f"unexpected session result: {result} {emitted}")
                    url = "data:image/x-portable-pixmap;base64," + base64.b64encode(image).decode()
                    parts = [
                        {"type": "image_url", "image_url": {"url": url}},
                        {"type": "text", "text": prompt},
                    ]
                    body = {
                        "messages": [
                            {"role": "user", "content": parts},
                        ],
                        "temperature": 0,
                        "max_tokens": 8,
                    }
                    if system is not None:
                        body["messages"].insert(0, {"role": "system", "content": system})
                    req = Request(
                        f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                        json.dumps(body).encode(),
                        {"Content-Type": "application/json"},
                    )
                    with urlopen(req, timeout=900) as response:
                        answer = json.load(response)
                    choice = answer["choices"][0]
                    if (
                        choice["message"]["content"] != case["answer"]
                        or choice["finish_reason"] != "stop"
                        or answer["usage"]["prompt_tokens"] != prompt_tokens
                    ):
                        raise ValueError(f"unexpected HTTP answer: {answer}")
                    print(json.dumps({"status": "passed", "answer": case["answer"], "tokens": case["ids"]}))
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("decoder", "encoder", "fixture"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    check(args.decoder, args.encoder, json.loads(args.fixture.read_text()))
