"""Single-turn loopback transport for the generated v8 text session (stdlib only)."""

import argparse
from contextlib import closing, ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

from .session_v8 import (
    CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION, SessionError, SessionV8, stop_reason_name,
)


def complete(session, model, body, encoder=None):
    """Keep rendering, tokenization, sampling and stopping in the native session."""
    if not isinstance(body, dict) or body.keys() - {"model", "messages", "max_tokens", "temperature", "stream"}:
        raise ValueError("unsupported request fields")
    if body.get("model", model) != model or body.get("stream", False) is not False:
        raise ValueError("expected a non-streaming request for the loaded model")
    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) not in (1, 2):
        raise ValueError("expected optional system and one user message")
    image = None
    for role, message in zip(("system", "user")[-len(messages):], messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] != role:
            raise ValueError("invalid message")
        text = message["content"]
        if role == "user" and isinstance(text, list) and encoder is not None:
            from .session_image import image_parts
            image, text = image_parts(text)
        if not isinstance(text, str) or not text.strip() or "\0" in text:
            raise ValueError("invalid message text")
    system = messages[0]["content"] if len(messages) == 2 else None
    user = text
    limit = body.get("max_tokens", 64)
    if type(limit) is not int or not 1 <= limit <= 4096 or body.get("temperature", 0) != 0:
        raise ValueError("requires max_tokens 1..4096 and temperature zero")
    output = []
    if system and session.format_chat(system, user) == session.format_chat(None, user):
        raise ValueError("system prompt was not applied")
    def collect(token, piece):
        output.append(piece)

    if image is not None:
        result = encoder.generate(session, system, user, image, limit, collect)
    else:
        result = session.generate(system, user, max_tokens=limit, temperature=0.0, top_p=1.0,
                                  flags=CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION, on_token=collect)
    reason = stop_reason_name(result["stop_reason"])
    if reason not in ("eos", "token_limit"):
        raise RuntimeError("generation interrupted")
    prompt, completion = result["prompt_tokens"], result["generated_tokens"]
    return {
        "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(output)},
                     "finish_reason": "stop" if reason == "eos" else "length"}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                  "total_tokens": prompt + completion},
    }


class SessionServer(HTTPServer):
    def __init__(self, session, model, port=0, encoder=None):
        self.encoder = encoder
        self.session = session
        self.model = model
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        if "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) != 1:
            return self.send_error(400)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 1024 * 1024:
                return self.send_error(413)
            data = self.rfile.read(size)
            if len(data) != size:
                return self.send_error(400)
            body = json.loads(data.decode())
            result = complete(self.server.session, self.server.model, body, self.server.encoder)
        except (ValueError, RecursionError):
            return self.send_error(400)
        except SessionError:
            return self.send_error(422)
        except RuntimeError:
            return self.send_error(500)
        payload = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--encoder", type=Path)
    args = parser.parse_args()
    with ExitStack() as stack:
        session = stack.enter_context(closing(SessionV8.open(args.bundle)))
        encoder = None
        if args.encoder:
            from .session_image import ImageEncoder
            encoder = stack.enter_context(closing(ImageEncoder(args.encoder, args.bundle)))
        with SessionServer(session, args.bundle.resolve().name, args.port, encoder) as http:
            http.serve_forever()
