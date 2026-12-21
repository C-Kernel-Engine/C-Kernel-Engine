"""Loopback OpenAI chat transport for the checked native sessions."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import math
import struct
import subprocess
import sys
import time
from contextlib import closing, contextmanager, nullcontext
from threading import Event, Thread
import uuid


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _object(items):
    result = dict(items)
    if len(items) != len(result):
        raise ValueError("duplicate JSON field")
    return result


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite argument")
    return number


def loads(text):
    return json.loads(text, object_pairs_hook=_object, parse_constant=_number, parse_float=_number)


class Worker:
    def __init__(self, bundle):
        self.harmony = (Path(bundle) / "harmony.json").is_file()
        self.chatml = (Path(bundle) / "chatml.json").is_file()
        if self.chatml and self.harmony:
            raise ValueError("conflicting session profiles")
        self.stop_tokens = (200002, 199999, 200012) if self.harmony else (2, 7) if self.chatml else (2,)
        self.vocab = 200019 if self.harmony else 64402 if self.chatml else 262144
        self.profile = "lfm2"
        if self.chatml:
            self.profile = loads((Path(bundle) / "chatml.json").read_text()).get("profile", "lfm2")
            if self.profile == "deepseek_v2_lite_chat":
                self.stop_tokens = (100001,)
                self.vocab = 100002
            elif self.profile == "glm4v_flash_text":
                self.stop_tokens = (151329, 151336, 151338)
                self.vocab = 151365
            elif self.profile == "lfm2_350m":
                self.vocab = 64400
            elif self.profile != "lfm2":
                raise ValueError("unknown chat profile")
        self.process = subprocess.Popen(
            ["./ck-chat", "--worker"], cwd=bundle, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.reader = self.process.stdout
        self.writer = self.process.stdin
        try:
            self.capacity = int(self.reader.readline())
        except ValueError:
            self.close()
            raise RuntimeError("invalid checked session handshake") from None

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.writer.close()
        self.reader.close()
        self.process.wait()

    def encode(self, text, *, prompt=False):
        if not isinstance(text, str) or "\0" in text:
            raise ValueError("expected UTF-8 text")
        data = text.encode()
        if len(data) > 1048576:
            raise ValueError("text too long")
        if prompt and not (self.harmony or self.chatml):
            raise ValueError("not a Harmony session")
        command = "P" if prompt else "E"
        self.writer.write(f"{command} {len(data)}\n".encode() + data)
        self.writer.flush()
        count, *ids = map(int, self.reader.readline().split())
        if count != len(ids):
            raise ValueError("text exceeds tokenizer bounds")
        return ids

    def generate(self, ids, limit):
        if (
            not ids
            or not 1 <= limit <= self.capacity - len(ids) + 1
            or any(type(t) != int or not 0 <= t < self.vocab for t in ids)
        ):
            raise ValueError("invalid native session input")
        self.writer.write(f"G {len(ids)} {limit}\n".encode() + struct.pack(f"={len(ids)}i", *ids))
        self.writer.flush()
        reused = self.last_reused = int(self.reader.readline())
        print(f"prompt={len(ids)} reused={reused} limit={limit}", file=sys.stderr, flush=True)
        for i in range(limit):
            token, length = map(int, self.reader.readline().split())
            data = self.reader.read(length)
            if len(data) != length:
                raise RuntimeError("short token frame")
            if token < 1000 or i % 32 == 0:
                print(
                    f"generated={i + 1} control={token if token < 1000 else '-'}",
                    file=sys.stderr,
                    flush=True,
                )
            yield token, data
            if token in self.stop_tokens:
                break


def call_identity(message):
    # Some clients reserialize arguments. Whitespace is immaterial, but tool
    # identity, order, argument types, keys and values must all agree.
    return [
        (call["id"], call["type"], call["function"]["name"], dumps(loads(call["function"]["arguments"])))
        for call in message.get("tool_calls", [])
    ]


class SingleTurnChat:
    """Single user turn. The C worker owns template formatting and tokenization."""

    def __init__(self, worker, model):
        self.worker = worker
        self.model = model

    def prepare(self, body):
        if (not isinstance(body, dict) or body.get("model") != self.model
                or body.keys() - {"model", "messages", "max_tokens", "temperature", "stream"}
                or body.get("temperature", 0) != 0):
            raise ValueError("expected greedy text generation")
        messages = body.get("messages")
        if not isinstance(messages, list) or len(messages) != 1:
            raise ValueError("expected a single user turn")
        message = messages[0]
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] != "user" or not message["content"]):
            raise ValueError("expected a user message")
        ids = self.worker.encode(message["content"], prompt=True)
        remaining = self.worker.capacity - len(ids) + 1
        limit = body.get("max_tokens", min(128, remaining))
        if type(limit) is not int or not 1 <= limit <= remaining:
            raise ValueError("generation exceeds context")
        return ids, limit, ()

    def finish(self, body, ids, names, output):
        ended = bool(output and output[-1][0] in self.worker.stop_tokens)
        text = b"".join(piece for _, piece in (output[:-1] if ended else output)).decode(
            errors="strict" if ended else "replace")
        return dict(role="assistant", content=text), "stop" if ended else "length"


class HarmonyChat(SingleTurnChat):
    def finish(self, body, ids, names, output):
        pieces = []
        visible = False
        for i, (token, data) in enumerate(output):
            if token == 200012:
                raise ValueError("tool calls unsupported")
            if token in (200002, 199999):
                if not visible:
                    raise ValueError("no final message")
                return dict(role="assistant", content=b"".join(pieces).decode()), "stop"
            if token >= 199998:
                visible = (token == 200008 and i >= 2 and
                           output[i-2][0] == 200005 and output[i-1][0] == 17196)
            elif visible:
                pieces.append(data)
        return dict(role="assistant", content=b"".join(pieces).decode(errors="replace")), "length"


class Chat:
    def __init__(self, worker, model):
        self.worker = worker
        self.model = model
        self.history = None

    def prepare(self, body):
        if not isinstance(body, dict) or body.get("model") != self.model:
            raise ValueError("unknown model")
        if (
            body.keys()
            - {
                "model",
                "stream",
                "messages",
                "max_tokens",
                "temperature",
                "tools",
                "tool_choice",
                "stream_options",
                "reasoning_effort",
            }
            or body.get("temperature", 0) != 0
            or body.get("tool_choice", "auto") != "auto"
        ):
            raise ValueError("only greedy automatic tool selection supported")
        tools = body.get("tools", [])
        if not isinstance(tools, list):
            raise ValueError("expected tool list")
        names = set()
        for tool in tools:
            name = tool["function"]["name"]
            if tool["type"] != "function" or not re.fullmatch(r"[\w.-]{1,128}", name) or name in names:
                raise ValueError("invalid tool")
            names.add(name)
        effort = body.get("reasoning_effort", "low")
        if effort not in ("low", "high", "max"):
            raise ValueError("invalid effort")
        messages = body["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("missing messages")
        enc = self.worker.encode
        ids = [1]
        first = True
        pending = []
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                raise ValueError("invalid message")
            role = msg["role"]
            content = msg.get("content")
            if pending and role != "tool":
                raise ValueError("missing tool output")
            if role == "system" and i == 0:
                ids.extend([17, *enc(content), 18])
            elif role == "user":
                if first:
                    if tools:
                        ids.extend([5, *enc(dumps(tools)), 6])
                    ids.extend([36, *enc(dumps({"reasoning_effort": effort})), 37])
                    first = False
                ids.extend([3, *enc(content), 4])
            elif role == "assistant" and not first:
                if content is not None:
                    ids.extend(enc(content))
                for call in msg.get("tool_calls", []):
                    f = call["function"]
                    if f["name"] not in names:
                        raise ValueError("unavailable tool")
                    if (
                        call.get("type") != "function"
                        or not isinstance(call["id"], str)
                        or not call["id"]
                        or call["id"] in pending
                    ):
                        raise ValueError("invalid tool identity")
                    args = loads(f["arguments"])
                    if not isinstance(args, dict):
                        raise ValueError("invalid arguments")
                    pending.append(call["id"])
                    ids.extend([9, *enc(f["name"]), 32, *enc(dumps(args))])
                ids.append(2)
                if self.history:
                    policy, prior, response, full = self.history
                    if (
                        (dumps(tools), effort) == policy
                        and messages[:i] == prior
                        and call_identity(msg) == call_identity(response)
                        and (content or "") == (response.get("content") or "")
                    ):
                        ids = full.copy()
            elif role == "tool" and pending and msg["tool_call_id"] == pending.pop(0):
                ids.extend([7, *enc(content), 8])
            else:
                raise ValueError("unexpected message role or tool id")
        if first or pending or role not in ("user", "tool"):
            raise ValueError("expected user or completed tool results")
        limit = body.get("max_tokens", 128)
        if type(limit) != int or not 1 <= limit <= self.worker.capacity - len(ids) + 1:
            raise ValueError("context overflow")
        return ids, limit, names

    def finish(self, body, ids, names, output):
        message, reason = parse_output(output, names)
        if reason == "tool_calls":
            policy = (dumps(body.get("tools", [])), body.get("reasoning_effort", "low"))
            self.history = (policy, body["messages"], message, ids + [t for t, _ in output])
        else:
            self.history = None
        return message, reason


def parse_output(output, names):
    text = bytearray()
    calls = []
    think = False
    field = None
    stop = False
    for token, piece in output:
        if token == 2:
            if think:
                raise ValueError("unclosed reasoning")
            stop = True
            break
        if token == 34 and not think and not field:
            think = True
        elif token == 35 and think:
            think = False
        elif token == 34:
            raise ValueError("nested reasoning")
        elif think:
            continue
        elif token == 9:
            if field == "name":
                raise ValueError("missing arguments")
            calls.append([bytearray(), bytearray()])
            field = "name"
        elif token == 32 and field == "name":
            field = "args"
        elif token < 1000:
            raise ValueError("unexpected control token")
        elif field:
            calls[-1][int(field == "args")].extend(piece)
        else:
            text.extend(piece)
    message = {"role": "assistant", "content": text.decode()}
    if calls:
        if not stop:
            raise ValueError("truncated call")
        message["tool_calls"] = []
        for name, args in calls:
            name = name.decode()
            params = loads(args.decode())
            if name not in names or not isinstance(params, dict):
                raise ValueError("invalid tool call")
            message["tool_calls"].append(
                dict(
                    id=uuid.uuid4().hex[:9],
                    type="function",
                    function=dict(name=name, arguments=dumps(params)),
                )
            )
        return message, "tool_calls"
    return message, "stop" if stop else "length"


@contextmanager
def keepalive(send, interval):
    """Maintain the SSE connection while native prefill blocks the request thread."""
    done = Event()

    def tick():
        while not done.wait(interval):
            try:
                send({"content": ""})
            except ConnectionError:
                return

    writer = Thread(target=tick, daemon=True)
    writer.start()
    try:
        yield
    finally:
        done.set()
        writer.join()


class Handler(BaseHTTPRequestHandler):
    heartbeat_seconds = 10

    def do_GET(self):
        if self.path != "/v1/models":
            return self.send_error(404)
        self.respond(
            200, dict(object="list", data=[dict(id=self.server.chat.model, object="model", owned_by="cke")])
        )

    def respond(self, status, data):
        raw = dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        chat = self.server.chat
        try:
            if (
                self.headers.get("Transfer-Encoding")
                or len(self.headers.get_all("Content-Length", [])) != 1
            ):
                raise ValueError("invalid length")
            n = int(self.headers["Content-Length"])
            if not 0 < n <= 1048576:
                raise ValueError("invalid length")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("expected application/json")
            body = loads(self.rfile.read(n).decode())
            ids, limit, names = chat.prepare(body)
            stream = body.get("stream", False)
            if type(stream) != bool:
                raise ValueError("invalid stream")
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            IndexError,
            RecursionError,
            OverflowError,
        ):
            return self.respond(400, {"error": {"message": "invalid chat request"}})
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, model=chat.model, created=int(time.time()))
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

        def send(delta, reason=None):
            frame = dict(
                **meta,
                object="chat.completion.chunk",
                choices=[dict(index=0, delta=delta, finish_reason=reason)],
            )
            self.wfile.write(("data: " + dumps(frame) + "\n\n").encode())

        try:
            if stream:
                send({"role": "assistant"})
            with keepalive(send, self.heartbeat_seconds) if stream else nullcontext():
                output = list(chat.worker.generate(ids, limit))
            msg, reason = chat.finish(body, ids, names, output)
            if stream:
                if msg["content"]:
                    send({"content": msg["content"]})
                for i, call in enumerate(msg.get("tool_calls", [])):
                    send({"tool_calls": [dict(index=i, **call)]})
                send({}, reason)
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.respond(
                    200,
                    dict(
                        **meta,
                        object="chat.completion",
                        choices=[dict(index=0, message=msg, finish_reason=reason)],
                        usage=dict(
                            prompt_tokens=len(ids),
                            completion_tokens=len(output),
                            total_tokens=len(ids) + len(output),
                        ),
                    ),
                )
        except ConnectionError:
            # Draining a started request keeps the worker aligned for the next client.
            return
        except (ValueError, RuntimeError, RecursionError) as exc:
            print(type(exc).__name__, str(exc), file=sys.stderr)
            if stream:
                self.wfile.write(b'data: {"error":{"message":"invalid native output"}}\n\n')
            else:
                self.respond(502, {"error": {"message": "invalid native output"}})


def session_chat(worker, model=None):
    if worker.harmony:
        return HarmonyChat(worker, model or "gpt-oss")
    if worker.chatml:
        return SingleTurnChat(worker, model or worker.profile)
    return Chat(worker, model or "nano")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--model")
    args = p.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as http:
        with closing(Worker(args.bundle)) as worker:
            http.chat = session_chat(worker, args.model)
            http.serve_forever()
