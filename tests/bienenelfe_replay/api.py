"""In-process Chat Completions replay using generated C and the released template."""

import argparse
import json
from pathlib import Path
from threading import Event

from fastapi.testclient import TestClient
from version.v8.scripts.ck_serve_v8 import create_app, CK_SESSION_REQUEST_RAW_PROMPT
from .tool_replay import TOOL

NAME = "Bienenelfe-Mini"


class GreedySession:
    """Single stream, deterministic, non-network fixture for the live server routes."""

    def __init__(self, root, out):
        from tokenizers import Tokenizer
        from .runtime import Checkpoint

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.model = Checkpoint(root)
        self.eos = set(
            json.loads((root / "generation_config.json").read_text())["eos_token_id"]
        )
        self.out = out
        self.cancelled = Event()
        self.turns = []

    def encode(self, prompt):
        return self.tokenizer.encode(prompt, add_special_tokens=False).ids

    def count_tokens(self, prompt):
        return len(self.encode(prompt))

    def cancel(self):
        self.cancelled.set()

    def close(self):
        self.cancel()

    def generate(
        self, system, user, *, max_tokens, temperature, on_token, flags=0, **kwargs
    ):
        if not flags & CK_SESSION_REQUEST_RAW_PROMPT or system or temperature != 0:
            raise ValueError("requires pre-rendered greedy prompt")
        self.cancelled.clear()
        ids = self.encode(user)
        from .runtime import Decoder

        decoder = Decoder(self.model, self.out, len(ids) + max_tokens)
        for token in ids[:-1]:
            if self.cancelled.is_set():
                raise RuntimeError("cancelled")
            decoder.step(token, False)
        token = ids[-1]
        answer = []
        for _ in range(max_tokens):
            if self.cancelled.is_set():
                raise RuntimeError("cancelled")
            token = int(decoder.step(token).argmax())
            if token in self.eos:
                break
            answer.append(token)
        else:
            raise ValueError("truncated turn")
        response = self.tokenizer.decode(answer, skip_special_tokens=False)
        self.turns.append(response)
        on_token(answer[-1] if answer else token, response)
        return dict(prompt_tokens=len(ids), generated_tokens=len(answer), stop_reason=1)


def round_trip(session, template):
    app = create_app(
        session,
        model=NAME,
        chat_template=template,
        chat_contract=dict(name="bienenelfe1", tool_protocol="tagged_json"),
        viz=False,
    )
    messages = [
        dict(
            role="user",
            content="Use get_weather to find the current temperature in Heidelberg. Report it in Celsius.",
        )
    ]
    with TestClient(app) as client:

        def turn():
            resp = client.post(
                "/v1/chat/completions",
                json=dict(
                    model=NAME,
                    messages=messages,
                    tools=[TOOL],
                    tool_choice="auto",
                    max_tokens=128,
                    temperature=0,
                    stream=False,
                ),
            )
            if resp.status_code != 200:
                raise RuntimeError(resp.text)
            return resp.json()["choices"][0]

        first = turn()
        msg = first["message"]
        calls = msg.get("tool_calls") or []
        if first["finish_reason"] != "tool_calls" or len(calls) != 1:
            raise ValueError(first)
        call = calls[0]
        fn = call["function"]
        if (
            not call["id"]
            or fn["name"] != "get_weather"
            or json.loads(fn["arguments"]) != {"city": "Heidelberg"}
        ):
            raise ValueError("unexpected tool call")
        messages.extend(
            [
                msg,
                dict(
                    role="tool",
                    tool_call_id=call["id"],
                    content=json.dumps(
                        dict(city="Heidelberg", temperature=17.25, unit="celsius")
                    ),
                ),
            ]
        )
        second = turn()
        if (
            second["finish_reason"] != "stop"
            or second["message"].get("tool_calls")
            or "17.25" not in second["message"]["content"]
        ):
            raise ValueError(second)
        return dict(request=fn, answer=second["message"]["content"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    session = GreedySession(args.root, args.out)
    result = round_trip(
        session,
        json.loads((args.root / "tokenizer_config.json").read_text())["chat_template"],
    )
    result["raw"] = session.turns
    print(result)
    (args.out / "api.json").write_text(json.dumps(result, indent=2))
