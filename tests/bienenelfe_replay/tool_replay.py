"""Local two-turn tool canary. No network, shell or real tool dispatch."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from server.live import _extract_tool_calls_from_text, _render_with_chat_templates

SCHEMA = dict(
    type="object",
    properties={"city": {"type": "string"}},
    required=["city"],
    additionalProperties=False,
)
TOOL = dict(
    type="function",
    function=dict(
        name="get_weather",
        description="Get the current weather in Celsius for a city.",
        parameters=SCHEMA,
    ),
)


def render(template, messages):
    body = SimpleNamespace(
        tools=[SimpleNamespace(model_dump=lambda: TOOL)], tool_choice="auto"
    )
    return _render_with_chat_templates(
        template, None, messages, body, tool_protocol="tagged_json"
    )


def parse(text):
    calls, error, detail = _extract_tool_calls_from_text(
        text, {"get_weather"}, tool_parameters={"get_weather": SCHEMA}
    )
    if (
        error
        or len(calls) != 1
        or json.loads(calls[0]["arguments"]) != {"city": "Heidelberg"}
    ):
        raise ValueError(f"unexpected weather request: {error} {detail}")
    return calls[0]


def replay(root, out):
    from tokenizers import Tokenizer
    from .runtime import Checkpoint, Decoder

    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    template = json.loads((root / "tokenizer_config.json").read_text())["chat_template"]
    messages = [
        dict(
            role="user",
            content="Use get_weather to find the current temperature in Heidelberg. Report it in Celsius.",
        )
    ]
    model = Checkpoint(root)

    def turn():
        text = render(template, messages)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        decoder = Decoder(model, out, len(ids) + 128)
        for token in ids[:-1]:
            decoder.step(token, False)
        answer = []
        token = ids[-1]
        for _ in range(128):
            token = int(decoder.step(token).argmax())
            if token in (127906, 127901):
                return tokenizer.decode(answer, skip_special_tokens=False)
            answer.append(token)
        raise ValueError("unterminated tool turn")

    call = parse(turn())
    messages.append(
        dict(
            role="assistant",
            content="",
            tool_calls=[
                dict(
                    id=call["call_id"],
                    type="function",
                    function=dict(name=call["name"], arguments=call["arguments"]),
                )
            ],
        )
    )
    result = dict(city="Heidelberg", temperature=17.25, unit="celsius")
    messages.append(
        dict(role="tool", tool_call_id=call["call_id"], content=json.dumps(result))
    )
    answer = turn()
    if "17.25" not in answer or "<tool_call>" in answer:
        raise ValueError(f"expected mock temperature in answer: {answer}")
    report = dict(
        status="PASS",
        protocol="tagged_json",
        name=call["name"],
        arguments=json.loads(call["arguments"]),
        mock=result,
        answer=answer,
    )
    (out / "tool.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(replay(args.checkpoint, args.output))
