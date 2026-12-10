"""Optional live DR-Tulu2 text and offline-tool acceptance."""

import json
import os
from urllib.request import Request, urlopen

import pytest


def _text_cases():
    for n in range(12):
        label = f"BENCH-{n + 1:02}"
        count = 37 + n * 13
        yield (
            f"This is a fictional robotics log. {label} has {count} verified encoder ticks. "
            f"BENCH-OTHER has {count + 42} ticks. How many verified encoder ticks does {label} have? "
            "Answer with only the integer from the log.",
            str(count),
        )
    for n in range(4):
        old, new = 91 + n, 207 + n * 17
        yield (
            f"Fictional lab log: revision 1 gives calibration count {old}. Revision 2 supersedes "
            "revision 1 and gives calibration count "
            f"{new}. What is the current calibration count? Answer only the integer.",
            str(new),
        )
    for n in range(4):
        yield (
            f"Fictional lab log: arm UNIT-{n + 1} has a wrist camera and a gripper. "
            "No motor temperature was recorded. What is its motor temperature? "
            "If not recorded, answer exactly UNKNOWN. Otherwise answer the temperature.",
            "UNKNOWN",
        )


@pytest.fixture
def chat():
    url = os.environ.get("CK_DR_TULU2_HTTP_URL")
    if not url:
        pytest.skip("start a pinned server and set CK_DR_TULU2_HTTP_URL")
    model = os.environ.get("CK_DR_TULU2_HTTP_MODEL", "dr-tulu2-4b")

    def request(messages, *, limit=40, **options):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": limit,
            "chat_template_kwargs": {"enable_thinking": False},
            **options,
        }
        req = Request(
            url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=120) as response:
            return json.load(response)["choices"][0]

    return request


@pytest.mark.parametrize(("prompt", "expected"), list(_text_cases()))
def test_short_text(chat, prompt, expected):
    choice = chat([{"role": "user", "content": prompt}])
    assert choice["finish_reason"] == "stop"
    assert (choice["message"]["content"] or "").strip() == expected


def test_offline_search_and_repeat(chat):
    tools = [{"type": "function", "function": {
        "name": "search",
        "description": "Look up a term in the offline index.",
        "parameters": {
            "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
        },
    }}]
    plain = [{"role": "user", "content": "What is 17 plus 25? Give just the number."}]
    first = chat(plain, limit=96)
    assert first["finish_reason"] == "stop"
    assert first["message"]["content"].strip() == "42"

    query = [{"role": "user", "content": "Call search once to find Lake Merin's maximum depth. Then answer in meters."}]
    choice = chat(query, limit=96, tools=tools)
    assert choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    calls = message["tool_calls"]
    assert len(calls) == 1
    call = calls[0]
    assert call["function"]["name"] == "search"
    assert "merin" in json.loads(call["function"]["arguments"])["query"].lower()

    continuation = query + [
        {"role": "assistant", "content": message["content"] or "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": call["id"],
         "content": "Offline reference: Lake Merin's maximum depth is 163 meters."},
    ]
    answer = chat(continuation, limit=96, tools=tools)
    assert answer["finish_reason"] == "stop"
    assert "163 meters" in answer["message"]["content"]
    assert not answer["message"].get("tool_calls")
    repeat = chat(plain, limit=96)
    assert repeat["finish_reason"] == "stop"
    assert repeat["message"]["content"] == first["message"]["content"]
