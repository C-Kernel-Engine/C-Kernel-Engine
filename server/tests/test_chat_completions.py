"""Chat Completions compatibility tests for local coding-agent clients."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "version" / "v8" / "scripts")
)

from ck_serve_v8 import create_app as _create_app


def create_app(*args, **kwargs):
    # Compatibility tests include a deliberate untemplated fake session.
    return _create_app(*args, allow_untemplated=True, **kwargs)


TOOL_TEMPLATE = """
{% for message in messages %}
{{ message.role }}:{{ message.content }}
{% for call in message.get('tool_calls', []) %}
CALL:{{ call.id }}:{{ call.function.name }}:{{ call.function.arguments | tojson }}
{% endfor %}
{% if message.get('tool_call_id') %}RESULT:{{ message.tool_call_id }}{% endif %}
{% endfor %}
{% for tool in tools or [] %}TOOL:{{ tool.name }}{% endfor %}
assistant:
"""


class FakeSession:
    def __init__(self, chunks=("hello",), *, stop_reason=1, error=None):
        self.chunks = list(chunks)
        self.stop_reason = stop_reason
        self.error = error
        self.last_prompt = None
        self.counted_prompt = None

    def count_tokens(self, prompt):
        self.counted_prompt = prompt
        return len(prompt.split())

    def generate(self, _system, prompt, *, on_token, **_kwargs):
        self.last_prompt = prompt
        for token_id, text in enumerate(self.chunks):
            on_token(token_id, text)
        if self.error:
            raise self.error
        return {
            "prompt_tokens": 7,
            "generated_tokens": len(self.chunks),
            "stop_reason": self.stop_reason,
            "prefill_time_ms": 2.0,
            "decode_time_ms": 3.0,
        }

    def cancel(self):
        pass

    def close(self):
        pass


def make_client(chunks=("hello",), **session_kwargs):
    session = FakeSession(chunks, **session_kwargs)
    app = create_app(
        session,
        model="qwen38-local",
        chat_template=TOOL_TEMPLATE,
        chat_contract={"name": "test", "tool_protocol": "bare_json"},
        viz=False,
    )
    return TestClient(app), session


def parse_chat_sse(text):
    rows = []
    for block in text.split("\n\n"):
        data = "\n".join(
            line[6:] for line in block.splitlines() if line.startswith("data: ")
        )
        if data:
            rows.append(data if data == "[DONE]" else json.loads(data))
    return rows


def tool_request(*, stream=False):
    return {
        "model": "qwen38-local",
        "messages": [{"role": "user", "content": "read the file"}],
        "stream": stream,
        "stream_options": {"include_usage": True} if stream else None,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_non_stream_text_completion_uses_responses_runtime():
    client, session = make_client(("hello", " world"))
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen38-local",
            "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "hello"},
            ],
            "max_tokens": 32,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"] == {
        "role": "assistant",
        "content": "hello world",
    }
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"] == {
        "prompt_tokens": 7,
        "completion_tokens": 2,
        "total_tokens": 9,
    }
    performance = data["cke_performance"]
    assert performance["prompt_tokens"] == 7
    assert performance["generated_tokens"] == 2
    assert performance["prefill_ms"] == 2.0
    assert performance["decode_ms"] == 3.0
    assert performance["request_total_ms"] >= 0.0
    assert performance["non_native_ms"] == max(
        0.0, round(performance["request_total_ms"] - performance["total_ms"], 3)
    )
    assert "system:be terse" in session.last_prompt
    assert "user:hello" in session.last_prompt


def test_non_stream_tool_call_and_result_history_preserve_call_id():
    client, session = make_client(
        ('{"name":"read_file","arguments":{"path":"README.md"}}',)
    )
    first = client.post("/v1/chat/completions", json=tool_request())
    assert first.status_code == 200
    choice = first.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "read_file"
    assert json.loads(call["function"]["arguments"]) == {"path": "README.md"}

    session.chunks = ["The file is a project README."]
    second_body = tool_request()
    second_body["messages"] = [
        {"role": "user", "content": "read the file"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [call],
        },
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": "CKE README contents",
        },
    ]
    second = client.post("/v1/chat/completions", json=second_body)
    assert second.status_code == 200
    assert second.json()["choices"][0]["message"]["content"].startswith("The file")
    assert f"CALL:{call['id']}:read_file" in session.last_prompt
    assert f"RESULT:{call['id']}" in session.last_prompt
    assert "tool:CKE README contents" in session.last_prompt


def test_streaming_tool_call_has_one_argument_stream_and_usage():
    client, _ = make_client(
        ('{"name":"read_file","arguments":{"path":"README.md"}}',)
    )
    response = client.post("/v1/chat/completions", json=tool_request(stream=True))
    assert response.status_code == 200
    rows = parse_chat_sse(response.text)
    assert rows[-1] == "[DONE]"
    chunks = [row for row in rows[:-1] if "error" not in row]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    tool_deltas = [
        choice["delta"]["tool_calls"][0]
        for row in chunks
        for choice in row["choices"]
        if choice["delta"].get("tool_calls")
    ]
    assert tool_deltas[0]["function"]["name"] == "read_file"
    arguments = "".join(
        delta["function"].get("arguments", "") for delta in tool_deltas
    )
    assert json.loads(arguments) == {"path": "README.md"}
    finishes = [
        choice["finish_reason"]
        for row in chunks
        for choice in row["choices"]
        if choice["finish_reason"] is not None
    ]
    assert finishes == ["tool_calls"]
    usage_rows = [row for row in chunks if not row["choices"]]
    assert usage_rows[0]["usage"]["total_tokens"] == 8
    terminal = next(
        row
        for row in chunks
        if row["choices"] and row["choices"][0]["finish_reason"] == "tool_calls"
    )
    performance = terminal["cke_performance"]
    assert performance["prompt_tokens"] == 7
    assert performance["generated_tokens"] == 1
    assert performance["prefill_ms"] == 2.0
    assert performance["decode_ms"] == 3.0
    assert performance["request_total_ms"] >= 0.0
    assert not any(
        choice["delta"].get("content")
        for row in chunks
        for choice in row["choices"]
    )


def test_chat_completions_rejects_lossy_or_unsupported_inputs():
    client, _ = make_client()
    base = {
        "model": "qwen38-local",
        "messages": [{"role": "user", "content": "hi"}],
    }
    for update, expected in (
        ({"n": 2}, "n=1"),
        ({"stop": ["END"]}, "stop"),
        ({"seed": 3}, "seed"),
        ({"chat_template_kwargs": {"unknown": True}}, "unknown"),
    ):
        response = client.post("/v1/chat/completions", json={**base, **update})
        assert response.status_code == 422
        assert expected in response.json()["detail"]

    unknown = client.post(
        "/v1/chat/completions",
        json={
            **base,
            "messages": [{"role": "tool", "tool_call_id": "missing", "content": "x"}],
        },
    )
    assert unknown.status_code == 400
    assert "unknown tool_call_id" in unknown.json()["detail"]


def test_named_tool_result_matches_its_call_id():
    from ck_chat_completions_v8 import _responses_input
    from server.schemas.chat import CreateChatCompletionRequest

    base = {"model": "qwen38-local", "messages": [
        {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
            "function": {"name": "view_file", "arguments": '{"AbsolutePath":"/tmp/x"}'}}]},
        {"role": "tool", "name": "view_file", "tool_call_id": "call_1", "content": "contents"},
    ]}
    items = _responses_input(CreateChatCompletionRequest.model_validate(base))
    assert items[-1] == {"type": "function_call_output", "call_id": "call_1", "output": "contents"}

    base["messages"][-1]["name"] = "run_command"
    with pytest.raises(Exception, match="does not match tool_call_id"):
        _responses_input(CreateChatCompletionRequest.model_validate(base))

    base["messages"][-1] = {"role": "user", "name": "someone", "content": "x"}
    with pytest.raises(Exception, match="supported only for tool results"):
        _responses_input(CreateChatCompletionRequest.model_validate(base))


def test_non_stream_runtime_failure_is_not_a_successful_completion():
    client, _ = make_client(error=RuntimeError("native failure"))
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen38-local",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert response.status_code == 500
    assert "native failure" in response.json()["detail"]


def test_chat_rejects_output_budget_larger_than_loaded_context():
    session = FakeSession()
    app = create_app(
        session,
        model="qwen38-local",
        context_length=16384,
        chat_template=TOOL_TEMPLATE,
        chat_contract={"name": "test"},
        viz=False,
    )
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen38-local",
            "messages": [{"role": "user", "content": "read the file"}],
            "max_tokens": 32768,
        },
    )
    assert response.status_code == 400
    assert "loaded context capacity 16384" in response.json()["detail"]
    assert session.last_prompt is None

    valid = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen38-local",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 32,
        },
    )
    assert valid.status_code == 200


def test_explicit_request_output_cap_accepts_large_client_upper_bound():
    class BudgetSession(FakeSession):
        seen_max_tokens = None

        def generate(self, system, prompt, *, on_token, **kwargs):
            self.seen_max_tokens = kwargs["max_tokens"]
            return super().generate(system, prompt, on_token=on_token, **kwargs)

    session = BudgetSession()
    app = create_app(
        session, model="qwen38-local", context_length=2048,
        chat_template=TOOL_TEMPLATE, request_output_cap=128, viz=False,
    )
    client = TestClient(app)
    response = client.post("/v1/chat/completions", json={
        "model": "qwen38-local", "messages": [{"role": "user", "content": "hello"}],
        "max_completion_tokens": 65535,
    })
    assert response.status_code == 200, response.text
    assert session.seen_max_tokens == 128
    direct = client.post("/v1/responses", json={
        "model": "qwen38-local", "input": "hello", "max_output_tokens": 65535,
    })
    assert direct.status_code == 200, direct.text
    assert direct.json()["max_output_tokens"] == 128
    assert client.get("/v1/cke/loaded-identity").status_code == 404

    with pytest.raises(ValueError, match="request_output_cap"):
        create_app(session, model="qwen38-local", context_length=128,
                   chat_template=TOOL_TEMPLATE, request_output_cap=128)


def test_chat_rejects_rendered_prompt_plus_output_overflow():
    session = FakeSession()
    session.count_tokens = lambda prompt: 120
    app = create_app(
        session,
        model="qwen38-local",
        context_length=128,
        chat_template=TOOL_TEMPLATE,
        chat_contract={"name": "test"},
        viz=False,
    )
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen38-local",
            "messages": [{"role": "user", "content": "read the file"}],
            "max_tokens": 16,
        },
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "rendered prompt has 120 tokens" in detail
    assert "at most 8 output tokens remain" in detail
    assert session.last_prompt is None


def test_models_advertise_loaded_context_and_default_output_budget():
    session = FakeSession()
    app = create_app(
        session,
        model="qwen38-local",
        context_length=262144,
        max_tokens=16384,
        viz=False,
    )
    model = TestClient(app).get("/v1/models/qwen38-local").json()
    assert model["cke_context_length"] == 262144
    assert model["cke_default_max_output_tokens"] == 16384


def test_duplicate_tool_output_rejected_before_generation():
    client, session = make_client()
    result = {"role": "tool", "tool_call_id": "call_1", "content": "contents"}
    body = tool_request()
    body["messages"] = [
        {"role": "assistant", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"README.md"}'},
        }]},
        result, result,
    ]
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 400
    assert "duplicate_call_output" in response.text
    assert session.last_prompt is None


@pytest.mark.parametrize("strict", [None, False, True])
def test_qwen_xml_chat_preserves_publisher_tool_json(strict):
    session = FakeSession(("hello",))
    app = create_app(
        session, model="qwen38-local", viz=False,
        chat_template="{% for tool in tools %}{{ tool | tojson }}{% endfor %}",
        tool_protocol="qwen_xml",
    )
    payload = tool_request()
    tool = payload["tools"][0]
    if strict is not None:
        tool["function"]["strict"] = strict
    response = TestClient(app).post("/v1/chat/completions", json=payload)
    assert response.status_code == 200, response.text
    assert session.last_prompt == json.dumps(tool, ensure_ascii=False)
