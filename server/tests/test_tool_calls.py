"""Structured tool-call tests for ck_serve_v8.create_app."""
from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "version" / "v8" / "scripts"))

from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from ck_serve_v8 import create_app as _create_app, CK_SESSION_REQUEST_RAW_PROMPT
from server.schemas.streaming import ResponseStreamEvent


def create_app(*args, **kwargs):
    # Legacy protocol fixtures intentionally exercise the untemplated path.
    return _create_app(*args, allow_untemplated=True, **kwargs)

# Reuse inline Qwen3 contract from test_live_app
QWEN3_CONTRACT = {
    "name": "qwen3",
    "tool_protocol": "bare_json",
    "turn_prefix": "<|im_start|>{role}\n",
    "turn_suffix": "<|im_end|>\n",
    "assistant_generation_prefix": "<|im_start|>assistant\n",
    "role_labels": {"system": "system", "user": "user", "assistant": "assistant"},
    "system_prompt_mode": "dedicated_turn",
    "system_prompt_separator": "\n\n",
    "default_system_prompt": "",
    "inject_default_system_prompt": False,
    "force_bos_text_if_tokenizer_add_bos_false": "",
    "last_user_prefix": "",
    "last_user_prefix_suppression_markers": ["/no_think"],
    "thinking_mode_default": "visible",
    "assistant_generation_prefix_by_thinking_mode": {
        "visible": "<|im_start|>assistant\n",
        "suppressed": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    },
    "last_user_prefix_by_thinking_mode": {"visible": "", "suppressed": "/no_think\n"},
    "stop_text_markers": ["<|im_end|>"],
}

DUMMY_CHAT_TEMPLATES = {"tool_use": "tool jinja", "default": "default"}
STREAM_EVENT_ADAPTER = TypeAdapter(ResponseStreamEvent)
ROLE_AWARE_TEMPLATE = """
{% for message in messages %}
<{{ message.role }}>{{ message.content }}
{% for call in message.get('tool_calls', []) %}
CALL {{ call.id }} {{ call.function.name }} {{ call.function.arguments | tojson }}
{% endfor %}</{{ message.role }}>
{% endfor %}
"""


class FakeSession:
    def __init__(self, chunks=("hello",), *, timing=None):
        self.chunks = list(chunks)
        self.timing = dict(timing or {})
        self.cancel_called = False
        self.last_flags: int = 0
        self.last_user: str | None = None

    def generate(self, system, user, *, max_tokens, temperature, top_p, on_token, flags=0, stop_on_text=(), stop_at_eos=False):
        self.last_flags = flags
        self.last_user = user
        for i, text in enumerate(self.chunks):
            on_token(i, text)
        result = {"prompt_tokens": 1, "generated_tokens": len(self.chunks), "stop_reason": 1}
        result.update(self.timing)
        return result

    def cancel(self):
        self.cancel_called = True

    def close(self):
        pass


def iter_sse(text):
    events = []
    for block in text.split("\n\n"):
        event = "message"
        data_lines = []
        for line in block.strip("\n").splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: "):])
        if not data_lines:
            continue
        events.append((event, json.loads("\n".join(data_lines))))
    return events


def assert_valid_stream(events):
    assert [payload["sequence_number"] for _, payload in events] == list(
        range(len(events))
    )
    for event, payload in events:
        assert payload["type"] == event
        STREAM_EVENT_ADAPTER.validate_python(payload)


def test_tool_call_single_non_stream():
    session = FakeSession(chunks=('{"name":"get_weather","arguments":{"location":"Paris"}}',))
    client = TestClient(create_app(session, model="fake-model", chat_contract=QWEN3_CONTRACT, chat_templates=DUMMY_CHAT_TEMPLATES))
    resp = client.post("/v1/responses", json={
        "model": "fake-model",
        "input": "what is weather?",
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}],
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    # output should contain function_call
    fc = next(i for i in data["output"] if i["type"] == "function_call")
    assert fc["name"] == "get_weather"
    assert json.loads(fc["arguments"]) == {"location": "Paris"}


def test_dated_web_search_tool_type_reaches_unsupported_policy(monkeypatch):
    # Regression: the OpenAI dated wire type web_search_2025_08_26 must pass
    # schema validation and reach the explicit unsupported-tool 501 policy,
    # not be rejected earlier with a 422 from the discriminated union.
    #
    # The "reject before rendering" claim is made executable: with a chat
    # template configured (rendering would be possible), no Jinja rendering
    # runs and no model generation happens, for stream=false and stream=true
    # alike, and a mixed tool list that pairs a valid function tool with an
    # unsupported web-search tool fails the same way.
    import server.live as live

    class GuardedSession(FakeSession):
        def __init__(self):
            super().__init__(chunks=("must not run",))
            self.generate_calls = 0

        def generate(self, *args, **kwargs):
            self.generate_calls += 1
            raise AssertionError("model generation ran for an unsupported tool request")

    session = GuardedSession()
    render_calls: list[tuple] = []

    def _spy_render(*args, **kwargs):
        render_calls.append((args, kwargs))

    monkeypatch.setattr(live, "_render_with_chat_templates", _spy_render)

    client = TestClient(create_app(
        session,
        model="fake-model",
        chat_template="rendered: {{ messages | length }}",
    ))

    def _assert_unsupported(resp, tool_type):
        assert resp.status_code == 501, (tool_type, resp.text)
        error = resp.json()["error"]
        assert error["code"] == "unsupported_tool_type"
        assert tool_type in error["message"]

    for stream in (False, True):
        for tool_type in ("web_search", "web_search_2025_08_26"):
            _assert_unsupported(
                client.post("/v1/responses", json={
                    "model": "fake-model",
                    "input": "hi",
                    "stream": stream,
                    "tools": [{"type": tool_type, "external_web_access": True}],
                }),
                tool_type,
            )

    # A mixed list with one valid function tool plus one unsupported
    # web-search tool is rejected before generation as well, in both
    # streaming modes.
    mixed_tools = [
        {"type": "function", "name": "get_weather",
         "parameters": {"type": "object",
                        "properties": {"location": {"type": "string"}}}},
        {"type": "web_search_2025_08_26", "external_web_access": True},
    ]
    for stream in (False, True):
        _assert_unsupported(
            client.post("/v1/responses", json={
                "model": "fake-model",
                "input": "hi",
                "stream": stream,
                "tools": mixed_tools,
            }),
            "web_search_2025_08_26",
        )

    assert session.generate_calls == 0
    assert render_calls == [], "Jinja rendering must not run for unsupported tool requests"


NATIVE_TOOL_TEMPLATE = """{% for message in messages %}{{ message.role }}: {{ message.content }}
{% endfor %}{% if tools %}<tools>{{ tools | tojson }}</tools>{% endif %}<tool_call>{"name": "probe"}</tool_call>"""


def test_native_tagged_tool_call_non_stream():
    session = FakeSession(
        chunks=(
            '<tool_call>\n{"name": "read_file", "arguments": {"path": "server/README.md", "line_end": 20}}\n</tool_call>',
        )
    )
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
            chat_templates={"tool_use": NATIVE_TOOL_TEMPLATE},
            tool_protocol="tagged_json",
        )
    )
    response = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "read it",
            "tools": [
                {"type": "function", "name": "read_file", "parameters": {}}
            ],
        },
    )

    assert response.status_code == 200
    call = next(
        item for item in response.json()["output"] if item["type"] == "function_call"
    )
    assert call["name"] == "read_file"
    assert json.loads(call["arguments"]) == {
        "path": "server/README.md",
        "line_end": 20,
    }


def test_qwen_xml_tool_call_and_continuation():
    session = FakeSession(chunks=(
        '<tool_call><function=read_file><parameter=path>server/README.md</parameter></function></tool_call>',
    ))
    client = TestClient(create_app(
        session, model="fake-model", chat_contract=QWEN3_CONTRACT,
        chat_templates={"tool_use": NATIVE_TOOL_TEMPLATE}, tool_protocol="qwen_xml",
    ))
    response = client.post("/v1/responses", json={
        "model": "fake-model", "input": "read it",
        "tools": [{"type": "function", "name": "read_file", "parameters": {}}],
    })
    assert response.status_code == 200
    call = next(item for item in response.json()["output"] if item["type"] == "function_call")
    assert call["name"] == "read_file"
    assert json.loads(call["arguments"]) == {"path": "server/README.md"}
    session.chunks = ["The file was read."]
    followup = client.post("/v1/responses", json={
        "model": "fake-model", "previous_response_id": response.json()["id"],
        "input": [{"type": "function_call_output", "call_id": call["call_id"], "output": "file data"}],
        "tools": [{"type": "function", "name": "read_file", "parameters": {}}],
    })
    assert followup.status_code == 200
    assert "file data" in session.last_user


def test_qwen_xml_rejects_duplicate_parameter():
    from ck_serve_v8 import _extract_tool_calls_from_text

    text = "<tool_call><function=read_file><parameter=path>a</parameter><parameter=path>b</parameter></function></tool_call>"
    calls, code, message = _extract_tool_calls_from_text(text, {"read_file"}, tool_syntax="qwen_xml")
    assert calls == []
    assert code == "malformed"
    assert "duplicate" in message


def test_qwen_xml_respects_declared_parameter_types():
    from ck_serve_v8 import _extract_tool_calls_from_text

    text = (
        "<tool_call><function=inspect>"
        "<parameter=path>123</parameter>"
        "<parameter=line_end>20</parameter>"
        "<parameter=enabled>true</parameter>"
        "<parameter=options>{\"limit\":2}</parameter>"
        "</function></tool_call>"
    )
    schema = {"inspect": {"properties": {
        "path": {"type": "string"}, "line_end": {"type": "integer"},
        "enabled": {"type": "boolean"}, "options": {"type": "object"},
    }}}
    calls, code, _ = _extract_tool_calls_from_text(
        text, {"inspect"}, tool_syntax="qwen_xml", tool_parameters=schema,
    )
    assert code is None
    assert json.loads(calls[0]["arguments"]) == {
        "path": "123", "line_end": 20, "enabled": True, "options": {"limit": 2},
    }
    bad = text.replace("<parameter=line_end>20", "<parameter=line_end>twenty")
    calls, code, _ = _extract_tool_calls_from_text(
        bad, {"inspect"}, tool_syntax="qwen_xml", tool_parameters=schema,
    )
    assert calls == []
    assert code == "malformed"


def test_nonfinite_tool_arguments_are_not_executable():
    from ck_serve_v8 import _extract_tool_calls_from_text

    calls, code, _ = _extract_tool_calls_from_text(
        '{"name":"read_file","arguments":{"line":NaN}}',
        {"read_file"}, tool_syntax="json",
    )
    assert calls == []
    assert code == "malformed"


def test_broken_qwen_xml_delimiter_fails_closed():
    from ck_serve_v8 import _extract_tool_calls_from_text

    calls, code, message = _extract_tool_calls_from_text(
        "<tool_\n>\n<function=\n>\n</function>\n</tool_",
        {"read_file"}, tool_syntax="qwen_xml",
    )
    assert calls == []
    assert code == "malformed"
    assert "delimiter" in message


def test_tool_call_requires_declared_argument_names():
    from ck_serve_v8 import _extract_tool_calls_from_text

    schema = {"read_file": {
        "properties": {"file_path": {"type": "string"}},
        "required": ["file_path"], "additionalProperties": False,
    }}
    wrong = "<tool_call><function=read_file><parameter=path>README.md</parameter></function></tool_call>"
    calls, code, message = _extract_tool_calls_from_text(
        wrong, {"read_file"}, tool_syntax="qwen_xml", tool_parameters=schema,
    )
    assert calls == []
    assert code == "malformed"
    assert "missing required" in message
    right = wrong.replace("parameter=path", "parameter=file_path")
    calls, code, _ = _extract_tool_calls_from_text(
        right, {"read_file"}, tool_syntax="qwen_xml", tool_parameters=schema,
    )
    assert code is None
    assert json.loads(calls[0]["arguments"]) == {"file_path": "README.md"}

    empty = '<tool_call>{"name":"read_file","arguments":""}</tool_call>'
    calls, code, message = _extract_tool_calls_from_text(
        empty, {"read_file"}, tool_parameters=schema,
    )
    assert calls == []
    assert code == "malformed"
    assert "missing required" in message


def test_legacy_qwen_xml_tags_rejected_as_malformed():
    session = FakeSession(
        chunks=(
            "<tool_call><function=read_file>"
            "<parameter=path>a</parameter><parameter=path>b</parameter>"
            "</function></tool_call>",
        )
    )
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
            chat_templates={"tool_use": NATIVE_TOOL_TEMPLATE},
            tool_protocol="tagged_json",
        )
    )
    response = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "read it",
            "tools": [
                {"type": "function", "name": "read_file", "parameters": {}}
            ],
        },
    )

    assert response.json()["status"] == "failed"
    assert "malformed tool call" in response.json()["error"]["message"]


def test_detect_template_tool_syntax():
    from server.live import _detect_template_tool_syntax

    assert (
        _detect_template_tool_syntax("<tool_call>{\"a\": 1}</tool_call>", None)
        == "tool_call_json"
    )
    assert (
        _detect_template_tool_syntax(None, {"tool_use": "x <TOOL_CALL> y"})
        == "tool_call_json"
    )
    assert _detect_template_tool_syntax("plain {{ messages }}", None) == "json"
    assert _detect_template_tool_syntax(None, None) == "json"


def test_json_example_in_assistant_text_is_not_a_tool_call():
    from server.live import _extract_tool_calls_from_text

    example = 'An example is {"name":"read_file","arguments":{"path":"x"}}.'
    assert _extract_tool_calls_from_text(
        example, {"read_file"}, tool_syntax="json"
    ) == ([], None, None)
    assert _extract_tool_calls_from_text(
        '{"name":"read_file","arguments":{"path":"x"}}',
        {"read_file"}, tool_syntax="tool_call_json",
    ) == ([], None, None)


def test_unrelated_template_does_not_declare_tool_support():
    from server.live import _has_tool_support

    assert not _has_tool_support(None, {"default": "plain {{ messages }}"})
    assert not _has_tool_support("this prose mentions tools", None)


def test_tool_call_single_stream():
    session = FakeSession(chunks=('{"name":"get_weather","arguments":{"location":"Paris"}}',))
    client = TestClient(create_app(session, model="fake-model", chat_contract=QWEN3_CONTRACT, chat_templates=DUMMY_CHAT_TEMPLATES))
    resp = client.post("/v1/responses", json={
        "model": "fake-model",
        "input": "hi",
        "stream": True,
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}}],
    })
    assert resp.status_code == 200
    events = iter_sse(resp.text)
    assert_valid_stream(events)
    assert not any(ev == "response.output_text.delta" for ev, _ in events)
    # The delta contains validated function arguments, not the raw envelope.
    deltas = [(ev, p) for ev, p in events if ev == "response.function_call_arguments.delta"]
    assert len(deltas) == 1
    assert json.loads(deltas[0][1]["delta"]) == {"location": "Paris"}
    done = [p for ev, p in events if ev == "response.function_call_arguments.done"]
    assert json.loads(done[0]["arguments"]) == {"location": "Paris"}
    # added -> delta -> done reference the same item.
    added = [p for ev, p in events if ev == "response.output_item.added"]
    assert len(added) == 1
    assert added[0]["item"]["id"] == deltas[0][1]["item_id"] == done[0]["item_id"]
    completed = next(p["response"] for ev, p in events if ev == "response.completed")
    fc = next(i for i in completed["output"] if i["type"] == "function_call")
    assert fc["name"] == "get_weather"
    assert fc["id"] == added[0]["item"]["id"]


def test_tool_call_malformed_failed():
    session = FakeSession(chunks=('{"name":"get_weather","arguments":',))  # malformed JSON
    client = TestClient(create_app(session, model="fake-model", chat_contract=QWEN3_CONTRACT, chat_templates=DUMMY_CHAT_TEMPLATES))
    resp = client.post("/v1/responses", json={
        "model": "fake-model",
        "input": "hi",
        "tools": [{"type": "function", "name": "get_weather", "parameters": {}}],
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "failed"
    assert data["error"] is not None
    # streaming also failed
    session2 = FakeSession(chunks=('{"name":"get_weather","arguments":',))
    client2 = TestClient(create_app(session2, model="fake-model", chat_contract=QWEN3_CONTRACT, chat_templates=DUMMY_CHAT_TEMPLATES))
    resp2 = client2.post("/v1/responses", json={
        "model": "fake-model", "input": "hi", "stream": True,
        "tools": [{"type": "function", "name": "get_weather", "parameters": {}}],
    })
    events = iter_sse(resp2.text)
    assert_valid_stream(events)
    assert any(ev == "response.failed" for ev, _ in events)
    assert any(ev == "error" for ev, _ in events)


def test_tool_call_unknown_tool_failed():
    session = FakeSession(chunks=('{"name":"unknown_tool","arguments":{}}',))
    client = TestClient(create_app(session, model="fake-model", chat_contract=QWEN3_CONTRACT, chat_templates=DUMMY_CHAT_TEMPLATES))
    resp = client.post("/v1/responses", json={
        "model": "fake-model", "input": "hi",
        "tools": [{"type": "function", "name": "get_weather", "parameters": {}}],
    })
    assert resp.json()["status"] == "failed"
    assert "unknown tool" in resp.json()["error"]["message"]


def test_tool_call_parallel_false_rejects_all_calls():
    session = FakeSession(chunks=('[{"name":"a","arguments":{}},{"name":"b","arguments":{}}]',))
    client = TestClient(create_app(session, model="fake-model", chat_contract=QWEN3_CONTRACT, chat_templates=DUMMY_CHAT_TEMPLATES))
    resp = client.post("/v1/responses", json={
        "model": "fake-model", "input": "hi",
        "tools": [
            {"type": "function", "name": "a", "parameters": {}},
            {"type": "function", "name": "b", "parameters": {}},
        ],
        "parallel_tool_calls": False,
    })
    data = resp.json()
    assert data["status"] == "failed"
    assert "parallel_tool_calls=false" in data["error"]["message"]
    fcs = [i for i in data["output"] if i["type"] == "function_call"]
    assert fcs == []
    # streaming variant
    session2 = FakeSession(chunks=('[{"name":"a","arguments":{}},{"name":"b","arguments":{}}]',))
    client2 = TestClient(create_app(session2, model="fake-model", chat_contract=QWEN3_CONTRACT, chat_templates=DUMMY_CHAT_TEMPLATES))
    resp2 = client2.post("/v1/responses", json={
        "model": "fake-model", "input": "hi", "stream": True,
        "tools": [
            {"type": "function", "name": "a", "parameters": {}},
            {"type": "function", "name": "b", "parameters": {}},
        ],
        "parallel_tool_calls": False,
    })
    events = iter_sse(resp2.text)
    assert_valid_stream(events)
    assert any(ev == "response.failed" for ev, _ in events)
    failed = next(p["response"] for ev, p in events if ev == "response.failed")
    assert "parallel_tool_calls=false" in failed["error"]["message"]
    assert not any(i["type"] == "function_call" for i in failed["output"])


def test_assistant_message_without_tool_calls_renders():
    # Regression: a plain assistant-role message in `input` must not 422.
    # Native templates read `message.tool_calls` unguarded, which raised
    # under StrictUndefined when the key was missing.
    session = FakeSession(chunks=("done",))
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
            chat_templates={"tool_use": NATIVE_TOOL_TEMPLATE},
        )
    )
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": [
                {"type": "message", "role": "assistant", "content": "thinking..."},
                {"type": "message", "role": "user", "content": "hi"},
            ],
            "tools": [
                {"type": "function", "name": "get_weather", "parameters": {}}
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "completed"


def test_plain_text_history_renders_followup_turn():
    # Regression: a stored assistant turn without tool calls must render
    # on the follow-up turn (previous_response_id path).
    session = FakeSession(chunks=("plain answer",))
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
            chat_templates={"tool_use": NATIVE_TOOL_TEMPLATE},
        )
    )
    tools = [{"type": "function", "name": "get_weather", "parameters": {}}]
    first = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "tools": tools},
    ).json()
    assert first["status"] == "completed"
    assert "function_call" not in [
        i["type"] for i in first["output"]
    ]
    session.chunks = ("follow-up answer",)
    second = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "previous_response_id": first["id"],
            "input": "and then?",
            "tools": tools,
        },
    )
    assert second.status_code == 200
    assert second.json()["status"] == "completed"


def test_function_output_continues_stored_tool_history():
    session = FakeSession(
        chunks=(
            '{"name":"get_weather","arguments":{"location":"Paris"}}',
        )
    )
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
            chat_templates={"tool_use": ROLE_AWARE_TEMPLATE},
        )
    )
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "parameters": {"type": "object"},
        }
    ]
    first = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "Weather?", "tools": tools},
    ).json()
    call = next(item for item in first["output"] if item["type"] == "function_call")

    session.chunks = ["It is sunny."]
    second = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "previous_response_id": first["id"],
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": "sunny, 22 C",
                }
            ],
            "tools": tools,
        },
    )

    assert second.status_code == 200
    assert "<user>Weather?" in session.last_user
    assert f"CALL {call['call_id']} get_weather" in session.last_user
    assert "<tool>sunny, 22 C" in session.last_user


def test_function_output_rejects_unknown_history_and_call_id():
    session = FakeSession()
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
            chat_templates={"tool_use": ROLE_AWARE_TEMPLATE},
        )
    )
    output = {
        "type": "function_call_output",
        "call_id": "call_missing",
        "output": "result",
    }
    missing_response = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "previous_response_id": "resp_missing",
            "input": [output],
        },
    )
    assert missing_response.status_code == 404

    unknown_call = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": [output]},
    )
    assert unknown_call.status_code == 400
    assert "unknown call_id" in unknown_call.json()["detail"]


def test_tool_call_cancellation_stream():
    import concurrent.futures

    class BlockingSession:
        def __init__(self):
            self.cancel_called = False

        def generate(self, system, user, *, max_tokens, temperature, top_p, on_token, flags=0, stop_on_text=(), stop_at_eos=False):
            for i in range(5):
                rc = on_token(i, f'chunk{i} ')
                if rc != 0:
                    break
                time.sleep(0.05)
            return {"prompt_tokens": 1, "generated_tokens": 5, "stop_reason": 1}

        def cancel(self):
            self.cancel_called = True

        def close(self):
            pass

    session = BlockingSession()
    app = create_app(session, model="fake-model", chat_contract=QWEN3_CONTRACT, chat_templates=DUMMY_CHAT_TEMPLATES)
    client = TestClient(app)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut = pool.submit(client.post, "/v1/responses", json={"model": "fake-model", "input": "hi", "stream": True, "tools": [{"type": "function", "name": "a", "parameters": {}}]})
        for _ in range(20):
            with app.state.active_streams_lock:
                if app.state.active_streams:
                    break
            time.sleep(0.05)
        assert app.state.active_streams
        active_id = next(iter(app.state.active_streams))
        resp = client.post(f"/v1/responses/{active_id}/cancel")
        assert resp.status_code == 200
        result = fut.result(timeout=5)
        assert result.status_code == 200
        events = iter_sse(result.text)
        assert_valid_stream(events)
        assert events[-1][0] == "response.cancelled"


def test_tool_call_cancellation_reports_native_failure_and_timeout():
    import concurrent.futures

    class ControlledSession:
        def __init__(self, *, cancel_error=None):
            self.cancel_error = cancel_error
            self.release = threading.Event()

        def generate(
            self,
            system,
            user,
            *,
            max_tokens,
            temperature,
            top_p,
            on_token,
            flags=0,
            stop_on_text=(),
            stop_at_eos=False,
        ):
            self.release.wait(timeout=5)
            return {"prompt_tokens": 1, "generated_tokens": 0, "stop_reason": 3}

        def cancel(self):
            if self.cancel_error is not None:
                raise self.cancel_error

        def close(self):
            pass

    for session, expected_status in (
        (ControlledSession(cancel_error=RuntimeError("cancel failed")), 500),
        (ControlledSession(), 504),
    ):
        app = create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
            chat_templates=DUMMY_CHAT_TEMPLATES,
            cancel_wait_seconds=0.01,
        )
        client = TestClient(app)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            future = pool.submit(
                client.post,
                "/v1/responses",
                json={"model": "fake-model", "input": "hi", "stream": True},
            )
            for _ in range(50):
                with app.state.active_streams_lock:
                    if app.state.active_streams:
                        break
                time.sleep(0.01)
            assert app.state.active_streams
            response_id = next(iter(app.state.active_streams))
            cancelled = client.post(f"/v1/responses/{response_id}/cancel")
            assert cancelled.status_code == expected_status
            session.release.set()
            future.result(timeout=5)


def _load_template(name):
    root = Path(__file__).resolve().parents[2]
    return (root / "server" / "tests" / "fixtures" / name).read_text(encoding="utf-8")


def test_qwen3_template_tagged_json_round_trip():
    from server.live import (
        _extract_tool_calls_from_text,
        _input_chat_messages,
        _render_with_chat_templates,
    )
    from server.schemas.response import CreateResponseRequest

    template = _load_template("Qwen-Qwen3-0.6B.jinja")
    body = CreateResponseRequest(
        model="fake-model",
        input="hello",
        tools=[{"type": "function", "name": "read_file", "parameters": {}}],
    )
    messages = _input_chat_messages(body.input)
    rendered = _render_with_chat_templates(template, None, messages, body)
    assert rendered is not None
    assert "<|im_start|>user" in rendered
    assert "<|im_start|>assistant" in rendered

    session = FakeSession(
        chunks=(
            '<tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n</tool_call>',
        )
    )
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_template=template,
            tool_protocol="tagged_json",
        )
    )
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "read it",
            "tools": [{"type": "function", "name": "read_file", "parameters": {}}],
        },
    )
    assert resp.status_code == 200
    call = next(i for i in resp.json()["output"] if i["type"] == "function_call")
    assert call["name"] == "read_file"
    calls, code, _ = _extract_tool_calls_from_text(
        '<tool_call>{"name":"read_file","arguments":{"path":"a"}}</tool_call>',
        {"read_file"},
        tool_syntax="tool_call_json",
    )
    assert code is None and calls[0]["name"] == "read_file"


def test_qwen35_template_qwen_xml_and_vision():
    from server.live import (
        _extract_tool_calls_from_text,
        _input_chat_messages,
        _render_with_chat_templates,
    )
    from server.schemas.response import CreateResponseRequest

    template = _load_template("Qwen3.5-4B.jinja")

    body = CreateResponseRequest(
        model="fake-model",
        input=[
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "what is this?"},
                    {"type": "input_image", "image_url": "http://x/i.png"},
                ],
            }
        ],
        tools=[{"type": "function", "name": "read_file", "parameters": {}}],
    )
    messages = _input_chat_messages(body.input)
    assert messages[0]["content"][1]["type"] == "image"
    rendered = _render_with_chat_templates(template, None, messages, body)
    assert rendered is not None
    assert "<|vision_start|><|image_pad|><|vision_end|>" in rendered

    session = FakeSession(
        chunks=(
            "<tool_call><function=read_file><parameter=path>server/README.md</parameter></function></tool_call>",
        )
    )
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_template=template,
            tool_protocol="qwen_xml",
        )
    )
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "read it",
            "tools": [{"type": "function", "name": "read_file", "parameters": {}}],
        },
    )
    assert resp.status_code == 200
    call = next(i for i in resp.json()["output"] if i["type"] == "function_call")
    assert call["name"] == "read_file"

    calls, code, _ = _extract_tool_calls_from_text(
        "<tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>",
        {"read_file"},
        tool_syntax="qwen_xml",
    )
    assert code is None and calls[0]["name"] == "read_file"


def test_vision_rejected_without_vision_template():
    qwen3 = _load_template("Qwen-Qwen3-0.6B.jinja")
    session = FakeSession(chunks=("done",))
    client = TestClient(
        create_app(session, model="fake-model", chat_template=qwen3)
    )
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "hi"},
                        {"type": "input_image", "image_url": "http://x/i.png"},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 422


def test_vision_system_image_rejected():
    qwen35 = _load_template("Qwen3.5-4B.jinja")
    session = FakeSession(chunks=("done",))
    client = TestClient(
        create_app(session, model="fake-model", chat_template=qwen35)
    )
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": [
                {
                    "type": "message",
                    "role": "system",
                    "content": [
                        {"type": "input_text", "text": "sys"},
                        {"type": "input_image", "image_url": "http://x/i.png"},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 422


def test_vision_rejects_bare_base64_and_too_many_images():
    qwen35 = _load_template("Qwen3.5-4B.jinja")
    session = FakeSession(chunks=("done",))
    client = TestClient(
        create_app(session, model="fake-model", chat_template=qwen35)
    )
    bare = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "hi"},
                        {"type": "input_image", "image_url": "iVBORw0KGgoAAAANSUhEUg"},
                    ],
                }
            ],
        },
    )
    assert bare.status_code == 422
    many = [
        {"type": "input_image", "image_url": f"http://x/{i}.png"}
        for i in range(9)
    ]
    crowded = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}, *many],
                }
            ],
        },
    )
    assert crowded.status_code == 422


def test_vision_rejected_without_encoder_capability():
    qwen35 = _load_template("Qwen3.5-4B.jinja")
    session = FakeSession(chunks=("done",))
    client = TestClient(
        create_app(session, model="fake-model", chat_template=qwen35)
    )
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "hi"},
                        {"type": "input_image", "image_url": "http://x/i.png"},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 422
    assert "text-only" in resp.json()["error"]["message"]

    session2 = FakeSession(chunks=("seen",))
    client2 = TestClient(
        create_app(
            session2, model="fake-model", chat_template=qwen35
        )
    )
    ok = client2.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "hi"},
                        {"type": "input_image", "image_url": "http://x/i.png"},
                    ],
                }
            ],
        },
    )
    assert ok.status_code == 422
    assert ok.json()["error"]["code"] == "unsupported_media"


def test_resolve_runtime_vision_capability(tmp_path):
    from server.runtime import resolve_runtime_vision_capability

    assert not resolve_runtime_vision_capability(tmp_path)
    (tmp_path / "layout_decode.json").write_text(
        '{"config": {"context_length": 1024}}', encoding="utf-8"
    )
    assert not resolve_runtime_vision_capability(tmp_path)
    (tmp_path / "layout_decode.json").write_text(
        '{"config": {"vision_num_patches": 256, "projector_out_dim": 1024}}',
        encoding="utf-8",
    )
    assert not resolve_runtime_vision_capability(tmp_path)
    (tmp_path / "layout_decode.json").write_text(
        '{"config": {"vision_num_patches": 256}}', encoding="utf-8"
    )
    (tmp_path / "config.json").write_text('{"has_vision_encoder": true}', encoding="utf-8")
    assert not resolve_runtime_vision_capability(tmp_path)
    (tmp_path / "config.json").write_text('{"has_vision_encoder": false}', encoding="utf-8")
    assert not resolve_runtime_vision_capability(tmp_path)
    (tmp_path / "config.json").write_text('{"has_vision_encoder": 1}', encoding="utf-8")
    assert not resolve_runtime_vision_capability(tmp_path)
    (tmp_path / "config.json").write_text("not-json", encoding="utf-8")
    assert not resolve_runtime_vision_capability(tmp_path)


def test_streaming_thinking_flows_with_tools_attached():
    two_calls = (
        "<think>\nchecking files\n</think>\n"
        '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "b", "arguments": {}}</tool_call>'
    )
    session = FakeSession(chunks=(two_calls,))
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_template=NATIVE_TOOL_TEMPLATE,
            tool_protocol="tagged_json",
        )
    )
    tools = [
        {"type": "function", "name": "a", "parameters": {}},
        {"type": "function", "name": "b", "parameters": {}},
    ]
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "hi",
            "stream": True,
            "reasoning": {"effort": "medium"},
            "tools": tools,
        },
    )
    assert resp.status_code == 200
    events = iter_sse(resp.text)
    assert_valid_stream(events)
    deltas = [p for ev, p in events if ev == "response.reasoning_text.delta"]
    assert deltas, "thinking must stream while tools are attached"
    assert any("checking files" in d["delta"] for d in deltas)
    done = [p for ev, p in events if ev == "response.completed"]
    assert done, [ev for ev, _ in events]
    out = done[0]["response"]["output"]
    assert [i["name"] for i in out if i["type"] == "function_call"] == ["a", "b"]


def test_streaming_thinking_streams_when_prompt_opens_think():
    template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}<think>\n{% endif %}"
    session = FakeSession(chunks=("pondering", " this", "</think>", "answer"))
    client = TestClient(
        create_app(session, model="fake-model", chat_template=template)
    )
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "hi",
            "stream": True,
            "reasoning": {"effort": "medium"},
        },
    )
    assert resp.status_code == 200
    events = iter_sse(resp.text)
    assert_valid_stream(events)
    deltas = [p for ev, p in events if ev == "response.reasoning_text.delta"]
    assert len(deltas) > 1
    assert "".join(d["delta"] for d in deltas) == "pondering this"
    done = [p for ev, p in events if ev == "response.completed"]
    out = done[0]["response"]["output"]
    thinking = next(i for i in out if i["type"] == "reasoning")
    assert thinking["content"][0]["text"] == "pondering this"


def test_max_tool_calls_caps_emitted_calls():
    three_calls = (
        '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "b", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "c", "arguments": {}}</tool_call>'
    )
    tools = [
        {"type": "function", "name": "a", "parameters": {}},
        {"type": "function", "name": "b", "parameters": {}},
        {"type": "function", "name": "c", "parameters": {}},
    ]
    session = FakeSession(chunks=(three_calls,))
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
            chat_templates={"tool_use": NATIVE_TOOL_TEMPLATE},
            tool_protocol="tagged_json",
        )
    )
    resp = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "tools": tools, "max_tool_calls": 2},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "failed"
    assert "max_tool_calls" in data["error"]["message"]
    assert not any(i["type"] == "function_call" for i in data["output"])

    bad = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "tools": tools, "max_tool_calls": 0},
    )
    assert bad.status_code == 400


def test_tool_choice_required_none_and_named():
    from server.live import _enforce_tool_choice

    error, _ = _enforce_tool_choice(
        [{"name": "a"}, {"name": "other"}],
        tool_choice={"type": "function", "function": {"name": "a"}},
    )
    assert error and "a" in error
    tools = [{"type": "function", "name": "a", "parameters": {}}]

    def _client(chunks):
        session = FakeSession(chunks=chunks)
        return TestClient(
            create_app(
                session,
                model="fake-model",
                chat_contract=QWEN3_CONTRACT,
                chat_templates={"tool_use": NATIVE_TOOL_TEMPLATE},
                tool_protocol="tagged_json",
            )
        )

    call = ('<tool_call>{"name": "a", "arguments": {}}</tool_call>',)
    resp = _client(("plain answer",)).post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "tools": tools, "tool_choice": "required"},
    )
    assert resp.json()["status"] == "failed"
    assert "required" in resp.json()["error"]["message"]

    resp = _client(call).post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "tools": tools, "tool_choice": "required"},
    )
    assert resp.json()["status"] == "completed"

    resp = _client(call).post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "hi",
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "other"}},
        },
    )
    assert resp.json()["status"] == "failed"
    assert "other" in resp.json()["error"]["message"]

    resp = _client(call).post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "tools": tools, "tool_choice": "none"},
    )
    data = resp.json()
    assert data["status"] == "completed"
    assert "function_call" not in [i["type"] for i in data["output"]]


def test_strict_tool_rejects_unknown_and_optional_arguments():
    tools = [
        {
            "type": "function",
            "name": "read_file",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "line_end": {"type": "integer"},
                },
            },
        }
    ]

    def _client(chunks):
        session = FakeSession(chunks=chunks)
        return TestClient(
            create_app(
                session,
                model="fake-model",
                chat_contract=QWEN3_CONTRACT,
                chat_templates={"tool_use": NATIVE_TOOL_TEMPLATE},
                tool_protocol="tagged_json",
            )
        )

    extra = _client(
        ('<tool_call>{"name": "read_file", "arguments": {"path": "a", "bogus": 1}}</tool_call>',)
    ).post("/v1/responses", json={"model": "fake-model", "input": "hi", "tools": tools})
    assert extra.json()["status"] == "failed"

    missing = _client(
        ('<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>',)
    ).post("/v1/responses", json={"model": "fake-model", "input": "hi", "tools": tools})
    assert missing.json()["status"] == "failed"
    assert "missing required" in missing.json()["error"]["message"]

    full = _client(
        ('<tool_call>{"name": "read_file", "arguments": {"path": "a", "line_end": 3}}</tool_call>',)
    ).post("/v1/responses", json={"model": "fake-model", "input": "hi", "tools": tools})
    assert full.json()["status"] == "completed"


def test_parallel_tool_calls_all_emitted_qwen_xml():
    two_calls = (
        "<tool_call><function=a><parameter=x>1</parameter></function></tool_call>"
        "<tool_call><function=b><parameter=y>2</parameter></function></tool_call>"
    )
    tools = [
        {"type": "function", "name": "a", "parameters": {}},
        {"type": "function", "name": "b", "parameters": {}},
    ]
    session = FakeSession(chunks=(two_calls,))
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_template=NATIVE_TOOL_TEMPLATE,
            tool_protocol="qwen_xml",
        )
    )
    resp = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "tools": tools},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert [i["name"] for i in data["output"] if i["type"] == "function_call"] == [
        "a",
        "b",
    ]

    session2 = FakeSession(chunks=(two_calls,))
    client2 = TestClient(
        create_app(
            session2,
            model="fake-model",
            chat_template=NATIVE_TOOL_TEMPLATE,
            tool_protocol="qwen_xml",
        )
    )
    streamed = client2.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "stream": True, "tools": tools},
    )
    events = iter_sse(streamed.text)
    assert_valid_stream(events)
    added = [p for ev, p in events if ev == "response.output_item.added"]
    assert len([p for p in added if p["item"]["type"] == "function_call"]) == 2
    done = [p for ev, p in events if ev == "response.completed"]
    out = done[0]["response"]["output"]
    assert [i["name"] for i in out if i["type"] == "function_call"] == ["a", "b"]


TEXT_ONLY_TEMPLATE = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"


def test_select_template_mirrors_render_priority():
    from server.live import _select_template

    variants = {"tool_use": "tool-variant", "default": "default-variant"}
    assert _select_template("base", variants, has_tools=True) == "tool-variant"
    assert _select_template("base", variants, has_tools=False) == "base"
    assert _select_template("base", {"other": "x"}, has_tools=True) == "base"
    assert _select_template("base", None, has_tools=True) == "base"
    assert _select_template(None, None, has_tools=True) is None
    assert _select_template("  ", None, has_tools=False) is None


def test_selected_template_does_not_enable_unconnected_vision():
    qwen35 = _load_template("Qwen3.5-4B.jinja")
    vision_input = [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "hi"},
                {"type": "input_image", "image_url": "http://x/i.png"},
            ],
        }
    ]
    tools = [{"type": "function", "name": "a", "parameters": {}}]

    session = FakeSession(chunks=("seen",))
    with_tools = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_template=TEXT_ONLY_TEMPLATE,
            chat_templates={"tool_use": qwen35},
            tool_protocol="qwen_xml",
        )
    )
    resp = with_tools.post(
        "/v1/responses",
        json={"model": "fake-model", "input": vision_input, "tools": tools},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "unsupported_media"

    session2 = FakeSession(chunks=("seen",))
    without_tools = TestClient(
        create_app(
            session2,
            model="fake-model",
            chat_template=TEXT_ONLY_TEMPLATE,
            chat_templates={"tool_use": qwen35},
            tool_protocol="qwen_xml",
        )
    )
    resp = without_tools.post(
        "/v1/responses", json={"model": "fake-model", "input": vision_input}
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "unsupported_media"


def test_tool_history_requires_one_prior_call_per_output():
    session = FakeSession()
    client = TestClient(create_app(
        session, model="fake-model", chat_contract=QWEN3_CONTRACT,
        chat_template=ROLE_AWARE_TEMPLATE,
    ))
    call = dict(type="function_call", call_id="a", name="lookup", arguments="{}")
    result = dict(type="function_call_output", call_id="a", output="first")

    def submit(items, **kwargs):
        return client.post("/v1/responses", json=dict(model="fake-model", input=items, **kwargs))

    for items, code in [
        ([dict(call, call_id=" ")], "missing_call_id"),
        ([result, call], "unknown_call_id"),
        ([call, call], "duplicate_call_id"),
        ([call, result, result], "duplicate_call_output"),
    ]:
        response = submit(items)
        assert response.status_code == 400, response.text
        assert code in response.text
        assert session.last_user is None

    # Parallel calls may complete in either order.
    first = submit([call, dict(call, call_id="b"), dict(result, call_id="b"), result])
    assert first.status_code == 200, first.text
    session.last_user = None
    repeated = submit([result], previous_response_id=first.json()["id"])
    assert repeated.status_code == 400
    assert "duplicate_call_output" in repeated.text
    assert session.last_user is None
