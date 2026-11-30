"""HTTP tests for the live inference app built by ``ck_serve_v8.create_app``.

A fake session is injected so no native library or model is required. These
tests prove the HTTP contract (health, non-stream, SSE streaming, cancel) that
the real session ABI binding implements.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "version" / "v8" / "scripts")
)

import pytest
from fastapi.testclient import TestClient

from ck_serve_v8 import (
    create_app as _create_app,
    SessionBusyError,
    _load_builtin_chat_contract,
    _load_runtime_chat_contract,
    _format_prompt_with_chat_contract,
    _resolve_contract_thinking_overrides,
    CK_SESSION_REQUEST_RAW_PROMPT,
)


def create_app(*args, **kwargs):
    # This HTTP suite retains explicit legacy contract/raw-prompt fixtures.
    return _create_app(*args, allow_untemplated=True, **kwargs)


class FakeSession:
    """Minimal duck-typed session matching the subset ``create_app`` uses."""

    def __init__(self, chunks=("hello", ",", "world", "!"), *, timing=None) -> None:
        self.chunks = list(chunks)
        self.timing = dict(timing or {})
        self.cancel_called = False
        self.close_called = False
        self.last_flags: int = 0
        self.last_user: str | None = None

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
        self.last_flags = flags
        self.last_user = user
        for token_id, text in enumerate(self.chunks):
            on_token(token_id, text)
        result = {
            "prompt_tokens": 1,
            "generated_tokens": len(self.chunks),
            "stop_reason": 1,
        }
        result.update(self.timing)
        return result

    def cancel(self) -> None:
        self.cancel_called = True

    def close(self) -> None:
        self.close_called = True


class FakeBusySession:
    """Session that always reports busy (ERROR_BUSY = -6)."""

    def generate(self, *args, **kwargs):
        raise SessionBusyError(-6, "session already has an active request")

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        pass


def make_client(chunks=("Hello", ",", "world", "!"), **app_kwargs):
    session = FakeSession(chunks, timing=app_kwargs.pop("timing", None))
    return (
        TestClient(create_app(session, model="fake-model", **app_kwargs)),
        session,
    )


def iter_sse(text):
    """Parse SSE text into ``(event, payload-or-None)`` pairs."""
    events = []
    for block in text.split("\n\n"):
        event = "message"
        data_lines = []
        for line in block.strip("\n").splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: ") :])
        if not data_lines:
            continue
        events.append((event, json.loads("\n".join(data_lines))))
    return events


def test_health_reports_live_inference():
    client, _ = make_client()
    resp = client.get("/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "mode": "live", "inference": True}


def test_health_not_on_bare_mount():
    client, _ = make_client()
    assert client.get("/health").status_code == 404
    assert client.get("/v1/health").status_code == 200


def test_create_response_non_stream():
    client, _ = make_client()
    resp = client.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "response"
    assert data["id"].startswith("resp_")
    assert data["status"] == "completed"
    assert data["model"] == "fake-model"
    assert data["output"][0]["content"][0]["text"] == "Hello,world!"


def test_create_response_with_instructions_prepends_system():
    client, _ = make_client(chunks=("ok",))
    resp = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "instructions": "be terse"},
    )
    assert resp.status_code == 200
    assert resp.json()["output"][0]["content"][0]["text"] == "ok"


def test_publisher_generation_blocks_preserve_rendered_history_and_prefix():
    template = (
        "{%- for m in messages -%}"
        "{{ m.role }}:"
        "{%- if m.role == 'assistant' -%}"
        "{%- generation -%}{{ m.content }}{%- endgeneration -%}"
        "{%- else -%}{{ m.content }}{%- endif -%}"
        "{{ '\\n' }}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}assistant:{%- endif -%}"
    )
    client, session = make_client(chunks=("answer",), chat_template=template)
    response = client.post("/v1/responses", json={
        "model": "fake-model",
        "input": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "previous answer"},
            {"role": "user", "content": "second"},
        ],
    })
    assert response.status_code == 200
    assert session.last_user == "user:first\nassistant:previous answer\nuser:second\nassistant:"


def test_selected_template_error_rejects_simple_user_request():
    client, session = make_client(chunks=("should not run",), chat_template="{{ missing_feature() }}")
    response = client.post("/v1/responses", json={"model": "fake-model", "input": "hello"})
    assert response.status_code == 422
    assert "template" in response.json()["detail"].lower()
    assert session.last_user is None


def test_create_response_usage_counts_output_tokens():
    client, _ = make_client(chunks=("ab", "cd"))
    resp = client.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    usage = resp.json()["usage"]
    assert usage["output_tokens"] == 2
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]


def test_get_response_resolves_live():
    client, _ = make_client()
    created = client.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    response_id = created.json()["id"]

    gotten = client.get(f"/v1/responses/{response_id}")
    assert gotten.status_code == 200
    assert gotten.json()["id"] == response_id


def test_get_response_not_found():
    client, _ = make_client()
    assert client.get("/v1/responses/nonexistent").status_code == 404


def test_cancel_completed_response_is_rejected():
    client, session = make_client()
    created = client.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    response_id = created.json()["id"]

    resp = client.post(f"/v1/responses/{response_id}/cancel")
    assert resp.status_code == 409
    assert session.cancel_called is False


def test_cancel_not_found():
    client, _ = make_client()
    assert client.post("/v1/responses/nonexistent/cancel").status_code == 404


def test_stream_response_emits_sse():
    client, _ = make_client()
    resp = client.post(
        "/v1/responses", json={"model": "fake-model", "input": "hi", "stream": True}
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    text = resp.text
    assert "response.created" in text
    assert "response.in_progress" in text
    assert "response.output_text.delta" in text
    assert "response.completed" in text


def test_stream_deltas_match_generated_tokens():
    client, _ = make_client(chunks=("hi", " ", "there"))
    resp = client.post(
        "/v1/responses", json={"model": "fake-model", "input": "hi", "stream": True}
    )
    deltas = []
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            payload = json.loads(line[len("data: ") :])
            if payload.get("type") == "response.output_text.delta":
                deltas.append(payload["delta"])
    assert deltas == ["hi", " ", "there"]


def test_non_stream_thinking_split():
    client, _ = make_client(chunks=("<think>", "\nLet me think", "\n</think>", "\n42"))
    resp = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "reasoning": {"effort": "medium"}},
    )
    data = resp.json()
    reasoning_item = next(i for i in data["output"] if i["type"] == "reasoning")
    assert reasoning_item["content"][0]["text"] == "Let me think"
    message = next(i for i in data["output"] if i["type"] == "message")
    assert message["content"][0]["text"] == "42"
    assert data["output_text"] == "42"
    assert "thinking" not in data


def test_stream_thinking_split_emits_thinking_and_answer():
    client, _ = make_client(chunks=("<think>", "\nLet me think", "\n</think>", "\n42"))
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "hi",
            "stream": True,
            "reasoning": {"effort": "medium"},
        },
    )
    events = iter_sse(resp.text)
    thinking_deltas = [
        payload["delta"]
        for event, payload in events
        if event == "response.reasoning_text.delta"
    ]
    answer_deltas = [
        payload["delta"]
        for event, payload in events
        if event == "response.output_text.delta"
    ]
    completed = next(
        payload["response"]
        for event, payload in events
        if event == "response.completed"
    )
    reasoning_item = next(i for i in completed["output"] if i["type"] == "reasoning")
    assert "".join(thinking_deltas) == "Let me think"
    assert answer_deltas == ["42"]
    assert reasoning_item["content"][0]["text"] == "Let me think"
    message = next(i for i in completed["output"] if i["type"] == "message")
    assert message["content"][0]["text"] == "42"
    assert completed["output_text"] == "42"


def test_stream_response_id_is_stable_across_lifecycle():
    client, _ = make_client(chunks=("hi", " ", "there"))
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "hi",
            "stream": True,
            "reasoning": {"effort": "medium"},
        },
    )
    events = iter_sse(resp.text)
    created = next(
        payload["response"] for event, payload in events if event == "response.created"
    )
    completed = next(
        payload["response"]
        for event, payload in events
        if event == "response.completed"
    )
    assert created["id"] == completed["id"]
    gotten = client.get(f"/v1/responses/{completed['id']}")
    assert gotten.status_code == 200
    assert gotten.json()["id"] == completed["id"]
    assert gotten.json()["status"] == "completed"


def test_completed_response_echoes_standard_fields():
    client, _ = make_client(chunks=("ab", "cd"))
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "hi",
            "instructions": "be terse",
            "temperature": 0.3,
            "top_p": 0.9,
            "max_output_tokens": 64,
            "reasoning": {"effort": "low"},
        },
    )
    data = resp.json()
    assert data["instructions"] == "be terse"
    assert data["temperature"] == 0.3
    assert data["top_p"] == 0.9
    assert data["max_output_tokens"] == 64
    assert data["parallel_tool_calls"] is True
    assert data["output_text"] == "abcd"
    assert data["completed_at"] is not None
    assert data["error"] is None
    assert data["reasoning"]["effort"] == "low"
    assert data["usage"]["input_tokens_details"] == {
        "cache_write_tokens": 0,
        "cached_tokens": 0,
    }


def test_stream_reasoning_no_markers_reconciles_to_message():
    # B: reasoning requested but no markers → empty reasoning item + message (parity with non-stream)
    client, _ = make_client(chunks=("plain", " ", "answer"))
    resp = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "hi",
            "stream": True,
            "reasoning": {"effort": "medium"},
        },
    )
    events = iter_sse(resp.text)
    reasoning_deltas = [
        payload["delta"]
        for event, payload in events
        if event == "response.reasoning_text.delta"
    ]
    completed = next(
        payload["response"]
        for event, payload in events
        if event == "response.completed"
    )
    answer_deltas = [
        payload["delta"]
        for event, payload in events
        if event == "response.output_text.delta"
    ]
    assert reasoning_deltas == []
    assert "".join(answer_deltas) == "plain answer"
    assert [i["type"] for i in completed["output"]] == ["reasoning", "message"]
    assert completed["output"][0]["content"] == []
    assert completed["output"][1]["content"][0]["text"] == "plain answer"
    assert completed["output_text"] == "plain answer"


def test_performance_and_real_usage_fields_present():
    client, _ = make_client(
        chunks=("ab", "cd"), timing={"prefill_time_ms": 20.0, "decode_time_ms": 30.0}
    )
    resp = client.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    data = resp.json()
    usage = data["usage"]
    assert usage["input_tokens"] == 1
    assert usage["output_tokens"] == 2
    assert usage["total_tokens"] == 3

    perf = data["performance"]
    assert perf["prompt_tokens"] == 1
    assert perf["generated_tokens"] == 2
    assert perf["prefill_ms"] == 20.0
    assert perf["decode_ms"] == 30.0
    assert perf["stop_reason"] == "eos"
    assert perf["prefill_tokens_per_sec"] == 50.0
    assert perf["decode_tokens_per_sec"] == pytest.approx(66.67, abs=0.01)


def test_viz_returns_html_when_enabled():
    client, _ = make_client()
    resp = client.get("/viz")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "CKS v8" in resp.text


def test_no_viz_disables_page():
    client, _ = make_client(viz=False)
    assert client.get("/viz").status_code == 404


def test_stop_on_text_truncates_final_text():
    client, _ = make_client(chunks=("hello ", "END", " rest"), stop_on_text=["END"])
    resp = client.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    data = resp.json()
    assert data["output"][0]["content"][0]["text"] == "hello "
    assert data["performance"]["stop_reason"] == "eos"


def test_stop_at_eos_appends_eos_marker():
    client, _ = make_client(chunks=("ok", "<eos>", " tail"), stop_at_eos=True)
    resp = client.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    assert resp.json()["output"][0]["content"][0]["text"] == "ok"


# --- Busy / single-flight tests -----------------------------------------------


def _make_busy_client():
    session = FakeBusySession()
    return TestClient(create_app(session, model="busy-model"))


def test_busy_non_stream_returns_429():
    client = _make_busy_client()
    resp = client.post("/v1/responses", json={"model": "busy-model", "input": "hi"})
    assert resp.status_code == 429
    assert (
        resp.json()["detail"]
        == "Session busy: another request is in progress. Retry later."
    )


def test_busy_stream_queues_then_succeeds():
    """Concurrent streaming request waits for the flight lock, then succeeds.

    Single-flight is enforced, but a second request queues (up to
    ``_FLIGHT_WAIT_SECONDS``) instead of failing instantly; only a genuinely
    stuck generation still answers 429 (see test_harness_errors).
    """
    import threading as _threading

    lock_held = _threading.Event()
    lock_release = _threading.Event()

    class BlockingSession:
        def generate(self, *a, **kw):
            lock_held.set()
            lock_release.wait(timeout=5)
            return {"prompt_tokens": 0, "generated_tokens": 0, "stop_reason": 0}

        def cancel(self):
            pass

        def close(self):
            pass

    session = BlockingSession()
    app = create_app(session, model="busy-model")
    client = TestClient(app, raise_server_exceptions=False)

    # Acquire the flight lock to simulate an active request.
    # We reach into the closure via the route handler's __wrapped__ or
    # by creating a second app that shares the same lock.
    # Instead, start a streaming request in a thread and wait for it to
    # hold the lock, then fire a second request.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        # First request: streaming, will block in generate()
        first = pool.submit(
            client.post,
            "/v1/responses",
            json={"model": "busy-model", "input": "hi", "stream": True},
        )
        # Wait for the worker thread to enter generate() and hold the lock
        lock_held.wait(timeout=5)

        # Second request: queues behind the in-flight stream, then succeeds
        # once the first request drains.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool2:
            second = pool2.submit(
                client.post,
                "/v1/responses",
                json={"model": "busy-model", "input": "hi", "stream": True},
            )
            time.sleep(0.2)  # let the second request start waiting on the lock
            lock_release.set()  # let both generations drain
            resp = second.result(timeout=15)
        assert resp.status_code == 200
        assert "response.completed" in resp.text

        # Unblock the first request (already released above; harmless)
        lock_release.set()
        first.result(timeout=5)


# --- Chat contract / reasoning control tests ---------------------------------

# Inline Qwen3-like contract mirroring version/v8/circuits/qwen3.json:22
QWEN3_CONTRACT: dict = {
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
    "last_user_prefix_suppression_markers": ["/no_think", "/nothink", "/think"],
    "thinking_mode_default": "visible",
    "assistant_generation_prefix_by_thinking_mode": {
        "visible": "<|im_start|>assistant\n",
        "suppressed": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    },
    "last_user_prefix_by_thinking_mode": {"visible": "", "suppressed": "/no_think\n"},
    "stop_text_markers": ["<|im_end|>"],
    "token_stop_markers": ["<|im_end|>"],
    "template_markers": ["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
}

DUMMY_CHAT_TEMPLATES = {"tool_use": "{% for m in messages %}{{ m.content }}{% endfor %}{{ tools }}", "default": "default"}


def test_suppressed_thinking_skips_reasoning():
    session = FakeSession(chunks=("answer",))
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
        )
    )
    resp = client.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    assert resp.status_code == 200
    assert session.last_flags & CK_SESSION_REQUEST_RAW_PROMPT
    assert "/no_think" in (session.last_user or "")
    data = resp.json()
    assert data["output"][0]["content"][0]["text"] == "answer"


def test_visible_thinking_preserves_markers():
    session = FakeSession(chunks=("<think>\nthink\n</think>\nanswer",))
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
        )
    )
    resp = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "reasoning": {"effort": "medium"}},
    )
    assert resp.status_code == 200
    assert session.last_flags & CK_SESSION_REQUEST_RAW_PROMPT
    user = session.last_user or ""
    assert "/no_think" not in user
    assert "<|im_start|>assistant\n" in user


def test_no_chat_contract_falls_back_to_c_path():
    session = FakeSession(chunks=("answer",))
    client = TestClient(create_app(session, model="fake-model", chat_contract=None))
    resp = client.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    assert resp.status_code == 200
    assert not (session.last_flags & CK_SESSION_REQUEST_RAW_PROMPT)


def test_absent_reasoning_is_suppressed_even_with_visible_default():
    # thinking_mode_default in contract is visible, but absent reasoning must be suppressed
    session = FakeSession(chunks=("answer",))
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
        )
    )
    resp = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "reasoning": {"effort": "medium"}},
    )
    assert resp.status_code == 200
    assert "/no_think" not in (session.last_user or "")
    # second request without reasoning should be suppressed
    session2 = FakeSession(chunks=("answer",))
    client2 = TestClient(create_app(session2, model="fake-model", chat_contract=QWEN3_CONTRACT))
    resp2 = client2.post("/v1/responses", json={"model": "fake-model", "input": "hi"})
    assert "/no_think" in (session2.last_user or "")


def test_suppressed_thinking_stream():
    session = FakeSession(chunks=("answer",))
    client = TestClient(
        create_app(
            session,
            model="fake-model",
            chat_contract=QWEN3_CONTRACT,
        )
    )
    resp = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "stream": True},
    )
    assert resp.status_code == 200
    events = iter_sse(resp.text)
    thinking_deltas = [
        payload["delta"]
        for event, payload in events
        if event == "response.reasoning_text.delta"
    ]
    assert thinking_deltas == []


def test_load_runtime_chat_contract_via_manifest(tmp_path):
    # No chat contract is loaded from disk (pure-Jinja runtime).
    (tmp_path / "weights_manifest.json").write_text(
        json.dumps({"config": {"chat_contract": {"name": "qwen3"}}}), encoding="utf-8"
    )
    assert _load_runtime_chat_contract(tmp_path) is None
    # also via load_manifest_templates helper
    from ck_serve_runtime_v8 import load_manifest_templates

    _, _, cc = load_manifest_templates(tmp_path)
    assert cc is None


def test_runtime_manifest_contract_precedes_legacy_nested_copies(tmp_path):
    (tmp_path / "weights_manifest.json").write_text(
        json.dumps(
            {
                "chat_contract": {"name": "root"},
                "config": {"chat_contract": {"name": "config"}},
                "template": {"contract": {"chat_contract": {"name": "template"}}},
            }
        ),
        encoding="utf-8",
    )

    assert _load_runtime_chat_contract(tmp_path) is None


def test_runtime_manifest_chat_contract_missing(tmp_path):
    assert _load_runtime_chat_contract(tmp_path) is None


def test_resolve_contract_thinking_overrides_visible():
    prefix, last_user = _resolve_contract_thinking_overrides(QWEN3_CONTRACT, "visible")
    assert prefix == "<|im_start|>assistant\n"
    assert last_user == ""


def test_resolve_contract_thinking_overrides_suppressed():
    prefix, last_user = _resolve_contract_thinking_overrides(
        QWEN3_CONTRACT, "suppressed"
    )
    assert "<think>" in prefix
    assert "/no_think" in last_user


def test_format_prompt_with_chat_contract_suppressed():
    prompt = _format_prompt_with_chat_contract(
        "hi", QWEN3_CONTRACT, thinking_mode="suppressed"
    )
    assert "/no_think" in prompt
    assert "<think>" in prompt


def test_format_prompt_with_chat_contract_visible():
    prompt = _format_prompt_with_chat_contract(
        "hi", QWEN3_CONTRACT, thinking_mode="visible"
    )
    assert "/no_think" not in prompt
    assert "<|im_start|>assistant\n" in prompt


def test_format_prompt_with_no_contract():
    prompt = _format_prompt_with_chat_contract("hi", None, thinking_mode="visible")
    assert prompt == "hi"


def test_instructions_use_contract_system_turn():
    session = FakeSession(chunks=("ok",))
    client = TestClient(
        create_app(session, model="fake-model", chat_contract=QWEN3_CONTRACT)
    )
    response = client.post(
        "/v1/responses",
        json={"model": "fake-model", "input": "hi", "instructions": "be terse"},
    )
    assert response.status_code == 200
    assert "<|im_start|>system\nbe terse<|im_end|>" in session.last_user


def test_request_rejects_model_that_is_not_loaded():
    client, _ = make_client()
    response = client.post(
        "/v1/responses", json={"model": "different-model", "input": "hi"}
    )
    assert response.status_code == 404


def test_request_rejects_tools_without_chat_templates():
    # No chat_templates => Model doesn't support tool calling
    client, _ = make_client()
    response = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "hi",
            "tools": [{"type": "function", "name": "lookup", "parameters": {}}],
        },
    )
    assert response.status_code == 501
    assert "tool protocol is undeclared" in response.json()["detail"]


def test_request_rejects_unsupported_tool_type():
    client, _ = make_client()
    response = client.post("/v1/responses", json={
        "model": "fake-model", "input": "search now",
        "tools": [{"type": "web_search"}],
    })
    assert response.status_code == 501
    assert "unsupported tool types" in response.json()["detail"]


def test_request_accepts_tools_with_chat_templates():
    session = FakeSession(chunks=('{"name":"lookup","arguments":{"q":"hi"}}',))
    client = TestClient(
        create_app(session, model="fake-model", chat_contract=QWEN3_CONTRACT, chat_templates=DUMMY_CHAT_TEMPLATES)
    )
    response = client.post(
        "/v1/responses",
        json={
            "model": "fake-model",
            "input": "hi",
            "tools": [{"type": "function", "name": "lookup", "parameters": {}}],
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "completed"


# --- Split-boundary stop-marker regression --------------------------------


def test_stop_marker_split_boundary_streaming_no_leak(monkeypatch):
    """Regression for SessionV8.generate split-boundary leak.

    Marker END split as ("hello EN", "D rest") must not leak "EN" into
    SSE deltas. The callback buffers the longest marker prefix.
    """
    import ctypes

    from ck_serve_v8 import SessionV8, _truncate_stop_markers

    class MockLib:
        def __init__(self, chunks):
            self.chunks = chunks

        def ck_session_v8_generate(self, session, req_ptr, callback, user_data, result_ptr):
            for i, c in enumerate(self.chunks):
                b = c.encode()
                buf = ctypes.create_string_buffer(b)
                rc = callback(user_data, i, buf, len(b), 0)
                if rc != 0:
                    break
            from ck_serve_v8 import _GenerateResult

            res = ctypes.cast(result_ptr, ctypes.POINTER(_GenerateResult)).contents
            res.prompt_tokens = 1
            res.generated_tokens = len(self.chunks)
            res.stop_reason = 1
            res.prefill_time_ms = 0
            res.decode_time_ms = 0
            return 0

        def ck_session_v8_last_error(self, session):
            return b""

        def ck_session_v8_cancel(self, session):
            pass

        def ck_session_v8_close(self, session):
            pass

    # split END across callbacks
    s = SessionV8.__new__(SessionV8)
    s.lib = MockLib(["hello EN", "D rest"])
    s.session = ctypes.c_void_p(1)
    deltas: list[str] = []

    def on_token(tid, txt):
        deltas.append(txt)
        return 0

    s.generate(None, "hi", max_tokens=10, temperature=0.7, top_p=1.0, on_token=on_token, stop_on_text=["END"])
    # No delta should contain marker text
    assert "".join(deltas) == "hello "
    assert "EN" not in "".join(deltas)
    assert _truncate_stop_markers("hello END rest", ["END"]) == "hello "

    # non-marker split must flush buffered prefix
    s2 = SessionV8.__new__(SessionV8)
    s2.lib = MockLib(["hello EN", "X rest"])
    s2.session = ctypes.c_void_p(1)
    deltas2: list[str] = []
    s2.generate(None, "hi", max_tokens=10, temperature=0.7, top_p=1.0, on_token=lambda tid, txt: deltas2.append(txt) or 0, stop_on_text=["END"])
    assert "".join(deltas2) == "hello ENX rest"

    # A natural end must flush a suffix that only resembles a marker prefix.
    s3 = SessionV8.__new__(SessionV8)
    s3.lib = MockLib(["hello EN"])
    s3.session = ctypes.c_void_p(1)
    deltas3: list[str] = []
    s3.generate(
        None,
        "hi",
        max_tokens=10,
        temperature=0.7,
        top_p=1.0,
        on_token=lambda tid, txt: deltas3.append(txt) or 0,
        stop_on_text=["END"],
    )
    assert "".join(deltas3) == "hello EN"

    # A long stream must scan only the bounded suffix that could start a
    # marker; rejoining/scanning the complete output per token is quadratic.
    import server.session_v8 as session_v8

    seen_lengths: list[int] = []
    original_truncate = session_v8.truncate_stop_markers

    def record_truncate(text, markers):
        seen_lengths.append(len(text))
        return original_truncate(text, markers)

    monkeypatch.setattr(session_v8, "truncate_stop_markers", record_truncate)
    s4 = SessionV8.__new__(SessionV8)
    s4.lib = MockLib(["a"] * 1024 + ["EN", "D rest"])
    s4.session = ctypes.c_void_p(1)
    deltas4: list[str] = []
    s4.generate(
        None, "hi", max_tokens=1026, temperature=0.7, top_p=1.0,
        on_token=lambda tid, txt: deltas4.append(txt) or 0, stop_on_text=["END"],
    )
    assert "".join(deltas4) == "a" * 1024
    assert len(seen_lengths) == 1027  # one call per token plus one final check
    assert max(seen_lengths[:-1]) <= len("END") + len(" rest")


def test_cancel_stale_does_not_cancel_active():
    """Regression for stale no-entry fallback.

    A stale in_progress response (store only, no active_streams entry)
    must return 409 and must NOT call session.cancel() on the active
    stream.
    """
    import threading
    import time
    import uuid
    import concurrent.futures

    from server.schemas.common import ResponseStatus

    class BlockingSession:
        def __init__(self):
            self.cancel_called = False

        def generate(self, system, user, *, max_tokens, temperature, top_p, on_token, flags=0, stop_on_text=(), stop_at_eos=False):
            for i in range(5):
                rc = on_token(i, f"chunk{i} ")
                if rc != 0:
                    break
                time.sleep(0.05)
            return {"prompt_tokens": 1, "generated_tokens": 5, "stop_reason": 1, "prefill_time_ms": 0, "decode_time_ms": 0}

        def cancel(self):
            self.cancel_called = True

        def close(self):
            pass

    session = BlockingSession()
    app = create_app(session, model="fake-model")
    client = TestClient(app)

    # Start an active streaming generation
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut = pool.submit(client.post, "/v1/responses", json={"model": "fake-model", "input": "hi", "stream": True})
        for _ in range(20):
            with app.state.active_streams_lock:
                if app.state.active_streams:
                    break
            time.sleep(0.05)
        assert app.state.active_streams, "active stream not registered"
        active_id = next(iter(app.state.active_streams))

        # Create stale store entry without active_streams
        stale_id = f"resp_{uuid.uuid4().hex[:24]}"
        with app.state.response_store_lock:
            app.state.response_store[stale_id] = {
                "id": stale_id,
                "object": "response",
                "created_at": int(time.time()),
                "completed_at": None,
                "status": ResponseStatus.in_progress,
                "error": None,
                "incomplete_details": None,
                "instructions": None,
                "metadata": {},
                "model": "fake-model",
                "output": [],
                "output_text": "",
                "parallel_tool_calls": True,
                "temperature": 0.7,
                "top_p": 1.0,
                "top_logprobs": None,
                "tool_choice": None,
                "tools": [],
                "truncation": None,
                "text": None,
                "user": None,
                "background": False,
                "conversation": None,
                "max_output_tokens": 512,
                "max_tool_calls": None,
                "moderation": None,
                "previous_response_id": None,
                "prompt": None,
                "prompt_cache_key": None,
                "prompt_cache_options": None,
                "prompt_cache_retention": None,
                "reasoning": None,
                "safety_identifier": None,
                "service_tier": None,
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
            }

        # Stale cancel must be 409 and must not touch active session
        session.cancel_called = False
        resp = client.post(f"/v1/responses/{stale_id}/cancel")
        assert resp.status_code == 409
        assert session.cancel_called is False, "stale cancel must not cancel active stream"
        assert app.state.response_store[stale_id]["status"] == ResponseStatus.in_progress

        # Active cancel must succeed
        resp2 = client.post(f"/v1/responses/{active_id}/cancel")
        assert resp2.status_code == 200
        assert session.cancel_called is True

        # Clean up streaming thread
        try:
            fut.result(timeout=5)
        except Exception:
            pass


class ExactPromptSession(FakeSession):
    def __init__(self):
        super().__init__(chunks=("answer",))
        self.encodes = []
        self.counts = []
        self.generated_ids = []

    def encode_prompt_once(self, prompt, capacity):
        self.encodes.append((prompt, capacity))
        return None if prompt == "overflow" else [2, 42, 13]

    def count_tokens(self, prompt):
        self.counts.append(prompt)
        return 100

    def generate(self, *args, prompt_ids=None, **kwargs):
        self.generated_ids.append(prompt_ids)
        return super().generate(*args, **kwargs)


@pytest.mark.parametrize("stream", [False, True])
def test_raw_prompt_reuses_admission_ids(stream):
    session = ExactPromptSession()
    client = TestClient(create_app(session, model="fake-model", context_length=16,
                                   flags=CK_SESSION_REQUEST_RAW_PROMPT))
    resp = client.post("/v1/responses", json={
        "model": "fake-model", "input": "hello", "max_output_tokens": 8, "stream": stream,
    })
    assert resp.status_code == 200
    assert "answer" in resp.text
    assert session.encodes == [("hello", 16)]
    assert session.counts == []
    assert session.generated_ids == [[2, 42, 13]]


@pytest.mark.parametrize("prompt, budget", [("overflow", 8), ("hello", 14)])
def test_exact_ids_reject_capacity_before_generation_and_release_lease(prompt, budget):
    session = ExactPromptSession()
    client = TestClient(create_app(session, model="fake-model", context_length=16,
                                   flags=CK_SESSION_REQUEST_RAW_PROMPT))
    resp = client.post("/v1/responses", json={
        "model": "fake-model", "input": prompt, "max_output_tokens": budget, "stream": True,
    })
    assert resp.status_code == 400
    assert session.generated_ids == []
    assert session.counts == (["overflow"] if prompt == "overflow" else [])
    followup = client.post("/v1/responses", json={
        "model": "fake-model", "input": "hello", "max_output_tokens": 8,
    })
    assert followup.status_code == 200
    assert session.generated_ids == [[2, 42, 13]]


def test_bounded_native_encode_uses_a_single_call():
    from server.session_v8 import SessionV8

    class Library:
        def __init__(self):
            self.calls = []

        def ck_session_v8_encode_prompt_ids(self, session, text, buffer, capacity):
            self.calls.append((text, capacity))
            if text == b"overflow":
                return -8
            if text == b"unsupported":
                return -5
            buffer[:3] = [2, 42, 13]
            return 3

    session = SessionV8()
    session.session = object()
    session.context_length = 16
    session.lib = Library()
    assert session.encode_prompt_once("hello", 16) == [2, 42, 13]
    assert session.encode_prompt_once("overflow", 16) is None
    assert session.encode_prompt_once("unsupported", 16) is None
    with pytest.raises(ValueError):
        session.encode_prompt_once("hello", 17)
    assert session.lib.calls == [(b"hello", 16), (b"overflow", 16), (b"unsupported", 16)]
