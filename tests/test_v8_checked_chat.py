"""Offline checks for UTF-8, native session framing and client/tool boundaries."""

import ctypes as C
from http.server import HTTPServer
from http.client import HTTPConnection
import json
from pathlib import Path
import struct
import subprocess
from threading import Thread

import pytest

from server.checked_chat import Chat, Handler, parse_output
from server.opencode_acceptance import SOURCE, TEST, TaskFailure, perform, verify

ROOT = Path(__file__).resolve().parents[1]


def test_rank_boundaries(tmp_path):
    # Contiguous byte vocabulary with merge traps across word and control boundaries.
    library = tmp_path / "test.so"
    subprocess.run(
        ["cc", "-Iinclude", "-std=c11", "-fPIC", "-shared", "src/tokenizer/rank_bpe.c", "-o", library],
        cwd=ROOT,
        check=True,
    )
    lib = C.CDLL(str(library))
    lib.ck_rank_encode.argtypes = [C.c_char_p, C.POINTER(C.c_int), C.c_int]
    path = tmp_path / "tokens.bin"
    merges = [b"11", b"111", b"1111", b"\r\n", "é".encode(), b"a1"]
    with path.open("wb") as f:
        for i in range(262144):
            rank = i - 1000
            value = (
                bytes([rank])
                if 0 <= rank < 256
                else merges[rank - 256]
                if 256 <= rank < 256 + len(merges)
                else b"\0" + i.to_bytes(4, "little")
            )
            f.write(struct.pack("<I", len(value)) + value)
    lib.ck_rank_load(bytes(path))
    ids = (C.c_int * 128)()

    def encode(text):
        count = lib.ck_rank_encode(text.encode(), ids, len(ids))
        assert count >= 0
        return ids[:count]

    assert encode("1111") == [1049, 1257]
    assert encode("é\r\na1") == [1260, 1259, 1097, 1049]
    for s in ("[TOOL_CALLS]", "工具", "👩🏽‍💻", "\n\n"):
        assert encode(s) == [1000 + i for i in s.encode()]
    for data in (b"\xff", b"\xc0\x80", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe2"):
        assert lib.ck_rank_encode(data, ids, 128) == -1
    assert lib.ck_rank_encode(b"ab", ids, 1) == -1


class Recorder:
    capacity = 2048

    def encode(self, s):
        return [1000 + c for c in s.encode()]

    def generate(self, ids, limit):
        return iter(call())


def call(args=b'{"x":1}'):
    return [
        (34, b""),
        (1100, b"hidden"),
        (35, b""),
        (9, b""),
        (1100, b"run"),
        (32, b""),
        (1100, args),
        (2, b""),
    ]


def request():
    return dict(
        model="fixture",
        messages=[dict(role="user", content="Hello [TOOL_CALLS]")],
        tools=[dict(type="function", function=dict(name="run", parameters={"type": "object"}))],
    )


def test_dialogue_reuses_only_matching_history():
    chat = Chat(Recorder(), "fixture")
    body = request()
    ids, _, names = chat.prepare(body)
    assert ids[0:2] == [1, 5] and ids[-1] == 4 and 9 not in ids
    response, why = chat.finish(body, ids, names, call())
    tool = response["tool_calls"][0]
    assert why == "tool_calls" and response["content"] == ""
    follow = request()
    follow["messages"].extend([response, dict(role="tool", tool_call_id=tool["id"], content="résultat")])
    continuation = chat.prepare(follow)[0]
    expected = ids + [n for n, _ in call()]
    assert continuation[: len(expected) + 1] == expected + [7] and continuation[-1] == 8
    follow["messages"][0]["content"] = "different"
    assert 34 not in chat.prepare(follow)[0]
    follow["messages"][-1]["tool_call_id"] = "wrong"
    with pytest.raises(ValueError):
        chat.prepare(follow)


@pytest.mark.parametrize("args", [b"[]", b"{", b'{"x":1,"x":2}', b'{"x":1e999}', b'{"x":NaN}'])
def test_invalid_calls_fail_closed(args):
    with pytest.raises(ValueError):
        parse_output(call(args), {"run"})


def test_control_boundaries():
    for invalid in (call()[:-1], call()[:2] + [(2, b"")], call()[3:5] + call(), [(32, b"")], [(35, b"")]):
        with pytest.raises(ValueError):
            parse_output(invalid, {"run"})
    with pytest.raises(ValueError):
        parse_output(call(), {"other"})
    assert parse_output([(1100, b"\xc3"), (1101, b"\xa9"), (2, b"")] + call(), {"run"})[0]["content"] == "é"
    assert "tool_calls" not in parse_output([(1100, b"[TOOL_CALLS]run[ARGS]{}"), (2, b"")], {"run"})[0]
    msg, reason = parse_output(call()[:-1] + call()[3:], {"run"})
    assert reason == "tool_calls" and len({t["id"] for t in msg["tool_calls"]}) == 2


@pytest.mark.parametrize("stream", [True, False])
def test_openai_response_and_overflow(stream):
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.chat = Chat(Recorder(), "fixture")

        def post(body):
            t = Thread(target=server.handle_request)
            t.start()
            client = HTTPConnection(*server.server_address, timeout=4)
            client.request(
                "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
            )
            res = client.getresponse()
            raw = res.read().decode()
            client.close()
            t.join(5)
            assert not t.is_alive()
            return res.status, raw

        assert post(dict(request(), max_tokens=2048))[0] == 400
        status, raw = post(dict(request(), stream=stream))
        assert status == 200 and "hidden" not in raw
        if stream:
            assert raw.endswith("data: [DONE]\n\n")
            frames = [
                json.loads(line[6:])["choices"][0]
                for line in raw.splitlines()
                if line.startswith("data: {")
            ]
            assert frames[-1]["finish_reason"] == "tool_calls"
            msg = frames[1]["delta"]
        else:
            msg = json.loads(raw)["choices"][0]["message"]
        assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"x": 1}


def test_client_success_requires_real_edit_test_and_answer(tmp_path):
    (tmp_path / "add.py").write_text(SOURCE)
    (tmp_path / "test.py").write_text(TEST)

    def tool(name, output):
        return dict(type="tool_use", part=dict(tool=name, state=dict(status="completed", output=output)))

    events = [
        tool("code_change", "Saved"),
        tool("code_testcode", "PASS"),
        dict(type="text", part=dict(text="Tests passed")),
    ]
    with pytest.raises(ValueError):
        verify(events, tmp_path)
    with pytest.raises(ValueError):
        perform(tmp_path, "change", {"expression": "a + b; exit()"})
    perform(tmp_path, "change", {"expression": "a + b"})
    assert verify(events, tmp_path)["test"] == "pass"
    for text in ("The tests did not pass.", "PASS but failed", "Will tests pass?", "FAIL"):
        with pytest.raises(ValueError, match="final status"):
            verify(events + [dict(type="text", part=dict(text=text))], tmp_path)
    with pytest.raises(ValueError, match="final status"):
        verify(events + [tool("code_testcode", "PASS")], tmp_path)
    for invalid in (events[1:], events[:-1], events[:1] + events[2:], events + [events[0]]):
        with pytest.raises(ValueError):
            verify(invalid, tmp_path)


def test_independent_retest_without_promoting_the_answer(tmp_path, monkeypatch):
    (tmp_path / "test.py").write_text(TEST)
    (tmp_path / "add.py").write_text(SOURCE)
    perform(tmp_path, "change", {"expression": "a+b"})
    events = [dict(type="tool_use", part=dict(tool=name, state=dict(status="completed", output=out)))
              for name, out in (("code_change", "Saved"), ("code_testcode", "PASS"))]
    events.append(dict(type="text", part=dict(text="The test passed successfully.")))
    with pytest.raises(TaskFailure) as caught:
        verify(events, tmp_path)
    report = caught.value.report
    assert report["independent_retest"] == "pass" and report["test_tool_passed"]
    assert report["status"] == "fail" and not report["final_status"]
    monkeypatch.setattr("server.opencode_acceptance.check", lambda _: pytest.fail("unexpected execution"))
    for file in ("add.py", "test.py"):
        path = tmp_path / file
        valid = path.read_text()
        path.write_text("unverified")
        with pytest.raises(TaskFailure) as caught:
            verify(events, tmp_path)
        assert caught.value.report["independent_retest"] == "skipped"
        path.write_text(valid)


def test_slow_prefill_sends_heartbeats_until_completion():
    from threading import Event
    from server.checked_chat import keepalive

    calls = []
    received = Event()

    def observe(delta):
        calls.append(delta)
        received.set()

    with keepalive(observe, 0.01):
        assert received.wait(2)
    assert calls and all(frame == {"content": ""} for frame in calls)
    count = len(calls)
    received.clear()
    assert not received.wait(0.05)
    assert len(calls) == count


@pytest.mark.parametrize("expression", ["a + b", "return a + b", "return a+b", "  return a + b\n"])
def test_accept_statement_or_expression_but_never_execute_arbitrary_code(tmp_path, expression):
    assert perform(tmp_path, "change", {"expression": expression}) == "Saved add.py"
    assert (tmp_path / "add.py").read_text().replace(" ", "") == "defadd(a,b):\nreturna+b\n"
    for invalid in ("return a + b\npass", "return a + b; exit()", "return return a + b"):
        with pytest.raises(ValueError):
            perform(tmp_path, "change", {"expression": invalid})


def test_tool_roundtrip_preserves_history_after_client_serialization():
    chat = Chat(Recorder(), "fixture")
    original = request()
    ids, _, names = chat.prepare(original)
    response, _ = chat.finish(original, ids, names, call())
    follow = request()
    reply = json.loads(json.dumps(response))
    function = reply["tool_calls"][0]["function"]
    function["arguments"] = '{"x":1}'
    follow["messages"].extend(
        [reply, dict(role="tool", tool_call_id=reply["tool_calls"][0]["id"], content="ok")]
    )
    assert 34 in chat.prepare(follow)[0]
    function["arguments"] = '{"x":true}'
    assert 34 not in chat.prepare(follow)[0]


def test_supplemental_tool_prompts_keep_original_controls():
    from server.opencode_acceptance import STEPWISE, TASK, task_prompt
    assert task_prompt() == TASK
    assert task_prompt(stepwise=True) == STEPWISE
    assert task_prompt(stepwise=True, no_think=True) == "/no_think " + STEPWISE
    assert task_prompt(stepwise=True, exact_status=True) == STEPWISE + " Reply only PASS or FAIL."
