"""Resident state ownership and exact evaluated-token boundaries."""
import json

import pytest
from fastapi.testclient import TestClient

from server.live import create_app
from server.prefix_checkpoint import ResidentPrefix
from server.session_v8 import CK_SESSION_REQUEST_RAW_PROMPT as RAW, SessionError
from server.tests.test_prefix_checkpoint import FakeSession
from version.v8.scripts.ck_chat_completions_v8 import add_chat_completions_route


class Native(FakeSession):
    broken = False

    def enable_resident_slots(self, slots, budget):
        if budget < 128 * (slots - 1):
            raise ValueError("budget")
        return 128 * (slots - 1)

    def generate(self, _system, prompt, *, prompt_ids, resident, on_token=None, **kwargs):
        epoch, used, slot = resident
        self.prefills.append((resident, tuple(prompt_ids)))
        if on_token:
            on_token(88, "X")
            on_token(89, "Y")
        # Y was sampled at the generation limit and never evaluated.
        end = used + len(prompt_ids) + 1 + self.broken
        return dict(prompt_tokens=len(prompt_ids), generated_tokens=2,
                    prefill_time_ms=1., decode_time_ms=1., stop_reason=2,
                    _resident=(len(self.prefills), end, 0, (88,)))


def app(session, **kwargs):
    return create_app(session, model="test", context_length=512,
                      chat_template="", allow_untemplated=True, flags=RAW,
                      resident_prefix=True, extra_route_registrar=add_chat_completions_route,
                      **kwargs)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("chat", [True, False])
def test_commit_only_evaluated_tokens(chat, stream):
    session = Native()
    with TestClient(app(session)) as client:
        for text in ("abc", "abcXY tool"):
            args = dict(model="test", stream=stream, user="alice")
            if chat:
                args.update(messages=[dict(role="user", content=text)], max_tokens=2)
                if stream:
                    args["stream_options"] = {"include_usage": True}
            else:
                args.update(input=text, max_output_tokens=2)
            response = client.post("/v1/chat/completions" if chat else "/v1/responses", json=args)
            assert response.status_code == 200
            assert "_resident" not in response.text
            if stream:
                rows = [json.loads(line[6:]) for line in response.iter_lines()
                        if line.startswith("data: {")]
                data = rows[-1] if chat else rows[-1]["response"]
            else:
                data = response.json()
        if chat:
            assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == 4
        else:
            cache = data["performance"]["prefix_cache"]
            assert cache["request_id"] == data["id"] != cache["previous_request_id"]
            assert cache["reused_tokens"] == 4
            assert cache["committed_generated_tokens"] == 1
        assert session.prefills[-1] == ((1, 4, 0), tuple(b"Y tool"))
        assert not session.snapshots


def run(cache, key, rid, prompt, cancelled=lambda: False):
    return cache.generate(prompt, owner_key=key, request_id=rid, prompt_ids=None,
                          flags=RAW, max_tokens=2, cancelled=cancelled)["prefix_cache"]


def test_switch_evict_and_late_cancel():
    cache = ResidentPrefix(Native(), 2, 128)
    a = run(cache, "a", "1", "abc")
    b = run(cache, "b", "2", "abcXY")
    assert b["slot"] != a["slot"] and not b["reused_tokens"]
    resumed = run(cache, "a", "3", "abcXY")
    assert resumed["session_id"] == a["session_id"] != b["session_id"]
    cache.discard("a", request_id="1")
    assert run(cache, "c", "4", "abcXY")["evicted"]
    assert run(cache, "a", "5", "abcXYXY")["reused_tokens"] == 6
    assert not run(cache, "b", "6", "abcXYXY")["reused_tokens"]


@pytest.mark.parametrize("changed", ["ab", "abcX", "abZX", "abcY tool"])
def test_never_rewind_partial_state(changed):
    cache = ResidentPrefix(Native())
    run(cache, "a", "1", "abc")
    assert not run(cache, "a", "2", changed)["reused_tokens"]


def test_rejection_preserves_state_mutation_failure_invalidates_it():
    cache = ResidentPrefix(Native())
    run(cache, "a", "1", "abc")
    with pytest.raises(SessionError):
        run(cache, "b", "2", "a"*512)
    cache.session.broken = True
    with pytest.raises(SessionError):
        run(cache, "a", "3", "abcXY")
    assert cache.session.prefills[-1][0] == (1, 4, 0)
    cache.session.broken = False
    assert not run(cache, "a", "4", "abcXY")["reused_tokens"]
    cancelled = iter([False, True])
    run(cache, "a", "5", "abcXYXY", lambda: next(cancelled))
    assert not run(cache, "a", "6", "abcXYXYXY")["reused_tokens"]


def test_exclusive_and_bounded():
    with pytest.raises(ValueError):
        app(Native(), prefix_cache_bytes=512)
    with pytest.raises(ValueError):
        app(Native(), resident_slots=2)


def test_shared_cache_key_does_not_override_user():
    with TestClient(app(Native(), resident_slots=2, resident_extra_bytes=128)) as client:
        for user, text, reuse in [("a", "abc", 0), ("b", "abcXY", 0), ("a", "abcXY", 4)]:
            result = client.post("/v1/responses", json=dict(
                model="test", user=user, prompt_cache_key="same", input=text, max_output_tokens=2))
            perf = result.json()["performance"]
            assert perf["prefix_cache"]["reused_tokens"] == reuse
            assert perf["prefill_tokens_per_sec"] == (len(text) - reuse) * 1000
