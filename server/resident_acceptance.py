"""Opt-in generated bundle acceptance. Run one bundle per process."""
import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from . import session_v8 as native
from .live import create_app
from .serving_bundle import runtime_auto_bos_token, runtime_renderer_tokens
from version.v8.scripts.ck_chat_completions_v8 import add_chat_completions_route


def check(session, budget, template, bundle, extra_repeats):
    try:
        session.enable_resident_slots(2, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("unbudgeted allocation")
    app = create_app(session, model="probe", context_length=session.context_length,
                     renderer_tokens=runtime_renderer_tokens(bundle) if template else None,
                     auto_bos_token_text=runtime_auto_bos_token(bundle) if template else None,
                     chat_template=template, allow_untemplated=not template,
                     flags=native.CK_SESSION_REQUEST_RAW_PROMPT,
                     resident_prefix=True, resident_slots=2, resident_extra_bytes=budget,
                     extra_route_registrar=add_chat_completions_route)
    reports = []
    with TestClient(app) as client:
        def request(owner, text):
            response = client.post("/v1/responses", json=dict(
                model="probe", input=text, temperature=0, user=owner, max_output_tokens=4))
            response.raise_for_status()
            body = response.json()
            perf = body["performance"]
            state = perf["prefix_cache"]
            assert state["request_id"] == body["id"]
            assert state["suffix_tokens"] + state["reused_tokens"] == body["usage"]["input_tokens"]
            reports.append(dict(state=state, usage=body["usage"], prefill_ms=perf["prefill_ms"]))
            return body["output_text"], state

        if template:
            messages = [dict(role="user", content="What is the capital of France?")]
            for _ in range(2):
                response = client.post("/v1/chat/completions", json=dict(
                    model="probe", messages=messages, temperature=0, user="A", max_tokens=16))
                response.raise_for_status()
                body = response.json()
                reports.append(dict(state=body["cke_performance"]["prefix_cache"], usage=body["usage"]))
                messages.extend([body["choices"][0]["message"], dict(role="user", content="And Spain?")])
            return reports

        text = " abc" * 64
        first, a = request("A", text)
        extended = text + first + " tool result: valid" + " abc" * extra_repeats
        _, b = request("B", extended)
        second, resumed = request("A", extended)
        assert b["slot"] != a["slot"] and b["reused_tokens"] == 0
        assert resumed["previous_request_id"] == a["request_id"]
        assert resumed["session_id"] == a["session_id"] != b["session_id"]
        assert resumed["reused_tokens"] == a["committed_tokens"] > 0
        assert a["committed_generated_tokens"] > 0
        # Repeat the same schedule without interference on the evicted B slot.
        first_control, c = request("C", text)
        second_control, control = request("C", extended)
        assert c["evicted"] and c["slot"] == b["slot"]
        assert control["reused_tokens"] == resumed["reused_tokens"]
        assert (first, second) == (first_control, second_control)
        # Verify a stale ticket cannot advance another sequence, even if
        # the caller supplies the current position.
        state = app.state.prefix_cache._states["user:C"]
        for epoch, position in ((state.generation - 1, len(state.tokens)),
                                (state.generation, len(state.tokens) - 1)):
            try:
                session.generate(None, "", max_tokens=1, temperature=0, top_p=1,
                                 on_token=lambda *_: 0, prompt_ids=state.tokens[-1:],
                                 flags=native.CK_SESSION_REQUEST_RAW_PROMPT |
                                 native.CK_SESSION_REQUEST_CONTINUE_STATE,
                                 resident=(epoch, position, state.slot))
            except native.SessionError as error:
                assert error.status == -1
            else:
                raise AssertionError("stale resident state accepted")
        assert len({r["state"]["request_id"] for r in reports}) == len(reports)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--extra-bytes", type=int, required=True)
    parser.add_argument("--extra-repeats", type=int, default=0,
                        help="Append this many additional repeated input pieces to the tool result")
    parser.add_argument("--chat", action="store_true", help="Report template prefix stability")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.extra_repeats < 0 or (args.chat and args.extra_repeats):
        parser.error("extra repeats require the raw probe and a nonnegative count")
    if not __debug__:
        parser.error("acceptance checks require assertions")
    capacity = json.loads((args.bundle / "layout_decode.json").read_text())["config"]["context_length"]
    template = (args.bundle / "chat_template.jinja").read_text() if args.chat else ""
    session = native.SessionV8.open(args.bundle, context_length=capacity, num_threads=args.threads)
    try:
        reports = check(session, args.extra_bytes, template, args.bundle, args.extra_repeats)
        args.out.write_text(json.dumps(reports, indent=2) + "\n")
    finally:
        session.close()


if __name__ == "__main__":
    main()
