"""Protocol tests with a subprocess worker. No model accuracy claim."""
import hashlib
import json
import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from server.tests.test_vision_http import body
from server.vision_bundle import load, pin
from server.vision_http import create_app
from server.vision_tools import parse_call

TOOL = {"type":"function", "function":{"name":"lookup", "parameters":{
    "type":"object", "properties":{"number":{"type":"integer"}}, "required":["number"],
    "additionalProperties":False}}}
PROFILE = {"model":"test", "image_placeholder":"<image>", "identity":"pinned",
           "files":{"decoder/tool_protocol.json":"digest"}}

WORKER = '''import sys, json
p = json.load(sys.stdin)
if p.get("probe"):
    print(json.dumps(dict(type="complete", capabilities=dict(tools=True), bundle_identity="pinned")))
else:
    assert p["bundle_identity"] == "pinned" and p["tools"][0]["function"]["name"] == "lookup"
    if len(p["messages"]) == 1:
        text = '<tool_call>{"name":"lookup","arguments":{"number":42}}</tool_call>'
    else:
        assert p["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"number":42}
        assert p["messages"][2]["content"] == "paid"
        text = "Invoice paid"
    for part in [text[:5], text[5:]]:
        print(json.dumps(dict(type="delta", text=part)))
    print(json.dumps(dict(type="complete", finish_reason="stop", usage={})))
'''


def test_protocol_pin(tmp_path):
    template = tmp_path / "chat_template.jinja"
    template.write_text("{{tools}}")
    sidecar = tmp_path / "tool_protocol.json"
    meta = dict(schema="cke.v8.tool_protocol.v1", protocol="tagged_json",
                template_sha256=hashlib.sha256(template.read_bytes()).hexdigest())
    sidecar.write_text(json.dumps(meta))
    path = tmp_path / "pinned"
    with patch("server.vision_bundle.sha", return_value="digest"):
        path.write_text(json.dumps(pin(tmp_path,tmp_path,"tokens","vision","marker",tagged_tools=True)))
        assert load(path)["files"]["decoder/tool_protocol.json"] == "digest"
        template.write_text("different")
        with pytest.raises(ValueError):
            load(path)


@pytest.mark.parametrize("stream", [False, True])
def test_correlated_roundtrip(stream):
    with patch("server.vision_bundle.load",return_value=PROFILE):
        app = create_app("unused", command=[sys.executable,"-c",WORKER])
    url = "/v1/chat/completions"
    request = dict(body(), tools=[TOOL], stream=stream)
    with TestClient(app) as client:
        res = client.post(url, json=request)
        assert res.status_code == 200
        if stream:
            rows = [json.loads(row[6:])["choices"][0] for row in res.text.splitlines()
                    if row.startswith("data: {")]
            assert len(rows) == 2 and rows[-1]["finish_reason"] == "tool_calls"
            message = rows[0]["delta"]
            assert message["tool_calls"][0].pop("index") == 0
        else:
            choice = res.json()["choices"][0]
            assert choice["finish_reason"] == "tool_calls"
            message = choice["message"]
        call, = message["tool_calls"]
        assert call["function"]["name"] == "lookup"
        request.update(stream=False)
        result = {"role":"tool", "content":"paid", "tool_call_id":"wrong"}
        request["messages"].extend([message, result])
        assert client.post(url,json=request).status_code == 400
        result["tool_call_id"] = call["id"]
        args = call["function"]["arguments"]
        call["function"]["arguments"] = '{"number":"bad"}'
        assert client.post(url,json=request).status_code == 400
        call["function"]["arguments"] = args
        assert client.post(url,json=request).json()["choices"][0]["message"]["content"] == "Invoice paid"
        request["messages"].extend([message, result])
        assert client.post(url,json=request).status_code == 400


def test_reject_undeclared_function():
    with pytest.raises(ValueError):
        parse_call('<tool_call>{"name":"other","arguments":{}}</tool_call>',
                   {"lookup": TOOL["function"]["parameters"]})


def test_live_color_tool():
    """CK_VISION_TOOL_URL points to a running, explicitly pinned vision adapter."""
    import base64
    import os
    from pathlib import Path
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError

    url = os.getenv("CK_VISION_TOOL_URL")
    if not url:
        pytest.skip("set CK_VISION_TOOL_URL for generated image-to-tool acceptance")
    model = os.environ["CK_VISION_TOOL_MODEL"]
    fixtures = Path(__file__).resolve().parents[2] / "tests/fixtures/vision_http_acceptance"
    tool = {"type":"function", "function":{
        "name":"lookup_color", "description":"Look up a color code",
        "parameters":{"type":"object", "properties":{
            "color":{"type":"string", "enum":["blue","red"]}},
            "required":["color"], "additionalProperties":False}}}

    def send(payload):
        req = Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type":"application/json"})
        with urlopen(req, timeout=600) as res:
            if not payload.get("stream"):
                return json.load(res)
            assert res.headers.get_content_type() == "text/event-stream"
            events = [line[6:].strip() for line in res if line.startswith(b"data: ")]
            assert events.pop() == b"[DONE]"
            chunk, done, usage = map(json.loads, events)
            assert chunk["id"] == done["id"] == usage["id"]
            assert usage["choices"] == [] and usage["usage"]["completion_tokens"] > 0
            assert chunk["choices"][0]["finish_reason"] is None
            message = chunk["choices"][0]["delta"]
            if "tool_calls" in message:
                assert message["tool_calls"][0].pop("index") == 0
            assert done["choices"][0]["delta"] == {}
            done["choices"][0]["message"] = message
            return done

    def cancel_in_flight(payload):
        # Wait for actual native progress so the test exercises worker teardown.
        req = Request(url.rstrip("/") + "/v1/chat/completions",
                      json.dumps(dict(payload, stream=True)).encode(),
                      {"Content-Type":"application/json"})
        with urlopen(req, timeout=600) as stream:
            rid = stream.headers["X-Request-ID"]
            assert stream.readline().strip() == b": native stage"
            delete = Request(url.rstrip("/") + "/v1/requests/" + rid, method="DELETE")
            with urlopen(delete, timeout=30) as response:
                assert json.load(response) == {"request_id":rid, "status":"cancellation_requested"}
            events = [json.loads(line[6:]) for line in stream if line.startswith(b"data: ")]
            assert len(events) == 1 and "error" in events[0]
        with urlopen(url.rstrip("/") + "/health", timeout=30) as response:
            assert json.load(response)["busy"] is False

    with urlopen(url.rstrip("/") + "/v1/capabilities", timeout=60) as response:
        identity = json.load(response)["bundle_identity"]
    assert identity
    for filename, color, code in (("red-blue.png","red","K482"), ("blue-red.png","blue","N713")):
        uri = "data:image/png;base64," + base64.b64encode((fixtures / filename).read_bytes()).decode()
        messages = [{"role":"user", "content":[{"type":"image_url","image_url":{"url":uri}},
                     {"type":"text","text":"Call lookup_color once with the color on the left half of this image. "
                      "After the tool responds, reply with only its code."}]}]
        payload = dict(model=model, temperature=0, max_tokens=96, messages=messages, tools=[tool])
        if color == "blue":
            payload.update(stream=True, stream_options={"include_usage": True})
        else:
            # A text-only cache cannot represent the image or its position history.
            with pytest.raises(HTTPError) as rejected:
                send(dict(payload, prefix_cache=True))
            assert rejected.value.code == 400
            cancel_in_flight(payload)
        first = send(payload)
        choice, = first["choices"]
        assert choice["finish_reason"] == "tool_calls"
        message = choice["message"]
        call, = message["tool_calls"]
        assert call["function"]["name"] == "lookup_color"
        assert json.loads(call["function"]["arguments"]) == {"color":color}
        messages.extend([message, {"role":"tool","tool_call_id":call["id"],
                                   "content":json.dumps({"code":code}, separators=(",",":"))}])
        messages[-1]["tool_call_id"] = "call_wrong_" + call["id"]
        with pytest.raises(HTTPError) as rejected:
            send(payload)
        assert rejected.value.code == 400
        messages[-1]["tool_call_id"] = call["id"]
        second = send(payload)
        assert first["cke_evidence"]["bundle_identity"] == second["cke_evidence"]["bundle_identity"] == identity
        assert second["choices"][0]["finish_reason"] == "stop"
        assert second["choices"][0]["message"]["content"].strip() == code
