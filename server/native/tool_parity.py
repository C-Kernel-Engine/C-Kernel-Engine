"""Compare native tool prompts with provider Jinja through the CKE token cache.

Run against a disposable serial text worker with raw Responses, one resident
slot and suppressed thinking. The server performs both tokenizations. A final
probe token lets the worker reuse every prompt ID without needing old logits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import secrets

import httpx

from server.chat_render import render_selected_template


def check(client, template):
    tools = [dict(type="function", function=dict(name="lookup", description='Path /tmp/a, label: "café"',
             parameters=dict(type="object", properties=dict(n=dict(type="integer")), required=["n"])))]
    messages = [dict(role="system", content="Use these tools."), dict(role="user", content="lookup")]
    rows = []
    for phase in ("initial", "result"):
        prompt = render_selected_template(template, messages, tools=tools, effective_thinking="suppressed")
        options = dict(temperature=0, user=secrets.token_hex(12))
        chat = client.post("/v1/chat/completions", json=dict(
            messages=messages, tools=tools, max_tokens=1, **options)).raise_for_status().json()
        raw = client.post("/v1/responses", json=dict(
            input=prompt + "X", max_output_tokens=1, **options)).raise_for_status().json()
        n = chat["usage"]["prompt_tokens"]
        state = raw["performance"]["prefix_cache"]
        if (n <= 0 or state["previous_request_id"] != chat["id"] or
                state["reused_tokens"] != n or state["suffix_tokens"] != 1 or
                raw["usage"]["input_tokens"] != n + 1):
            raise ValueError(f"{phase} failed exact prefix check: {state['reused_tokens']} of {n} "
                             f"IDs reused, {state['suffix_tokens']} suffix IDs. Check worker mode, "
                             "template rendering and probe token boundary.")
        rows.append(dict(phase=phase, prompt_tokens=n, reused_tokens=state["reused_tokens"]))
        messages.extend([dict(role="assistant", content="", tool_calls=[
            dict(type="function", id="abc", function=dict(name="lookup", arguments='{"n": 3}'))]),
            dict(role="tool", tool_call_id="abc", content="answer")])
    return dict(template_sha256=hashlib.sha256(template.encode()).hexdigest(), probes=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    source = (args.bundle / "chat_template.jinja").read_bytes().decode("utf-8")
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=180) as client:
        print(json.dumps(check(client, source), indent=2))
