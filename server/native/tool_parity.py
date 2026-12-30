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


def check(client, template, *, protocol="chatml_json_v1"):
    from server.schemas.tool_definitions import FunctionTool

    if protocol not in {"gemma4_dsl_v1", "qwen_xml", "qwen_code_xml", "qwen_code_xml_raw_v2", "chatml_json_v1", "nemotron_toolcall_v1", "muse_atem_v1"}:
        raise ValueError("unsupported tool probe protocol")
    tools = [dict(type="function", function=dict(name="lookup", description='Path /tmp/a, label: "café"',
             parameters=dict(type="object", properties=dict(n=dict(type="integer")), required=["n"])))]
    messages = [dict(role="system", content="Use these tools."), dict(role="user", content="lookup")]
    rows = []
    for phase in ("initial", "result"):
        history = json.loads(json.dumps(messages))
        if protocol != "chatml_json_v1" and phase == "result":
            fn = history[2]["tool_calls"][0]["function"]
            fn["arguments"] = json.loads(fn["arguments"])
        schemas = tools
        if protocol in {"nemotron_toolcall_v1", "muse_atem_v1"}:
            schemas = [FunctionTool(**tool["function"]).model_dump() for tool in tools]
        if protocol == "gemma4_dsl_v1":
            from server.live import _gemma_template_tool
            schemas = [_gemma_template_tool(FunctionTool(**t["function"])) for t in tools]
        prompt = render_selected_template(template, history, tools=schemas, effective_thinking="suppressed",
                                          renderer_tokens={"bos_token": "<|begin_of_text|>"}
                                          if protocol == "muse_atem_v1" else {"bos_token": ""} if protocol == "gemma4_dsl_v1" else None)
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
    return dict(protocol=protocol, template_sha256=hashlib.sha256(template.encode()).hexdigest(), probes=rows)


def probe(bundle, port, circuit_id=None):
    """Require an exact circuit binding before counting any matched IDs."""
    source = (bundle / "chat_template.jinja").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    circuits = Path(__file__).resolve().parents[2] / "version/v8/circuits"
    paths = circuits.glob("*.json")
    if circuit_id is not None:
        filename = circuit_id + ".json"
        if not circuit_id or Path(filename).name != filename:
            raise ValueError("expected a circuit basename")
        paths = [circuits / filename]
    protocols = set()
    for path in paths:
        declarations = json.loads(path.read_text()).get("contract", {})
        pin = declarations.get("chat_contract_by_template_sha256", {}).get(digest, {})
        if pin.get("tool_protocol"):
            from scripts.chat_contract import resolve_tool_variant
            protocol, variant = resolve_tool_variant(bundle, pin)
            if protocol:
                protocols.add((protocol, variant))
    if len(protocols) != 1:
        raise ValueError("expected a unique pinned native tool protocol for this template")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=300) as client:
        protocol, variant = protocols.pop()
        return check(client, (variant or source).decode("utf-8"), protocol=protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    print(json.dumps(probe(args.bundle, args.port), indent=2))
