"""One client-executed, tagged JSON function call per generated vision turn."""
import json
import re

from server.live import (_extract_tool_calls_from_text, _tool_syntax_for_protocol,
                         _validate_tool_schema_subset)
from server.schemas.chat import ChatTool


def declarations(body, marker):
    tools = body.get("tools")
    if not isinstance(tools, list) or not 1 <= len(tools) <= 32 or body.get("tool_choice", "auto") != "auto":
        raise ValueError("expected one to 32 functions with automatic selection")
    schemas = {}
    for item in tools:
        tool = ChatTool.model_validate(item, strict=True)
        fn = tool.function
        if (set(item) != {"type", "function"} or set(item["function"]) - {"name", "description", "parameters"}
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", fn.name) or fn.name in schemas
                or fn.parameters.get("type") != "object" or marker in json.dumps(item, ensure_ascii=False)):
            raise ValueError("invalid vision tool declaration")
        _validate_tool_schema_subset(fn.parameters)
        schemas[fn.name] = fn.parameters
    return schemas


def parse_call(text, schemas):
    calls, error, _ = _extract_tool_calls_from_text(
        text, set(schemas), tool_parameters=schemas, tool_syntax=_tool_syntax_for_protocol("tagged_json"))
    if error or len(calls) > 1:
        raise ValueError("invalid generated tool call")
    if not calls:
        return None
    call, = calls
    return {"id": call["call_id"], "type": "function",
            "function": {"name": call["name"], "arguments": call["arguments"]}}


def history(messages, schemas, marker):
    """Validate call/result pairs before passing ordinary message parts to image validation."""
    ordinary, pairs, ids = [], {}, set()
    pending = None
    for index, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError("invalid history")
        if pending is not None:
            if (set(msg) != {"role", "tool_call_id", "content"} or msg["role"] != "tool"
                    or msg["tool_call_id"] != pending or not isinstance(msg["content"], str)
                    or marker in msg["content"]):
                raise ValueError("missing or unrelated tool result")
            pairs[index] = msg
            pending = None
        elif "tool_calls" in msg:
            calls = msg["tool_calls"]
            if (msg.get("role") != "assistant" or set(msg) - {"role", "content", "tool_calls"}
                    or msg.get("content") not in (None, "") or not isinstance(calls, list)
                    or len(calls) != 1 or not isinstance(calls[0], dict) or not ordinary):
                raise ValueError("invalid assistant call")
            call = calls[0]
            fn = call.get("function")
            pending = call.get("id")
            if (set(call) != {"id", "type", "function"} or call["type"] != "function"
                    or not isinstance(pending, str) or not re.fullmatch(r"call_[a-zA-Z0-9_-]{1,96}", pending)
                    or pending in ids or not isinstance(fn, dict) or set(fn) != {"name", "arguments"}
                    or not isinstance(fn["arguments"], str) or not isinstance(fn["name"], str)):
                raise ValueError("invalid call identity")
            ids.add(pending)
            parsed = parse_call("<tool_call>" + json.dumps(fn) + "</tool_call>", schemas)
            if not parsed:
                raise ValueError("invalid arguments")
            arguments = json.loads(parsed["function"]["arguments"])
            if marker in json.dumps(arguments, ensure_ascii=False):
                raise ValueError("reserved placeholder")
            pairs[index] = dict(msg, content="", tool_calls=[
                dict(call, function=dict(fn, arguments=arguments))])
        else:
            ordinary.append(msg)
    if pending is not None:
        raise ValueError("missing tool result")
    return ordinary, pairs
