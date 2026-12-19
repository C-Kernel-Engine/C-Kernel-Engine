"""Exercise an OpenAI-compatible loopback server with a real OpenCode client.

The test exposes two local MCP tools. No arbitrary commands, paths or code
from the model reach the host. A successful process exit alone is insufficient.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

SOURCE = "def add(a, b):\n    return a - b\n"
TEST = 'from add import add\nassert add(2,3)==5\nassert add(-1,1)==0\nprint("PASS")\n'
TASK = (
    "In add.py change 'return a - b' to addition using change. Then call testcode. Reply only PASS or FAIL."
)
TOOLS = [
    dict(
        name="change",
        description="Replace the return expression in add.py",
        inputSchema={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    ),
    dict(name="testcode", description="Run test.py", inputSchema={"type": "object", "properties": {}}),
]


def check(root):
    # Ignore stale bytecode when two same-size edits occur in a single second.
    return (
        subprocess.run(
            [sys.executable, "-B", "test.py"], cwd=root, capture_output=True, timeout=10
        ).returncode
        == 0
    )


def perform(root, name, args):
    if name == "change" and set(args) == {"expression"}:
        # Models may supply the whole statement. Accept only this grammar.
        match = re.fullmatch(r"(?:return[ \t]+)?(a ?[+*/-] ?b)", args["expression"].strip())
        if not match:
            raise ValueError("invalid arithmetic expression")
        (root / "add.py").write_text(SOURCE.replace("a - b", match[1]))
        return "Saved add.py"
    if name == "testcode" and not args:
        return "PASS" if check(root) else "FAIL"
    raise ValueError("unsupported edit or arguments")


def mcp(root):
    for line in sys.stdin:
        req = json.loads(line)
        if "id" not in req:
            continue
        reply = {"jsonrpc": "2.0", "id": req["id"]}
        cmd = req["method"]
        if cmd == "initialize":
            reply["result"] = dict(
                protocolVersion=req["params"]["protocolVersion"],
                capabilities={"tools": {}},
                serverInfo={"name": "fixture", "version": "1"},
            )
        elif cmd == "tools/list":
            reply["result"] = {"tools": TOOLS}
        elif cmd == "tools/call":
            p = req["params"]
            try:
                text = perform(root, p["name"], p.get("arguments", {}))
                failed = False
            except (ValueError, TypeError, KeyError, AttributeError):
                text = "Expected a binary expression using a and b"
                failed = True
            reply["result"] = {"content": [{"type": "text", "text": text}], "isError": failed}
        elif cmd == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": "Unknown method"}
        print(json.dumps(reply), flush=True)


def config(port, model, context, output):
    provider = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "CKE",
        "options": {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": "local", "timeout": 3600000},
        "models": {model: {"name": model, "limit": {"context": context, "output": output}}},
    }
    agent = {
        "mode": "primary",
        "prompt": "Use tools. Be concise.",
        "permission": {"*": "deny", "code_change": "allow", "code_testcode": "allow"},
    }
    return {
        "enabled_providers": ["cke"],
        "provider": {"cke": provider},
        "model": "cke/" + model,
        "small_model": "cke/" + model,
        "agent": {"nano_test": agent, "title": {"disable": True}, "summary": {"disable": True}},
        "compaction": {"auto": False, "prune": False},
        "autoupdate": False,
        "share": "disabled",
        "mcp": {
            "code": {"type": "local", "command": [sys.executable, str(Path(__file__).resolve()), "--mcp"]}
        },
    }


def verify(events, root):
    actions = []
    passed = False
    answer = False
    for event in events:
        if event["type"] == "error":
            raise ValueError("OpenCode reported a client error")
        part = event.get("part", {})
        if event["type"] == "tool_use":
            answer = False
            tool = part["tool"]
            state = part["state"]
            if state["status"] != "completed" or tool not in ("code_change", "code_testcode"):
                raise ValueError("unapproved or failed action")
            if tool == "code_change":
                passed = False
            else:
                passed = "code_change" in actions and state["output"].strip() == "PASS"
            actions.append(tool)
        if event["type"] == "text" and passed:
            answer = bool(re.fullmatch(
                r"(?:(?:all |the )?tests? )?pass(?:ed)?[.!]?", part["text"].strip(), re.I
            ))
    if not passed or not answer:
        raise ValueError("missing edit, passing test tool or final status")
    if (root / "test.py").read_text() != TEST or not re.fullmatch(
        r"def add\(a, b\):\n    return a ?\+ ?b\n", (root / "add.py").read_text()
    ):
        raise ValueError("fixture or edit mismatch")
    if not check(root):
        raise ValueError("independent retest failed")
    return {"tools": actions, "test": "pass", "final_status": True}


def run(port, model, context, output, timeout):
    with tempfile.TemporaryDirectory(prefix="cke-") as path:
        folder = Path(path)
        root = folder / "task"
        root.mkdir()
        (root / "add.py").write_text(SOURCE)
        (root / "test.py").write_text(TEST)
        if check(root):
            raise ValueError("broken fixture passed before edit")
        settings = folder / "opencode.json"
        settings.write_text(json.dumps(config(port, model, context, output)))
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(folder),
            "OPENCODE_CONFIG": str(settings),
            "OPENCODE_DISABLE_MODELS_FETCH": "true",
            "OPENCODE_DISABLE_AUTOUPDATE": "true",
            "OPENCODE_DISABLE_DEFAULT_PLUGINS": "true",
        }
        proc = subprocess.run(
            ["opencode", "run", "--agent", "nano_test", "-m", "cke/" + model, "--format", "json", TASK],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
        return verify([json.loads(line) for line in proc.stdout.splitlines()], root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcp", action="store_true")
    parser.add_argument("--model", default="nano")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--output", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if args.mcp:
        mcp(Path.cwd())
    else:
        print(json.dumps(run(args.port, args.model, args.context, args.output, args.timeout)))
