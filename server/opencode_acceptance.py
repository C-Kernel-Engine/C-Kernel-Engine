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
STEPWISE = (
    "Use both available tools, one after another. Step 1: fix add.py using code_change with an "
    "expression computing the sum of a and b. Step 2: call code_testcode to verify the result. "
    "Do not report PASS until the test actually ran. Step 3: reply with the test status."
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


class TaskFailure(ValueError):
    """A failed acceptance with structured evidence safe to print."""

    def __init__(self, report):
        super().__init__(", ".join(report["errors"]))
        self.report = report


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
    # Recheck a safe edit independently even if the model did not report
    # its status in the required form. Never execute an unverified file.
    fixture = (root / "test.py").read_text() == TEST
    edited = bool(re.fullmatch(
        r"def add\(a, b\):\n    return a ?\+ ?b\n", (root / "add.py").read_text()
    ))
    retest = "skipped"
    if fixture and edited:
        retest = "pass" if check(root) else "fail"
    errors = []
    if not fixture or not edited:
        errors.append("fixture or edit mismatch")
    if not passed:
        errors.append("missing edit followed by passing test tool")
    if not answer:
        errors.append("missing or invalid final status after passing test")
    if retest == "fail":
        errors.append("independent retest failed")
    if errors:
        raise TaskFailure(dict(status="fail", tools=actions, errors=errors,
                               fixture_intact=fixture, expected_edit=edited,
                               test_tool_passed=passed, independent_retest=retest,
                               final_status=answer))
    return {"tools": actions, "test": "pass", "final_status": True}


def task_prompt(*, stepwise=False, no_think=False, exact_status=False):
    prompt = STEPWISE if stepwise else TASK
    if exact_status:
        prompt += " Reply only PASS or FAIL."
    return ("/no_think " if no_think else "") + prompt


def run(port, model, context, output, timeout, *, stepwise=False, no_think=False, exact_status=False):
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
            ["opencode", "run", "--agent", "nano_test", "-m", "cke/" + model, "--format", "json",
             task_prompt(stepwise=stepwise, no_think=no_think, exact_status=exact_status)],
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
    parser.add_argument("--stepwise", action="store_true",
                        help="Run the supplemental explicit-steps prompt with the same verifier")
    parser.add_argument("--no-think", action="store_true", help="Prefix the publisher /no_think directive")
    parser.add_argument("--exact-status", action="store_true", help="Ask explicitly for a bare status")
    args = parser.parse_args()
    if args.mcp:
        mcp(Path.cwd())
    else:
        options = dict(stepwise=args.stepwise, no_think=args.no_think, exact_status=args.exact_status)
        try:
            report = run(args.port, args.model, args.context, args.output, args.timeout,
                         **options)
        except TaskFailure as exc:
            print(json.dumps(dict(exc.report, **options)))
            sys.exit(1)
        report.update(options)
        print(json.dumps(report))
