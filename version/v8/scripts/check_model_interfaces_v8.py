"""Exercise compiled text regression families through public interfaces on Linux."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

from certify_independent_deployment_v8 import check_deployment
from run_regression_v8 import (
    ROOT,
    load_families,
    load_prompts,
    _resolve_gguf_path,
    assess_coherence,
    normalize_assistant_output,
)

RUN = Path(__file__).with_name("cks-v8-run")
REG = ROOT / "version/v8/regression"
CAPITAL = load_prompts(REG / "prompts.json")["france_capital"]
QUESTION = CAPITAL.prompt
COPY = "Copy this exact sequence twice: red blue green red blue green red blue green red blue green"


def check_lookup(base, lookup):
    for key in ("prompt_ids", "token_ids", "stop_reason"):
        if not base[key] or base[key] != lookup[key]:
            raise ValueError(f"prompt lookup diverged at {key}")
    for key in ("drafted", "accepted", "rejected"):
        if type(lookup[key]) is not int or lookup[key] < 0:
            raise ValueError(f"invalid counter {key}")
    if lookup["accepted"] + lookup["rejected"] > lookup["drafted"]:
        raise ValueError("inconsistent lookup counters")
    return {
        "status": "pass" if lookup["drafted"] else "unexercised",
        **{k: lookup[k] for k in ("drafted", "accepted", "rejected")},
    }


def check_native_http(url, expected):
    request = {"model": "local", "messages": [{"role": "user", "content": QUESTION}],
               "temperature": 0, "max_tokens": CAPITAL.max_tokens}

    def post(payload):
        req = urllib.request.Request(url + "chat/completions", payload, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)

    first = post(json.dumps(request).encode())
    if first["choices"][0]["message"]["content"].strip() != expected["text"].strip():
        raise ValueError("native HTTP text differs from CLI")
    if first["usage"]["prompt_tokens"] != len(expected["prompt_ids"]):
        raise ValueError("native HTTP prompt length differs")
    for body, status in [(b"{", 400), (b"x" * 65537, 413),
                         (json.dumps(dict(request, stream=True)).encode(), 400),
                         (json.dumps(dict(request, tools=[])).encode(), 400),
                         (json.dumps(dict(request, messages=request["messages"] * 2)).encode(), 400)]:
        try:
            post(body)
        except urllib.error.HTTPError as exc:
            if exc.code != status:
                raise
        else:
            raise ValueError("native server accepted an unsupported request")
    post(json.dumps(dict(request, messages=[dict(role="user", content="Say hello.")])).encode())
    if post(json.dumps(request).encode()) != first:
        raise ValueError("native HTTP request isolation failed")
    return {"text": first["choices"][0]["message"]["content"], "repeat": True}


def serve(model, name, log, *, host=None, expected=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1/"
    proc = subprocess.Popen(
        [host, "--server", model, "--port", str(port)] if host else
        [RUN, "serve", model, "--no-build", "--model-name", name, "--host", "127.0.0.1", "--port", str(port)],
        env=dict(os.environ, PATH="/nonexistent") if host else None,
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError("server exited before readiness")
            try:
                with urllib.request.urlopen(url + "models", timeout=1) as r:
                    models = json.load(r)["data"]
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError("server readiness")
        if name not in [v["id"] for v in models]:
            raise ValueError("missing model")
        if host:
            return check_native_http(url, expected)
        outputs = []
        for stream in (False, True):
            data = dict(
                model=name,
                messages=[dict(role="user", content=QUESTION)],
                temperature=0,
                max_tokens=CAPITAL.max_tokens,
                stream=stream,
            )
            req = urllib.request.Request(
                url + "chat/completions", json.dumps(data).encode(), {"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=120) as res:
                if not stream:
                    outputs.append(json.load(res)["choices"][0]["message"]["content"].strip())
                    continue
                parts = []
                for line in res:
                    if line.strip() == b"data: [DONE]":
                        break
                    if line.startswith(b"data: "):
                        for choice in json.loads(line[6:]).get("choices", []):
                            parts.append(choice["delta"].get("content") or "")
                else:
                    raise ValueError("missing stream terminator")
                outputs.append("".join(parts).strip())
        if not outputs[0] or outputs[0] != outputs[1]:
            raise ValueError(f"empty or inconsistent HTTP responses {outputs!r}")
        body = dict(
            model=name, input=QUESTION, temperature=0, max_output_tokens=CAPITAL.max_tokens, stream=False
        )
        req = urllib.request.Request(
            url + "responses", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=120) as res:
            response = json.load(res)
        answer = "".join(
            part["text"]
            for item in response["output"]
            if item["type"] == "message"
            for part in item["content"]
            if part["type"] == "output_text"
        ).strip()
        if not answer or answer != outputs[0]:
            raise ValueError("empty or inconsistent responses API output")
        return {"text": outputs[0], "responses_match": True}
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def check_host(host, model, out, gate):
    env = dict(os.environ, PATH="/nonexistent", HOME=str(out))
    expected = json.loads((out / "cli.json").read_text())

    def invoke(key, *flags, stdin=""):
        trace = out / (key + ".json")
        with (out / (key + ".log")).open("w") as log:
            subprocess.run([host, "--bundle", model, "--max-tokens", str(CAPITAL.max_tokens),
                            "--token-trace-json", trace, *flags], input=stdin, text=True,
                           env=env, stdout=log, stderr=log, timeout=300, check=True)
        data = json.loads(trace.read_text())
        if data["prompt_tokens"] != len(expected["prompt_ids"]) or data["token_ids"] != expected["token_ids"]:
            raise ValueError("native text token trace differs from reference CLI")
        replay = json.loads((out / "native.json").read_text())
        if data["first_logits_fnv1a64"] != replay["first_logits_fnv1a64"]:
            raise ValueError("first logits differ from explicit prompt replay")
        return {"tokens": data["generated_tokens"]}

    def repl():
        invoke("c_repl", stdin=f"{QUESTION}\n/reset\n{QUESTION}\n/exit\n")
        log = (out / "c_repl.log").read_text()
        if log.count("Assistant:") != 2 or "[KV cache reset]" not in log or "Goodbye!" not in log:
            raise ValueError("native REPL did not execute two turns and reset")
        return {"turns": 2, "reset": True}

    def viz():
        result = subprocess.check_output([host, "--viz", model], env=env, timeout=30)
        if not result or result != (model / "ir_report.html").read_bytes():
            raise ValueError("native report differs from compiled artifact")
        return {"bytes": len(result)}

    def http():
        with (out / "c_http.log").open("wb") as log:
            return serve(model, "local", log, host=host, expected=expected)

    gate("c_text", lambda: invoke("c_text", "--prompt", QUESTION))
    gate("c_repl", repl)
    gate("c_viz", viz)
    gate("c_http", http)


def exercise(f, root, out, host=None, deployment=None):
    name = f.family_id
    gates = {"independent_deployment": check_deployment(name, deployment)}
    print(name, "independent_deployment", gates["independent_deployment"]["status"], flush=True)
    gguf = _resolve_gguf_path(f.model)
    if not gguf or not gguf.is_file():
        return {**gates, "checkpoint": {"status": "missing"}}
    model = root / name
    out = out / name
    out.mkdir(parents=True, exist_ok=False)
    cmd = [
        RUN,
        "run",
        gguf,
        "--run",
        model,
        "--context-len",
        str(f.context_len),
        "--temperature",
        "0",
        "--thinking-mode",
        "suppressed",
        "--max-tokens",
        str(CAPITAL.max_tokens),
        "--min-new-tokens",
        "0",
        "--no-repeat-ngram-size",
        "0",
        "--repeat-penalty",
        "1",
    ]

    def gate(key, func):
        try:
            gates[key] = {"status": "pass", **func()}
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            subprocess.SubprocessError,
            TypeError,
            IndexError,
        ) as exc:
            gates[key] = {"status": "fail", "error": str(exc)}
        print(name, key, gates[key]["status"], flush=True)

    def run(label, args, stdin=subprocess.DEVNULL):
        with (out / (label + ".log")).open("wb") as log:
            subprocess.run(args, stdin=stdin, stdout=log, stderr=log, timeout=900, check=True)

    def trace(key, prompt, *flags):
        path = out / (key + ".json")
        run(key, [*cmd, "--prompt", prompt, "--token-trace-json", path, *flags])
        return json.loads(path.read_text())

    def cli():
        data = trace("cli", QUESTION, "--generate-visualizer")
        if not data["token_ids"] or not data["text"].strip():
            raise ValueError("empty generation")
        return {"text": data["text"], "gguf": str(gguf)}

    def native():
        data = json.loads((out / "cli.json").read_text())
        path = out / "native.json"
        run(
            "native",
            [
                ROOT / "build/ck-cli-v8",
                "--lib",
                model / "libmodel.so",
                "--weights",
                model / "weights.bump",
                "--manifest",
                model / "weights_manifest.map",
                "--prompt-tokens",
                ",".join(map(str, data["prompt_ids"])),
                "--max-tokens",
                str(CAPITAL.max_tokens),
                "--temperature",
                "0",
                "--token-trace-json",
                path,
            ],
        )
        native = json.loads(path.read_text())
        if native["prompt_tokens"] != len(data["prompt_ids"]) or native["token_ids"] != data["token_ids"]:
            raise ValueError("native token trace differs")
        return {"tokens": len(native["token_ids"])}

    def repl():
        master, slave = os.openpty()
        try:
            os.write(master, (QUESTION + "\n" + QUESTION + "\n/exit\n").encode())
            run("repl", cmd, slave)
        finally:
            os.close(master)
            os.close(slave)
        text = (out / "repl.log").read_text(errors="replace")
        if text.count("Assistant: ") < 2 or text.count("prompt eval:") < 2 or "Goodbye!" not in text:
            raise ValueError("incomplete two-turn REPL")
        return {"turns": 2}

    def visualizer():
        html = (model / "ir_report.html").read_text()
        raw = html.split("<script>window.EMBEDDED_IR_DATA = ", 1)[1]
        files = json.JSONDecoder().raw_decode(raw)[0]["files"]
        for mode in ("prefill", "decode"):
            key = f"lowered_{mode}_call"
            calls = json.loads((model / (key + ".json")).read_text())
            if not calls["operations"] or calls["errors"] or files[key]["operations"] != calls["operations"]:
                raise ValueError(f"invalid embedded {mode} operations")
        return {"artifact": str(model / "ir_report.html")}

    def server():
        with (out / "server.log").open("wb") as log:
            return serve(model, name, log)

    def lookup():
        for label, prompt in (
            ("", COPY),
            (
                "_sentence",
                "Repeat the following sentence exactly: The quick brown fox jumps over the lazy dog.",
            ),
        ):
            result = check_lookup(
                trace("plain" + label, prompt), trace("lookup" + label, prompt, "--speculative-prompt-lookup")
            )
            if result["status"] == "pass":
                break
        return dict(result, prompt=prompt)

    def harness():
        answers = {}
        for key in ("cli", "server"):
            answer = normalize_assistant_output(gates[key]["text"], f.response_contract)
            answers[key] = assess_coherence(answer, CAPITAL.heuristics)
        return {
            "status": "pass" if all(v["status"] == "PASS" for v in answers.values()) else "fail",
            "checks": answers,
            "same_text": gates["cli"]["text"].strip() == gates["server"]["text"].strip(),
        }

    gate("cli", cli)
    if gates["cli"]["status"] == "pass":
        gate("native", native)
        gate("visualizer", visualizer)
        gate("repl", repl)
        gate("server", server)
        gate("harness", harness)
        gate("prompt_lookup", lookup)
        if host:
            check_host(host, model, out, gate)
    return gates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--families", type=Path, default=REG / "families.json")
    p.add_argument("--family", action="append")
    p.add_argument("--native-host", type=Path, help="also test ck-host-v8 with an empty executable search path")
    p.add_argument("--deployment", nargs=2, type=Path, metavar=("PACKAGES", "REFERENCES"),
                   help="require isolated static execution for each selected family")
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--report-root", type=Path, required=True)
    args = p.parse_args()
    families = load_families(args.families, load_prompts(REG / "prompts.json"))
    if args.family:
        families = [f for f in families if f.family_id in args.family]
        if set(args.family) != {f.family_id for f in families}:
            p.error("unknown or disabled family")
    if not families:
        p.error("no enabled families")
    out = args.report_root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    for family in families:
        result[family.family_id] = exercise(family, args.run_root.resolve(), out, args.native_host, args.deployment)
        (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return int(any(g["status"] != "pass" for row in result.values() for key, g in row.items()
                   if key != "independent_deployment" or args.deployment is not None))


if __name__ == "__main__":
    raise SystemExit(main())
