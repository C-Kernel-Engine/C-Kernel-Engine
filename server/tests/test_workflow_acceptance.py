import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from server import workflow_acceptance as wf


SUMMARY = ("Keep Q4_K prefill. At 1,028 tokens it took 1.51x GGML time with exact outputs. "
           "Mira will profile activation quantization.")
QUANT = "def unpack(b, d): return ((b & 15) - 8) * d, ((b >> 4) - 8) * d"
TESTS = """assert unpack(0xf0, 0.5) == (-4, 3.5)
assert unpack(0x88, 2) == (0, 0)
assert unpack(0x8f, -1) == (-7, 0)"""
DOCS = """## Forward
The prior bank supplies a message for Q, K, V and FFN.
A rank-64 projection feeds tanh forget and gain gates.
## Backward
dx=h*(1-f)
dm=h*g
df=-h*x
dg=h*m
Include the indirect path through the gate network as well."""


def diagram():
    result = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 360">',
              '<title>Inkling controller</title><desc>Prior pass feeds the loop</desc>']
    for index, label in enumerate(("Prior bank", "Message", "Gates", "Output")):
        x = 20 + index*240
        result.append(f'<rect x="{x}" y="130" width="200" height="100" rx="12" fill="#113355"/>')
        result.append(f'<text x="{x+100}" y="186" text-anchor="middle" font-size="20" fill="#ffffff">{label}</text>')
        if index:
            result.append(f'<line x1="{x-40}" y1="180" x2="{x-10}" y2="180" stroke="#112233"/>')
            result.append(f'<polygon points="{x-10},174 {x-10},186 {x},180" fill="#112233"/>')
    return "".join(result) + "</svg>"


def response(text, finish="stop", **fields):
    return {"model": "local", "choices": [{"finish_reason": finish,
            "message": {"role": "assistant", "content": text, **fields}}]}


def tool_response(body):
    if len(body["messages"]) == 1:
        call = {"type": "function", "id": "req-1", "function": {"name": "read_benchmark",
                "arguments": json.dumps({"dtype": "Q4_K", "tokens": 1028})}}
        return response(None, "tool_calls", tool_calls=[call])
    result = body["messages"][-1]
    record = json.loads(result["content"])
    return response(json.dumps(dict(run_id=record["run_id"], ratio=record["cke_ms"]/record["ggml_ms"])))


def fixture_chat(quant):
    fixtures = dict(summary=SUMMARY, docs=DOCS, svg=diagram(), quant=quant, tests=TESTS)
    replies = {wf.PROMPTS[name][1]: value for name, value in fixtures.items()}

    def send(_, body):
        if "tools" in body:
            return tool_response(body)
        return response(replies[body["messages"][0]["content"]])

    return send


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        # Negative fixtures deliberately print FAIL. Keep them out of CI logs.
        quiet = patch.object(wf, "print", create=True)
        quiet.start()
        self.addCleanup(quiet.stop)

    def test_summary(self):
        wf.summary(SUMMARY)
        for part in ("Mira", "1,028", "1.51x", "exact", "activation", "Keep"):
            with self.subTest(part=part), self.assertRaises(ValueError):
                wf.summary(SUMMARY.replace(part, ""))
        with self.assertRaises(ValueError):
            wf.summary(SUMMARY + " Roll back now.")
        with self.assertRaises(ValueError):
            wf.summary(SUMMARY.replace("1.51x", "2.5x") + " 1.51x guard.")

    def test_code(self):
        wf.quant(QUANT)
        for bad in (QUANT.replace("(b & 15)", "b & 15"), QUANT.replace(">> 4", ">> 3"),
                    QUANT.replace("b & 15", "abs(b)"), "import os\n" + QUANT):
            with self.subTest(code=bad), self.assertRaises(ValueError):
                wf.quant(bad)

    def test_generated_assertions(self):
        wf.tests(TESTS)
        for bad in (TESTS.replace("-4,", "4,"), TESTS.replace("0xf0", "0x0f"),
                    TESTS.replace("0.5", "0").replace("-4, 3.5", "0, 0"),
                    TESTS + "\nprint('passed')"):
            with self.subTest(code=bad), self.assertRaises(ValueError):
                wf.tests(bad)

    def test_backprop(self):
        wf.docs(DOCS)
        for old, new in (("-h*x", "h*x"), ("dm=", "dx="), ("prior", "same"),
                         ("FFN", "MLP"), ("h*m", "h*x"), ("h*g", "g")):
            with self.subTest(gradient=old), self.assertRaises(ValueError):
                wf.docs(DOCS.replace(old, new))

    def test_diagram(self):
        wf.svg(diagram())
        for old, new in (('x="740"', 'x="770"'), ("260,180", "240,180"), ('x1="220"', 'x1="270"'),
                         ("#ffffff", "#113355"), ("Gates", "Attention"),
                         ("<title>", "<script/><title>"), ("<rect ", '<rect onclick="x" '),
                         ('x="120"', 'x="900"'), ("<svg ", "<!DOCTYPE svg><svg ")):
            with self.subTest(edit=old), self.assertRaises(ValueError):
                wf.svg(diagram().replace(old, new))

    def test_roundtrip(self):
        trace = []
        wf.run_task("tools", "local", tool_response, trace)
        messages = trace[1]["request"]["messages"]
        self.assertEqual(len(trace[0]["request"]["messages"]), 1)
        self.assertEqual(messages[-1]["role"], "tool")
        self.assertEqual(messages[-1]["tool_call_id"], messages[-2]["tool_calls"][0]["id"])

    def test_tool_failures(self):
        for defect in ("text", "wrong_args", "wrong_id", "duplicate", "truncated", "guess"):
            def send(body):
                result = tool_response(body)
                choice = result["choices"][0]
                if len(body["messages"]) == 1:
                    calls = choice["message"]["tool_calls"]
                    if defect == "text":
                        return response(json.dumps(calls))
                    if defect == "wrong_args":
                        calls[0]["function"]["arguments"] = "{}"
                    if defect == "wrong_id":
                        calls[0]["id"] = ""
                    if defect == "duplicate":
                        calls.append(calls[0])
                elif defect == "truncated":
                    choice["finish_reason"] = "length"
                elif defect == "guess":
                    return response('{"run_id":"guess","ratio":1.48}')
                return result

            with self.subTest(defect=defect), self.assertRaises((ValueError, KeyError)):
                wf.run_task("tools", "local", send, [])

    def test_bad_artifact_does_not_indict_runtime(self):
        sha = "a"*64
        identity = dict(server_instance_id="first", serving_identity=sha, session_library_sha256=sha, model="local")
        send = fixture_chat(QUANT.replace("- 8", "- 7"))

        with TemporaryDirectory() as tmp, patch.object(wf, "chat", send):
            path = Path(tmp)/"result.json"
            args = ["run", "--model", "local", "--port", "9000", "--output", str(path),
                    "--session-sha", sha, "--serving-sha", sha]
            with patch("sys.argv", args), patch.object(wf, "identity", return_value=identity):
                self.assertEqual(wf.main(), 0)
            report = json.loads(path.read_text())
            self.assertEqual(report["status"], "RECORDED")
            self.assertEqual(report["tasks"]["quant"]["artifact"], "REVIEW")
            self.assertEqual(report["runtime_correctness"], "NOT_ASSESSED")
            self.assertIsNone(report["agent"])
            self.assertIn("expected", report["tasks"]["quant"]["note"])
            self.assertEqual(report["tasks"]["svg"]["artifact"], "CHECKS_MET")
            self.assertEqual(len(report["tasks"]["tools"]["trace"]), 2)

    def test_duplicate_keys_do_not_hide_wrong_arguments(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            wf.strict_json('{"tokens":512, "tokens":1028}')

    def test_truncated_or_invalid_code_never_runs(self):
        for source in ("def unpack(b,d): return", "def unpack(b,d): return (b,",
                       "def unpack(b,d): return b, d()", "def unpack(b,d): return b, d.real"):
            with self.subTest(source=source), self.assertRaises((ValueError, SyntaxError)):
                wf.quant(source)

    def test_wrong_bundle_is_blocked_before_inference(self):
        with TemporaryDirectory() as tmp, patch.object(wf, "chat") as send:
            path = Path(tmp)/"result.json"
            args = ["run", "--model", "local", "--port", "8000", "--output", str(path),
                    "--session-sha", "a"*64, "--serving-sha", "b"*64]
            with patch("sys.argv", args), patch.object(wf, "identity", return_value={"model": "other"}):
                self.assertEqual(wf.main(), 1)
            send.assert_not_called()
            self.assertEqual(json.loads(path.read_text())["error"], "loaded bundle mismatch")

    def test_length_is_not_a_pass(self):
        with self.assertRaisesRegex(wf.Observation, "token limit"):
            wf.run_task("summary", "local", lambda _: response(SUMMARY, "length"), [])

    def test_bound_gate(self):
        send = fixture_chat(QUANT)

        sha = "a"*64
        identity = dict(server_instance_id="first", serving_identity=sha, session_library_sha256=sha, model="local")
        with TemporaryDirectory() as tmp, patch.object(wf, "chat", send):
            path = Path(tmp)/"result.json"
            args = ["run", "--model", "local", "--port", "9000", "--output", str(path)]
            with patch("sys.argv", args + ["--diagnostic"]):
                self.assertEqual(wf.main(), 1)
                self.assertEqual(json.loads(path.read_text())["status"], "DIAGNOSTIC")
            with patch("sys.argv", args + ["--session-sha", sha, "--serving-sha", sha]):
                path.unlink()
                with patch.object(wf, "identity", return_value=identity):
                    self.assertEqual(wf.main(), 0)
                report = json.loads(path.read_text())
                self.assertEqual(report["status"], "RECORDED")
                self.assertEqual(set(report["tasks"]), set(wf.PROMPTS))
                path.unlink()
                with patch.object(wf, "identity", side_effect=[identity, dict(identity, server_instance_id="second")]):
                    self.assertEqual(wf.main(), 1)
                self.assertIn("identity changed", json.loads(path.read_text())["error"])
                self.assertEqual(json.loads(path.read_text())["status"], "INCOMPLETE")
