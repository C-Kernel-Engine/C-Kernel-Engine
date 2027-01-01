"""Real HTTP requests to the C binary with a small deterministic ABI fixture."""
import ctypes
import hashlib
import json
import sys
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "build/ck-host-v8"


def stage_code_variant(folder, template, protocol="qwen_code_xml_raw_v2"):
    variant = (ROOT / "server/tests/fixtures/qwen_code_xml_compat.jinja").read_bytes()
    (folder / "chat_template.jinja").write_text(template)
    extra = folder / "additional_chat_templates"
    extra.mkdir()
    (extra / "tool_use.jinja").write_bytes(variant)
    (folder / "tool_protocol.json").write_text(json.dumps(dict(
        schema="cke.v8.tool_protocol.v1", protocol=protocol,
        template_sha256=hashlib.sha256(variant).hexdigest())))


@unittest.skipUnless(HOST.exists(), "build make ck-host-v8 first")
class NativeHTTP(unittest.TestCase):
    def start(self, raw, generated=False, health_key=None, rewind=False, measured=False, startup_error=None, launcher=None, **options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        formatter = []
        if generated:
            sys.path[:0] = [str(ROOT / "version/v8"), str(ROOT / "version/v8/scripts")]
            try:
                from dsl_compiler.configuration import _generate_chat_contract_c_api
            finally:
                del sys.path[:2]
            contract = json.loads((ROOT / "version/v8/circuits/qwen2.json").read_text())["contract"]
            if isinstance(generated, tuple):
                from server.native.protocol_codegen import contract as pinned
                from scripts.chat_contract import resolve_declared_chat_contract
                template, _ = pinned(*generated)
                circuit = json.loads((ROOT / "version/v8/circuits" / (generated[0]+".json")).read_text())
                chat = resolve_declared_chat_contract(circuit["contract"], template)
                chat["thinking_mode_default"] = "suppressed"
                contract = {"chat_contract": chat}
            if isinstance(generated, tuple) and (variant := options.pop("code_variant", None)):
                from scripts.chat_contract import resolve_tool_variant
                stage_code_variant(folder, template, variant)
                chat["tool_protocol"], _ = resolve_tool_variant(folder, chat)
            if generated == "gemma-tools":
                circuit = json.loads((ROOT / "version/v8/circuits/gemma4.json").read_text())
                bindings = circuit["contract"]
                digest = "241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7"
                contract = {"chat_contract": dict(bindings["chat_contract"],
                    **bindings["chat_contract_by_template_sha256"][digest], thinking_mode_default="suppressed")}
            if generated == "publisher":
                from scripts.chat_contract import resolve_declared_chat_contract
                circuit = json.loads((ROOT / "version/v8/circuits/qwen3.json").read_text())
                template = (ROOT / "server/tests/fixtures/Qwen-Qwen3-0.6B.jinja").read_text()
                chat = resolve_declared_chat_contract(circuit["contract"], template)
                chat["thinking_mode_default"] = "suppressed"
                contract = {"chat_contract": chat}
            if isinstance(generated, dict):
                contract["chat_contract"].update(generated)
            if generated == "tools":
                contract["chat_contract"]["tool_protocol"] = "chatml_json_v1"
            if generated == "preamble":
                contract["chat_contract"].update(assistant_history_preamble="<think>\n",
                    assistant_generation_prefix="<|im_start|>assistant\n<think>\n")
            source = folder / "chat.c"
            source.write_text("#include <string.h>\n#define CK_EXPORT\n" +
                              _generate_chat_contract_c_api(contract["chat_contract"]))
            formatter = ["-DGENERATED_CHAT", "-D_GNU_SOURCE", "-DCK_BUILD_SERVING_V1",
                         "-I", ROOT / "version/v8/src", "-I", ROOT / "version/v8/dsl_compiler", source]
            if options.pop("legacy_protocol_only", False):
                formatter.remove("-DCK_BUILD_SERVING_V1")
            if options.pop("mismatch", False):
                source.write_text(source.read_text().replace('return "chatml_json_v1";', 'return "other";'))
            if isinstance(generated, (dict, tuple)) or generated == "gemma-tools":
                formatter.extend(["-DSCRIPTED_CALL", "-DCAPTURE_RENDER", "-DFILE_CALL"])
                if options.get("CK_NATIVE_BATCH2") == "replay":
                    formatter.append("-DSCRIPTED_BATCH")
            if generated == "publisher":
                formatter.extend(["-DSCRIPTED_CALL", "-DCAPTURE_RENDER"])
            if generated == "tools":
                formatter.append("-DSCRIPTED_CALL")
        if measured:
            lib = "libckernel_engine.so"
            (folder / "libckernel_tokenizer.so").symlink_to(HOST.parent / "libckernel_tokenizer.so")
            subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", folder / lib],
                           input=b"int fixture(void) {return 1;}", check=True)
            formatter.extend(["-Wl,--no-as-needed", "-Wl,-rpath,$ORIGIN", "-L" + str(folder),
                              "-lckernel_engine", "-lckernel_tokenizer"])
            (folder / "tokenizer.json").write_text("{}")
        if options.pop("checkpoint", False):
            formatter.append("-DTEST_CHECKPOINT")
        if rewind:
            formatter.append("-DAPPEND_ONLY_KV")
        subprocess.run(["cc", "-shared", "-fPIC", *formatter, "-I", ROOT / "include",
                        ROOT / "server/tests/fixtures/http_text_model.c",
                        "-o", folder / "libmodel.so"], check=True)
        for name in ("weights.bump", "weights_manifest.map"):
            (folder / name).touch()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        command = [HOST, "--server"] if launcher is None else [launcher, "serve"]
        proc = subprocess.Popen([*command, folder, "--port", str(port)], cwd=folder,
                                stderr=subprocess.PIPE if startup_error else None,
                                env={"PATH": "/no-python", **options, "CK_NATIVE_RAW_RESPONSES": str(int(raw)),
                                     "LD_LIBRARY_PATH": os.getenv("LD_LIBRARY_PATH", "")})
        self.worker_pid = proc.pid
        self.addCleanup(proc.wait, 5)
        self.addCleanup(proc.terminate)
        if startup_error:
            _, stderr = proc.communicate(timeout=5)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(startup_error, stderr)
            return
        for _ in range(100):
            if proc.poll() is not None:
                self.fail("worker exited")
            try:
                req = Request(self.url + "/health")
                if health_key:
                    req.add_header("Authorization", "Bearer " + health_key)
                with urlopen(req, timeout=1) as f:
                    health = json.load(f)
                    self.assertEqual(health["status"], "ok")
                    self.assertIs(health["ready"], True)
                return folder
            except URLError:
                time.sleep(.03)
        self.fail("worker readiness timeout")

    def post(self, path="/v1/responses", **body):
        request = Request(self.url + path, data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as f:
            return json.load(f)

    def secured(self, raw, **options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        keys = Path(tmp.name) / "keys"

        def rotate(key):
            temp = keys.with_suffix(".new")
            temp.touch(mode=0o600)
            temp.write_text("".join(name*32 + " " + hashlib.sha256(token.encode()).hexdigest() + "\n"
                                    for name, token in (("1", key), ("2", "b"*64))))
            temp.replace(keys)

        rotate("a"*64)
        self.start(raw, generated=not raw, health_key="a"*64, CK_NATIVE_KEYS_FILE=str(keys), **options)
        return keys, rotate

    def authorized(self, token, path, body=None, status=200, stream=False):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token*64
        req = Request(self.url + path, headers=headers,
                      data=None if body is None else json.dumps(body).encode())
        if status != 200:
            with self.assertRaises(HTTPError) as failure:
                urlopen(req, timeout=5)
            with failure.exception as f:
                self.assertEqual(f.code, status)
                if status == 401:
                    self.assertEqual(f.headers["WWW-Authenticate"], "Bearer")
            return
        f = urlopen(req, timeout=5)
        if stream:
            return f
        with f:
            return json.load(f)

    def test_principal_storage_and_rotation(self):
        keys, rotate = self.secured(False)
        call = self.authorized
        for path in ("/health", "/v1/models", "/v1/cke/native-progress"):
            call(None, path, status=401)
        call("a", "/v1/cke/native-progress", status=404)
        root = "/v1/responses"
        ask = dict(input="Hi", max_output_tokens=2, store=True, user="same")
        call("c", root, ask, 401)
        first = call("a", root, ask)
        saved = root + "/" + first["id"]
        call("b", saved, status=404)
        follow = dict(ask, previous_response_id=first["id"])
        call("b", root, follow, 404)
        conv = "/v1/conversations"
        path = conv + "/" + call("a", conv, {"items":["private"]})["id"]
        call("b", path, status=404)
        call("b", path + "/items", {"items":["more"]}, 404)
        rotate("c"*64)
        call("a", saved, status=401)
        self.assertEqual(call("c", saved), first)
        self.assertEqual(call("c", path)["items"], ["private"])
        call("c", root, follow)
        keys.chmod(0o644)
        call("c", saved, status=401)
        rotate("b"*64)
        call("b", saved, status=401)
        rotate("c"*64)
        keys.write_text(keys.read_text() + "bad")
        call("c", saved, status=401)
        keys.unlink()
        call("c", saved, status=401)

    def test_principal_replay_and_cancel(self):
        self.secured(True, CK_NATIVE_BATCH2="replay", CK_NATIVE_RESIDENT_SLOTS="2",
                     CK_NATIVE_STATE_BYTES="4096")
        call = self.authorized
        root = "/v1/responses"
        ask = dict(input="A", user="same", max_output_tokens=3)
        call("a", root, ask)
        extended = dict(ask, input="Axxx!")
        self.assertEqual(call("b", root, extended)["performance"]["prefix_cache"]["reused_tokens"], 0)
        self.assertEqual(call("a", root, extended)["performance"]["prefix_cache"]["reused_tokens"], 3)
        with call("a", root, dict(ask, stream=True, max_output_tokens=54), stream=True) as f:
            event = json.loads(next(line[6:] for line in f if line.startswith(b"data: ")))
            active = root + "/" + event["response"]["id"]
            call("b", active, status=404)
            call("b", active + "/cancel", {}, 404)
            call("b", "/v1/cke/batch-observation", status=404)
            call("a", active + "/cancel", {})
            self.assertIn(b"response.cancelled", f.read())

    def test_utf8_json_bytes(self):
        self.start(False)
        def submit(data):
            return urlopen(Request(self.url + "/v1/conversations", data=data,
                                   headers={"Content-Type": "application/json"}), timeout=5)
        text = "é 你好 🙂 " + chr(0x10ffff) + "\\é"
        for escaped in (False, True):
            data = json.dumps({"items": [text]}, ensure_ascii=escaped).encode()
            with submit(data) as f:
                self.assertEqual(json.load(f)["items"], [text])
        for seq in (b"\xff", b"\xc0\x80", b"\xe0\x80\x80", b"\xed\xa0\x80",
                    b"\xf0\x80\x80\x80", b"\xf4\x90\x80\x80", b"\xf5\x80\x80\x80",
                    b"\\\xc3\xa9", b"\xe2", b"\x80", b"\xe2\x28\xa1"):
            with self.assertRaises(HTTPError) as err:
                submit(b'{"items":["' + seq + b'"]}')
            self.assertEqual(err.exception.code, 400)
            err.exception.close()

    def test_dense_rewind_and_owner_isolation(self):
        self.start(True, rewind=True, CK_NATIVE_RESIDENT_SLOTS="2", CK_NATIVE_STATE_BYTES="128")

        def ask(text, owner="alice"):
            return self.post(input=text, user=owner, max_output_tokens=3, temperature=0)

        first = ask("prompt:alpha")
        other = ask("prompt:alpha", "bob")
        self.assertEqual(other["usage"]["input_tokens_details"]["cached_tokens"], 0)
        changed = ask("prompt:beta")
        state = changed["performance"]["prefix_cache"]
        self.assertEqual(state["previous_request_id"], first["id"])
        self.assertEqual((state["reused_tokens"], state["rewound_tokens"]), (7, 7))
        self.assertEqual((state["suffix_tokens"], state["committed_tokens"]), (4, 13))
        repeated = ask("prompt:beta")["performance"]["prefix_cache"]
        self.assertEqual((repeated["reused_tokens"], repeated["suffix_tokens"]), (10, 1))
        shorter = ask("prompt")["performance"]["prefix_cache"]
        self.assertEqual((shorter["reused_tokens"], shorter["suffix_tokens"]), (5, 1))
        bob = ask("prompt:alphaxx next", "bob")["performance"]["prefix_cache"]
        self.assertEqual(bob["previous_request_id"], other["id"])
        self.assertEqual((bob["reused_tokens"], bob["rewound_tokens"]), (14, 0))
        self.assertEqual(ask("Z")["performance"]["prefix_cache"]["reused_tokens"], 0)

    def test_unknown_state_replays_divergence(self):
        self.start(True, CK_NATIVE_RESIDENT_SLOTS="1")
        for text in ("prompt:alpha", "prompt:beta", "prompt:beta"):
            result = self.post(input=text, max_output_tokens=3, temperature=0)
            self.assertEqual(result["performance"]["prefix_cache"]["reused_tokens"], 0)

    def test_resident(self):
        self.start(True)
        def ask(prompt, owner="one"):
            return self.post(input=prompt, user=owner, max_output_tokens=3, temperature=0)
        first = ask("AB")
        self.assertEqual(first["output_text"], "xxx")
        self.assertEqual(first["performance"]["prefix_cache"]["committed_tokens"], 4)
        second = ask("ABxxx tool")
        state = second["performance"]["prefix_cache"]
        self.assertEqual(state["previous_request_id"], first["id"])
        self.assertEqual(state["reused_tokens"], 4)
        self.assertEqual(second["usage"]["input_tokens"], 10)
        self.assertEqual(second["usage"]["input_tokens_details"]["cached_tokens"], 4)
        for data in (dict(input="bad", stream=True), dict(input="x"*65),
                     dict(input="x"*63, max_output_tokens=2), dict(input="a\0b"),
                     dict(input="x", tools=[])):
            with self.assertRaises(HTTPError) as error:
                self.post(**data)
            self.assertEqual(error.exception.code, 400)
            error.exception.close()
        other = ask("ABxxx toolxxx more", "two")
        self.assertEqual(other["performance"]["prefix_cache"]["reused_tokens"], 0)
        self.assertEqual(ask("edited", "two")["performance"]["prefix_cache"]["reused_tokens"], 0)
        self.post("/v1/chat/completions", messages=[{"role":"user","content":"hi"}], max_tokens=2)
        self.assertEqual(ask("editedxxx more", "two")["performance"]["prefix_cache"]["reused_tokens"], 0)

    def test_complete_checkpoint_branch(self):
        self.start(True, checkpoint=True, CK_NATIVE_RESIDENT_SLOTS="1", CK_NATIVE_ROLLBACK_BYTES="64")
        def ask(text, user="A"):
            return self.post(input=text, max_output_tokens=3, user=user)["performance"]["prefix_cache"]
        root = ask("root")
        self.assertEqual(root["committed_tokens"], 6)
        self.assertEqual(root["checkpoint_bytes"], 64)
        child = ask("rootxx-left")
        self.assertEqual(child["reused_tokens"], 6)
        self.assertFalse(child["checkpoint_restored"])
        for suffix in ("-right", "-other"):
            branch = ask("rootxx" + suffix)
            self.assertTrue(branch["checkpoint_restored"])
            self.assertEqual(branch["reused_tokens"], 6)
            self.assertEqual(branch["suffix_tokens"], len(suffix))
            self.assertEqual(branch["previous_request_id"], root["request_id"])
        self.assertEqual(ask("rootxy-new")["reused_tokens"], 0)
        self.assertEqual(ask("rootxx-new", "B")["reused_tokens"], 0)
        self.assertEqual(ask("rootxx-new")["reused_tokens"], 0)

    def test_checkpoint_rejects_configuration(self):
        for options in [dict(checkpoint=True, CK_NATIVE_ROLLBACK_BYTES="63"),
                        dict(CK_NATIVE_ROLLBACK_BYTES="64"),
                        dict(checkpoint=True, CK_NATIVE_ROLLBACK_BYTES="0"),
                        dict(checkpoint=True, CK_NATIVE_ROLLBACK_BYTES="64", CK_NATIVE_BATCH2="replay")]:
            with self.subTest(options=options):
                self.start(True, CK_NATIVE_RESIDENT_SLOTS="1", startup_error=b"Invalid or unsupported", **options)

    def test_checkpoint_restore_failure_replays_all_ids(self):
        for flag in ("FAIL_RESTORE", "BAD_POSITION"):
            with self.subTest(flag=flag):
                self.start(True, checkpoint=True, CK_NATIVE_RESIDENT_SLOTS="1",
                           CK_NATIVE_ROLLBACK_BYTES="64", **{flag: "1"})
                for text in ("root", "root-left", "root-right"):
                    result = self.post(input=text, max_output_tokens=1)
                cache = result["performance"]["prefix_cache"]
                self.assertEqual(cache["reused_tokens"], 0)
                self.assertIsNone(cache["previous_request_id"])
                self.assertEqual(cache["committed_tokens"], len("root-right"))
                self.assertFalse(cache["checkpoint_restored"])

    def test_default_chat(self):
        self.start(False)
        data = self.post(input="Hi", instructions="answer", max_output_tokens=2)
        self.assertEqual(data["output"][0]["content"][0]["text"], "xx")
        self.assertNotIn("prefix_cache", data["performance"])

    def stream(self, path="/v1/responses", **body):
        request = Request(self.url + path, data=json.dumps(dict(stream=True, **body)).encode(),
                          headers={"Content-Type": "application/json"})
        return urlopen(request, timeout=5)

    def test_stream_and_lookup(self):
        self.start(False)
        with self.stream(input="ab", max_output_tokens=3, store=True) as f:
            self.assertEqual(f.headers.get_content_type(), "text/event-stream")
            events = [json.loads(line[6:]) for line in f if line.startswith(b"data: ")]
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertEqual("".join(e.get("delta","") for e in events), "xxx")
        response = events[-1]["response"]
        with urlopen(self.url + "/v1/responses/" + response["id"], timeout=5) as f:
            self.assertEqual(json.load(f), response)
        with self.stream("/v1/chat/completions", messages=[{"role":"user","content":"Hi"}],
                         max_tokens=2) as f:
            parts = [line[6:].strip() for line in f if line.startswith(b"data: ")]
        self.assertEqual(parts.pop(), b"[DONE]")
        self.assertEqual("".join(json.loads(line)["choices"][0]["delta"].get("content", "")
                                 for line in parts), "xx")

        with self.stream("/v1/chat/completions", messages=[{"role":"user","content":"Hi"}],
                         max_tokens=2, stream_options={"include_usage": True}) as f:
            parts = [line[6:].strip() for line in f if line.startswith(b"data: ")]
        self.assertEqual(parts.pop(), b"[DONE]")
        tail = json.loads(parts.pop())
        self.assertEqual(tail["choices"], [])
        self.assertEqual(tail["usage"]["completion_tokens"], 2)
        self.assertEqual(tail["id"], json.loads(parts[0])["id"])
        self.assertEqual(json.loads(parts[-1])["choices"][0]["finish_reason"], "length")

    def test_generated_unknown_grammar(self):
        digest = hashlib.sha256(HOST.read_bytes()).digest()
        spec = dict(before="BEGIN FUNCTIONS", after="END FUNCTIONS", call_open="[[action]]",
                    call_close="[[/action]]", result_open="[[answer]]", result_close="[[/answer]]")
        folder = self.start(False, generated=dict(name="future", tool_protocol="tagged_json_v1",
                            tool_grammar=spec), CK_NATIVE_REQUIRE_TOOLS="1")
        tools = [dict(type="function", name="lookup", parameters=dict(type="object"))]
        output = folder / "output"
        output.write_text('[[action]]{"name":"lookup","arguments":{"n":1}}[[/action]]')
        response = self.post(input="ask", tools=tools, store=True, max_output_tokens=128)
        call, = response["output"]
        self.assertEqual(call["name"], "lookup")
        self.assertIn("BEGIN FUNCTIONS", (folder / "rendered").read_text())
        output.write_text("done")
        followup = dict(type="function_call_output", call_id=call["call_id"], output="answer")
        final = self.post(input=[followup], previous_response_id=response["id"], tools=tools)
        self.assertEqual(final["output_text"], "done")
        replay = (folder / "rendered").read_text()
        self.assertIn("[[answer]]\nanswer\n[[/answer]]", replay)
        self.assertIn("[[action]]", replay)
        self.assertNotIn("<tool_call>", replay)
        output.write_text('<tool_call>{"name":"lookup","arguments":{}}</tool_call>')
        self.assertEqual(self.post(input="ask", tools=tools)["output"][0]["type"], "message")
        self.assertEqual(digest, hashlib.sha256(HOST.read_bytes()).digest())

    def test_reject_unbound_adapter(self):
        for option in ("legacy_protocol_only", "mismatch"):
            self.start(False, generated="tools", CK_NATIVE_REQUIRE_TOOLS="1",
                       startup_error=b"Missing generated tool protocol", **{option: True})

    def test_chat_completion_budget_parity(self):
        from server.tests.test_chat_completions import make_client
        reference, _ = make_client(("x", "x"))
        self.start(False, generated=True)
        path = "/v1/chat/completions"
        messages = [dict(role="user", content=[dict(type="text", text=t) for t in ("a", "b")])]
        for opts in (dict(max_completion_tokens=2), dict(max_completion_tokens=2, max_tokens=2, n=1),
                     dict(max_tokens=2, max_completion_tokens=None, response_format=None)):
            expected = reference.post(path, json=dict(model="qwen38-local", messages=messages, **opts))
            self.assertEqual(expected.status_code, 200)
            self.assertEqual(self.post(path, messages=messages, **opts)["usage"]["completion_tokens"],
                             expected.json()["usage"]["completion_tokens"])
        for opts in (dict(max_tokens=1, max_completion_tokens=2), dict(n=2), dict(stop="end"),
                     dict(max_completion_tokens=-1), dict(response_format={"type":"json_object"})):
            with self.assertRaises(HTTPError) as exc:
                self.post(path, messages=messages, **opts)
            expected = reference.post(path, json=dict(model="qwen38-local", messages=messages, **opts))
            self.assertEqual(exc.exception.code, expected.status_code)
            exc.exception.close()

    def test_tool_choice_matches_python(self):
        from server.live import _enforce_tool_choice
        self.start(False, generated="tools")
        tool = dict(name="lookup", parameters=dict(type="object"))
        other = dict(tool, name="other")
        tools = [dict(type="function", function=fn) for fn in (tool, other)]
        route = "/v1/chat/completions"
        named = dict(type="function", function=dict(name="lookup"))
        wrong = dict(type="function", function=dict(name="other"))
        for choice in ["auto", "none", "required", named, wrong]:
            error, drop = _enforce_tool_choice([{"name":"lookup"}], tool_choice=choice)
            body = dict(messages=[dict(role="user", content="Hi")], tool_choice=choice,
                        tools=tools, max_completion_tokens=128)
            if error:
                with self.assertRaises(HTTPError) as exc:
                    self.post(route, **body)
                self.assertEqual(exc.exception.code, 500)
                exc.exception.close()
                with self.stream(route, **body) as stream:
                    chunks = b"".join(stream)
                self.assertIn(b"server_error", chunks)
                self.assertNotIn(b"tool_calls", chunks)
                self.assertTrue(chunks.strip().endswith(b"[DONE]"))
            else:
                message = self.post(route, **body)["choices"][0]["message"]
                self.assertEqual("tool_calls" in message, not drop)
        body = dict(input="hi", tools=[dict(type="function", **fn) for fn in (tool, other)],
                    tool_choice=dict(type="function", name="other"), max_output_tokens=128)
        self.assertEqual(self.post(**body)["status"], "failed")
        with self.stream(**body) as stream:
            events = [json.loads(line[6:])["type"] for line in stream if line.startswith(b"data: {")]
        self.assertEqual(events, ["response.created", "response.in_progress", "response.failed"])

    def test_tool_contract_generation(self):
        from server.native.protocol_codegen import generate
        self.assertEqual((ROOT / "version/v8/dsl_compiler/serving_spans.json").read_text(), generate())

    def test_native_tool_template_drift_and_mode(self):
        from server.native.protocol_codegen import CASES, contract
        from scripts.chat_contract import resolve_declared_chat_contract
        sys.path[:0] = [str(ROOT / "version/v8"), str(ROOT / "version/v8/scripts")]
        try:
            from dsl_compiler.configuration import _generate_chat_contract_c_api
        finally:
            del sys.path[:2]
        for case in CASES:
            template, protocol = contract(*case)
            circuit = json.loads((ROOT / "version/v8/circuits" / (case[0]+".json")).read_text())
            changed = resolve_declared_chat_contract(circuit["contract"], template + " ")
            self.assertFalse(changed.get("tool_protocol"))
            selected = resolve_declared_chat_contract(circuit["contract"], template)
            if selected.get("tool_thinking_modes"):
                selected["thinking_mode_default"] = "visible"
                self.assertNotIn(protocol, _generate_chat_contract_c_api(selected))

    def test_batch_protocol_stop_leaves_last_marker_token_unevaluated(self):
        folder = self.start(False, generated="gemma-tools", CK_NATIVE_REQUIRE_TOOLS="1",
                            CK_NATIVE_BATCH2="replay", CK_NATIVE_RESIDENT_SLOTS="2",
                            CK_NATIVE_STATE_BYTES="4096")
        raw = "<|tool_call>call:test{}<tool_call|><|tool_response>"
        (folder / "output").write_text(raw + "not generated")
        tools = [dict(type="function", name="test", description="Run", parameters=dict(type="object"))]
        result = self.post(input="hello", user="one", tools=tools, max_output_tokens=100)
        self.assertEqual(result["output"][0]["type"], "function_call")
        self.assertEqual(result["usage"]["output_tokens"], len(raw))
        self.assertEqual(result["performance"]["prefix_cache"]["committed_tokens"],
                         result["usage"]["input_tokens"] + len(raw) - 1)

    def test_gemma_tool_continuation(self):
        from server.gemma_tool_protocol import parse_gemma_tool_calls
        folder = self.start(False, generated="gemma-tools", CK_NATIVE_REQUIRE_TOOLS="1")
        script = folder / "output"
        props = dict(z=dict(type="integer"), text=dict(type="string", description="Edit"))
        tools = [dict(type="function", name="edit", description="Save",
                      parameters=dict(type="object", properties=props, required=["text"])),
                 dict(type="function", name="test", description="Run", parameters=dict(type="object"))]
        # Publisher render with suppressed thinking and tokenizer-owned BOS.
        expected = ('<|turn>system\nUse tools<|tool>declaration:edit{description:<|"|>Save<|"|>,'
                    'parameters:{properties:{text:{description:<|"|>Edit<|"|>,type:<|"|>STRING<|"|>},'
                    'z:{type:<|"|>INTEGER<|"|>}},required:[<|"|>text<|"|>],type:<|"|>OBJECT<|"|>}}'
                    '<tool|><|tool>declaration:test{description:<|"|>Run<|"|>,parameters:{type:<|"|>OBJECT<|"|>}}'
                    '<tool|><turn|>\n<|turn>user\nhello<turn|>\n<|turn>model\n')
        raw = '<|tool_call>call:edit{text:<|"|>a & b<|"|>,z:3}<tool_call|><|tool_response>'
        script.write_text(raw + "call:test{}<tool_call|><|tool_response>")
        with self.stream(input="hello", instructions="Use tools", tools=tools, store=True,
                         max_output_tokens=256) as stream:
            events = [json.loads(line[6:]) for line in stream if line.startswith(b"data: ")]
        response = events[-1]["response"]
        item, = response["output"]
        self.assertEqual(json.loads(item["arguments"]), parse_gemma_tool_calls(raw)[0]["arguments"])
        self.assertEqual((folder / "rendered").read_text(), expected)
        result = dict(type="function_call_output", call_id=item["call_id"], output="OK")
        script.write_text("Done")
        reply = self.post(input=[result], previous_response_id=response["id"], instructions="Use tools",
                          tools=tools, max_output_tokens=256)
        self.assertEqual(reply["output_text"], "Done")
        self.assertEqual((folder / "rendered").read_text(),
                         expected + raw + 'response:edit{value:<|"|>OK<|"|>}<tool_response|>')
        for bad in ("Example: " + raw, raw.replace("<|tool_response>", " trailing"), raw.replace(",z:3", ",z:3,z:4"),
                    raw.replace("z:3", "z:1e999"), raw.replace("edit", "unknown"), raw[:-20]):
            script.write_text(bad)
            self.assertEqual(self.post(input="hello", tools=tools, max_output_tokens=256)["output"][0]["type"],
                             "message")

    def test_legacy_code_wire(self):
        from server.native.protocol_codegen import CASES
        from server.live import _extract_tool_calls_from_text
        case = next(c for c in CASES if c[0] == "qwen38")
        folder = self.start(False, generated=case, code_variant="qwen_code_xml", CK_NATIVE_REQUIRE_TOOLS="1")
        params = dict(type="object", properties={"text": {"type": "string"}}, required=["text"])
        tools = [dict(type="function", name="edit", parameters=params)]
        script = folder / "output"
        for value in ("&lt;p&gt; a&amp;b &quot;&apos;", "a&b", "&unknown;", "<tag/>", "<!DOCTYPE x>"):
            raw = '<function_calls><invoke name="edit"><parameter name="text">' + value + '</parameter></invoke></function_calls>'
            script.write_text(raw)
            item, = self.post(input="edit", tools=tools, max_output_tokens=256)["output"]
            parsed, error, _ = _extract_tool_calls_from_text(raw, {"edit"}, tool_syntax="qwen_code_xml",
                                                            tool_parameters={"edit": params})
            if error:
                self.assertEqual(item["type"], "message")
            else:
                self.assertEqual(json.loads(item["arguments"]), json.loads(parsed[0]["arguments"]))

    def test_operator_code_wire(self):
        from server.native.protocol_codegen import CASES
        from server.chat_render import render_selected_template
        from server.live import _extract_tool_calls_from_text
        case = next(c for c in CASES if c[0] == "qwen38")
        folder = self.start(False, generated=case, code_variant="qwen_code_xml_raw_v2", CK_NATIVE_REQUIRE_TOOLS="1")
        template = (folder / "additional_chat_templates/tool_use.jinja").read_text()
        route = "/v1/chat/completions"
        messages = [dict(role="system", content="Use tools"), dict(role="user", content="Edit")]
        params = dict(type="object", properties={"text": {"type": "string"}}, required=["text"])
        tools = [dict(type="function", function=dict(name="edit", parameters=params))]
        value = "\n<p> a&amp;b </p>\n"
        raw = ('<function_calls><invoke name="edit"><parameter name="text">' + value +
               '</parameter></invoke></function_calls>')
        parsed, error, _ = _extract_tool_calls_from_text(raw, {"edit"}, tool_syntax="qwen_code_xml_raw_v2",
                                                        tool_parameters={"edit": params})
        self.assertIsNone(error)
        script = folder / "output"
        script.write_text(raw)
        def check_prompt():
            expected = render_selected_template(template, messages, tools=tools)
            self.assertEqual((folder / "rendered").read_bytes(), expected.encode())
        choice = self.post(route, messages=messages, tools=tools, max_tokens=256)["choices"][0]
        check_prompt()
        call, = choice["message"]["tool_calls"]
        self.assertEqual(json.loads(call["function"]["arguments"]), json.loads(parsed[0]["arguments"]))
        self.assertEqual(json.loads(call["function"]["arguments"]), {"text": value})
        with self.stream(route, messages=messages, tools=tools, max_tokens=256) as stream:
            self.assertIn(b"tool_calls", b"".join(stream))
        script.write_text("Editing now.\n\n" + raw)
        reply = self.post(route, messages=messages, tools=tools, max_tokens=256)["choices"][0]
        self.assertEqual(reply["finish_reason"], "tool_calls")
        for bad in ("Example: " + raw, "```\n\n" + raw, raw + raw, raw + " PASS", raw.replace("</parameter>", ""),
                    raw.replace(value, '<parameter name="other">'), raw.replace("edit", "unknown")):
            script.write_text(bad)
            reply = self.post(route, messages=messages, tools=tools, max_tokens=256)["choices"][0]
            self.assertNotIn("tool_calls", reply["message"])
        messages.extend([dict(role="assistant", content="", tool_calls=[call]),
                         dict(role="tool", content="done", tool_call_id=call["id"])])
        script.write_text("ok")
        self.post(route, messages=messages, tools=tools, max_tokens=256)
        call["function"]["arguments"] = {"text": value}
        check_prompt()

    def test_namespace_wire_roundtrip(self):
        from server.tests.muse_protocol_fixture import NAMESPACE_TOOL, NAMESPACE_CALL, FINAL, TEMPLATE, TOKENS
        from server.native.protocol_codegen import CASES
        from server.chat_render import render_selected_template
        case = next(case for case in CASES if case[0] == "muse_glimmer_text")
        folder = self.start(False, generated=case, CK_NATIVE_REQUIRE_TOOLS="1")
        script = folder / "output"
        script.write_text(NAMESPACE_CALL)
        ns = dict(NAMESPACE_TOOL, description='Local "files"')
        tool = ns["tools"][0]
        request = dict(input="read", tools=[ns], store=True, max_output_tokens=256)
        expected = render_selected_template(TEMPLATE, [dict(role="user", content="read")],
            tools=[dict(tool, name="muse.read_file")], namespace_descriptions={"muse": ns["description"]},
            renderer_tokens=TOKENS)
        with self.stream(**request) as stream:
            events = [json.loads(line[6:]) for line in stream if line.startswith(b"data: ")]
        self.assertEqual((folder / "rendered").read_bytes(), expected.encode())
        response = events[-1]["response"]
        call, = response["output"]
        self.assertEqual((call["namespace"], call["name"]), ("muse", "read_file"))
        self.assertEqual(json.loads(call["arguments"]), {"path": "/tmp/a"})
        self.assertEqual(self.post(**request)["output"][0]["namespace"], "muse")
        result = dict(type="function_call_output", call_id=call["call_id"], output="cobalt")
        script.write_text(FINAL)
        for tools in [[dict(tool, name="muse.read_file")], [ns, ns], [dict(ns, tools=[])],
                      [dict(ns, tools=[tool, tool])], [dict(ns, tools=[dict(tool, defer_loading=True)])]]:
            with self.assertRaises(HTTPError) as err:
                self.post(input=[result], previous_response_id=response["id"], tools=tools)
            self.assertEqual(err.exception.code, 400)
        answer = self.post(input=[result], previous_response_id=response["id"], tools=[ns], max_output_tokens=256)
        self.assertIn("cobalt", answer["output_text"])
        self.assertIn('name="muse.read_file"', (folder / "rendered").read_text())

    def test_plain_recipient_channels(self):
        from server.native.protocol_codegen import CASES
        case = next(case for case in CASES if case[0] == "muse_glimmer_text")
        folder = self.start(False, generated=case, CK_NATIVE_REQUIRE_TOOLS="1")
        route = "/v1/chat/completions"
        msgs = [dict(role="user", content="hello")]
        hidden = " to=self<|message|>private"
        final = "<|eom|><|start|>assistant to=user<|message|>done<|eot|>"
        for wire, visible in ((hidden + final, "done"), (hidden, ""), ("plain", "plain")):
            (folder / "output").write_text(wire)
            reply = self.post(route, messages=msgs, max_tokens=256)
            self.assertEqual(reply["choices"][0]["message"]["content"], visible)
            with self.stream(route, messages=msgs, max_tokens=256) as stream:
                payload = stream.read()
            self.assertNotIn(b"private", payload)
            self.assertNotIn(b"to=self", payload)
            chunks = [json.loads(line[6:])["choices"][0] for line in payload.splitlines()
                      if line.startswith(b"data: {")]
            self.assertEqual("".join(c["delta"].get("content") or "" for c in chunks), visible)

    def test_pinned_native_tool_wires(self):
        from server.chat_render import render_selected_template
        from server.native.protocol_codegen import CASES, contract
        from server.schemas.tool_definitions import FunctionTool
        from server.live import _extract_tool_calls_from_text
        samples = {
            "nemotron_toolcall_v1": '<TOOLCALL>[{"name":"lookup","arguments":{"n":3}}]</TOOLCALL>',
            "qwen_xml": '<tool_call>\n<function=lookup>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>',
            "muse_atem_v1": ' to=lookup<|message|><atem:function_calls>\n<atem:invoke name="lookup">\n'
                            '<atem:parameter name="n">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>',
        }
        for case in CASES:
            template, protocol = contract(*case)
            with self.subTest(protocol=protocol):
                folder = self.start(False, generated=case, CK_NATIVE_REQUIRE_TOOLS="1")
                fn = dict(name="lookup", description="Read café", parameters=dict(
                    type="object", properties={"n": {"type": "integer"}}, required=["n"]))
                tools = [dict(type="function", function=fn)]
                flat = [FunctionTool(**fn).model_dump()]
                msgs = [dict(role="system", content="Use tools"), dict(role="user", content="lookup")]
                route = "/v1/chat/completions"
                def compare():
                    expected = render_selected_template(template, msgs,
                        tools=tools if protocol == "qwen_xml" else flat,
                        renderer_tokens={"bos_token": "<|begin_of_text|>"})
                    self.assertEqual((folder / "rendered").read_bytes(), expected.encode())
                raw = samples[protocol]
                if protocol == "nemotron_toolcall_v1":
                    msgs[0]["content"] += " /no_think"
                    question = [dict(role="user", content="lookup")]
                    for output in [raw, "private " + raw, "private</think>done"]:
                        (folder / "output").write_text(output)
                        reply = self.post(route, messages=question, tools=tools, max_tokens=256)["choices"][0]
                        self.assertNotIn("tool_calls", reply["message"])
                        self.assertEqual(reply["message"]["content"], "done" if "think>" in output else "")
                    (folder / "output").write_text("private</think>\n" + raw)
                    with self.stream(route, messages=question, tools=tools, max_tokens=256) as stream:
                        payload = b"".join(stream)
                    self.assertNotIn(b"private", payload)
                    self.assertIn(b"tool_calls", payload)
                if protocol == "muse_atem_v1":
                    raw = " to=self<|message|>Read first.<|eom|><|start|>assistant" + raw
                script = folder / "output"
                script.write_text(raw)
                parsed, code, _ = _extract_tool_calls_from_text(raw, {"lookup"}, tool_syntax=protocol,
                                                               tool_parameters={"lookup": fn["parameters"]})
                self.assertIsNone(code)
                self.assertEqual(len(parsed), 1)
                choice = self.post(route, messages=msgs, tools=tools, max_tokens=256)["choices"][0]
                compare()
                self.assertEqual(choice["finish_reason"], "tool_calls")
                call, = choice["message"]["tool_calls"]
                self.assertEqual(call["function"]["name"], parsed[0]["name"])
                args = json.loads(call["function"]["arguments"])
                self.assertEqual(args, json.loads(parsed[0]["arguments"]))
                with self.stream(route, messages=msgs, tools=tools, max_tokens=256) as stream:
                    chunks = [json.loads(line[6:])["choices"][0] for line in stream
                              if line.startswith(b"data: {")]
                self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
                streamed, = [c for chunk in chunks for c in chunk["delta"].get("tool_calls", [])]
                self.assertEqual(streamed["function"], call["function"])
                with self.stream(input="lookup /no_think" if protocol == "nemotron_toolcall_v1" else "lookup", tools=[dict(type="function", **fn)],
                                 store=True, max_output_tokens=256) as f:
                    events = [json.loads(line[6:]) for line in f if line.startswith(b"data: ")]
                response = events[-1]["response"]
                item, = response["output"]
                self.assertEqual(json.loads(item["arguments"]), args)
                self.assertIn("response.function_call_arguments.done", [e["type"] for e in events])
                if protocol == "muse_atem_v1":
                    script.write_text(" to=self<|message|>private<|eom|><|start|>assistant to=user<|message|>done<|eot|>")
                else:
                    script.write_text("done")
                result = dict(type="function_call_output", call_id=item["call_id"], output="answer")
                second = self.post(input=[result], previous_response_id=response["id"],
                                   tools=[dict(type="function", **fn)], max_output_tokens=256)
                self.assertEqual(second["output_text"], "done")
                msgs.extend([dict(role="assistant", content="", tool_calls=[call]),
                             dict(role="tool", content="answer", tool_call_id=call["id"])])
                self.post(route, messages=msgs, tools=tools, max_tokens=10)
                call["function"]["arguments"] = args
                compare()
                bad_cases = [raw.replace("lookup", "missing", 1), raw + " trailing", raw[:-9]]
                if protocol == "nemotron_toolcall_v1":
                    bad_cases.extend([raw.replace('"n":3', '"n":2,"n":3'),
                                      raw.replace('"n":3', '"n":NaN')])
                elif protocol == "qwen_xml":
                    bad_cases.append(raw.replace("</function>", "<parameter=n>2</parameter></function>"))
                elif protocol == "muse_atem_v1":
                    bad_cases.append(raw.replace('name="n"', 'name="other"'))
                for bad in bad_cases:
                    script.write_text(bad)
                    choice = self.post(route, messages=msgs[:2], tools=tools, max_tokens=256)["choices"][0]
                    self.assertNotIn("tool_calls", choice["message"])

    def test_publisher_tool_prompt_bytes(self):
        from server.chat_render import render_selected_template
        folder = self.start(False, generated="publisher")
        template = (ROOT / "server/tests/fixtures/Qwen-Qwen3-0.6B.jinja").read_text()
        tools = [{"type": "function", "function": {
            "name": "lookup", "description": 'Path /tmp/a, label: "café" and {x}',
            "parameters": {"type": "object", "properties": {"n": {"type": "integer"}},
                           "required": ["n"], "additionalProperties": False}}}]
        messages = [{"role": "system", "content": "Use these tools."},
                    {"role": "user", "content": "lookup"}]
        def compare():
            expected = render_selected_template(template, messages, tools=tools)
            self.post("/v1/chat/completions", messages=messages, tools=tools, max_tokens=2)
            self.assertEqual((folder / "rendered").read_bytes(), expected.encode())
        compare()
        tools[0] = dict(reversed(list(tools[0].items())))
        calls = [{"id": key, "type": "function",
                  "function": {"name": "lookup", "arguments": args}}
                 for key, args in (("first", '{"n": 3}'), ("second", '{"n":4}'))]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        messages.extend({"role": "tool", "tool_call_id": key, "content": output}
                        for key, output in (("first", "answer"), ("second", "done")))
        compare()

    @unittest.skipUnless(sys.platform == "linux", "requires /proc/self/maps")
    def test_native_loaded_identity(self):
        from server.native.identity import expected_identity
        from server.qwen_harness_acceptance import _read_loaded_identity, _identity_expectation_failure
        folder = self.start(False, measured=True, CK_NATIVE_MEASURE_IDENTITY="1")
        doc = _read_loaded_identity(self.url + "/v1")
        pins = expected_identity(folder, HOST)
        self.assertEqual({key: doc[key] for key in pins}, pins)
        self.assertIsNone(_identity_expectation_failure(
            doc, expected=pins["serving_identity"], expected_session=pins["session_library_sha256"],
            model="local"))
        (folder / "weights.bump").write_bytes(b"changed after load")
        self.assertIsNotNone(_identity_expectation_failure(
            doc, expected=expected_identity(folder, HOST)["serving_identity"],
            expected_session=pins["session_library_sha256"], model="local"))
        self.post(input="hello", max_output_tokens=2)
        self.assertEqual(_read_loaded_identity(self.url + "/v1"), doc)

        # A same-name library in the loader search path is a different inode.
        alt = folder / "other"
        alt.mkdir()
        name = "libckernel_engine.so"
        (alt / name).write_bytes((folder / name).read_bytes())
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        result = subprocess.run([HOST, "--server", folder, "--port", port], cwd=folder,
            env={"PATH": "/no-python", "CK_NATIVE_MEASURE_IDENTITY": "1",
                 "LD_LIBRARY_PATH": str(alt) + ":" + os.getenv("LD_LIBRARY_PATH", "")},
            capture_output=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"Native loaded asset verification failed", result.stderr)

    def test_identity_disabled_is_unassessed(self):
        self.start(False)
        with self.assertRaises(HTTPError) as err:
            urlopen(self.url + "/v1/cke/loaded-identity", timeout=2)
        self.assertEqual(err.exception.code, 404)
        err.exception.close()

    def wait_depth(self, depth):
        for _ in range(100):
            with urlopen(self.url + "/v1/cke/native-progress", timeout=2) as f:
                progress = json.load(f)
            if progress["queued_requests"] == depth:
                return progress["request_serial"]
            time.sleep(.005)
        self.fail(f"expected {depth} waiting requests, got {progress}")

    def test_queue_fifo_capacity_and_resident_ownership(self):
        from concurrent.futures import ThreadPoolExecutor
        self.start(True, CK_NATIVE_QUEUE_DEPTH="2", CK_NATIVE_RESIDENT_SLOTS="1")
        with ThreadPoolExecutor(2) as pool, self.stream(input="slow", max_output_tokens=3) as f:
            event = json.loads(next(line[6:] for line in f if line.startswith(b"data: ")))
            first = pool.submit(self.post, input="slowxxABC", max_output_tokens=3)
            self.wait_depth(1)
            second = pool.submit(self.post, input="slowxxABCxxD", max_output_tokens=1)
            self.wait_depth(2)
            with self.assertRaises(HTTPError) as error:
                self.post(input="overflow", max_output_tokens=1)
            self.assertEqual(error.exception.code, 429)
            error.exception.close()
            self.assertIn(b"response.incomplete", f.read())
            a, b = first.result(), second.result()
            self.assertEqual(a["performance"]["prefix_cache"]["previous_request_id"],
                             event["response"]["id"])
            self.assertEqual(b["performance"]["prefix_cache"]["previous_request_id"], a["id"])
            self.assertEqual(b["usage"]["input_tokens_details"]["cached_tokens"], 11)
            self.wait_depth(0)

    @unittest.skipUnless(hasattr(__import__("select"), "POLLRDHUP"), "requires TCP hangup polling")
    def test_disconnected_waiter_does_not_run(self):
        from urllib.parse import urlsplit
        self.start(True, CK_NATIVE_QUEUE_DEPTH="1")
        with self.stream(input="slow", max_output_tokens=3) as f:
            next(line for line in f if line.startswith(b"data: "))
            with socket.create_connection(("127.0.0.1", urlsplit(self.url).port), timeout=2) as s:
                body = b'{"input":"unused","max_output_tokens":1}'
                s.sendall(b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
                          b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
                serial = self.wait_depth(1)
            self.assertEqual(self.wait_depth(0), serial)
            self.assertIn(b"response.incomplete", f.read())
        self.post(input="next!", max_output_tokens=1)
        self.assertEqual(self.wait_depth(0), serial + 1)

    def test_queue_batch_cancel_only_releases_own_lane(self):
        from concurrent.futures import ThreadPoolExecutor
        self.start(True, CK_NATIVE_BATCH2="replay", CK_NATIVE_RESIDENT_SLOTS="2",
                   CK_NATIVE_STATE_BYTES="4096", CK_NATIVE_QUEUE_DEPTH="1")
        def created(f):
            return json.loads(next(line[6:] for line in f if line.startswith(b"data: ")))["response"]["id"]
        with ThreadPoolExecutor(1) as pool, self.stream(input="A", user="a", max_output_tokens=54) as a:
            rid = created(a)
            with self.stream(input="B", user="b", max_output_tokens=54) as b:
                self.assertNotEqual(created(b), rid)
                pending = pool.submit(self.post, input="A", user="c", max_output_tokens=2)
                self.wait_depth(1)
                with urlopen(self.url + "/v1/cke/batch-observation", timeout=2) as obs:
                    self.assertEqual(json.load(obs)["pending_requests"], 1)
                self.post("/v1/responses/" + rid + "/cancel")
                self.assertIn(b"response.cancelled", a.read())
                result = pending.result()
                self.assertEqual(result["performance"]["prefix_cache"]["reused_tokens"], 0)
                self.assertEqual(result["output_text"], "xx")
                self.assertIn(b"response.incomplete", b.read())
                self.wait_depth(0)

    def test_cancel_busy_and_recovery(self):
        self.start(True)
        with self.stream(input="slow", max_output_tokens=54, store=True) as f:
            event = json.loads(next(line[6:] for line in f if line.startswith(b"data: ")))
            rid = event["response"]["id"]
            self.assertRegex(rid, r"^resp_[0-9a-f]{24}$")
            with urlopen(self.url + "/v1/cke/native-progress", timeout=5) as progress:
                self.assertEqual(json.load(progress)["schema"], "cke.native_progress.v1")
            with self.assertRaises(HTTPError) as error:
                self.post(input="other", max_output_tokens=1)
            self.assertEqual(error.exception.code, 429)
            error.exception.close()
            self.assertEqual(self.post(f"/v1/responses/{rid}/cancel")["status"], "cancelling")
            terminal = [json.loads(line[6:]) for line in f if line.startswith(b"data: ")][-1]
            self.assertEqual(terminal["type"], "response.cancelled")
        with urlopen(self.url + "/v1/responses/" + rid, timeout=5) as stored:
            self.assertEqual(json.load(stored)["status"], "cancelled")
        with self.assertRaises(HTTPError) as error:
            self.post("/v1/responses/" + rid + "/cancel")
        self.assertEqual(error.exception.code, 409)
        error.exception.close()
        self.assertEqual(self.post(input="after", max_output_tokens=2)["output_text"], "xx")

    def test_required_turns_rejects_old_model_before_listen(self):
        old = self.start(False)
        check = subprocess.run([HOST, "--server", old, "--port", "24539"],
                               env={"CK_NATIVE_REQUIRE_TURNS": "1", "PATH": "/no-python",
                                    "LD_LIBRARY_PATH": os.getenv("LD_LIBRARY_PATH", "")},
                               capture_output=True, timeout=5)
        self.assertNotEqual(check.returncode, 0)
        self.assertIn(b"Multi-turn formatting unavailable", check.stderr)

    def test_declared_preamble_replay(self):
        self.start(False, generated="preamble", CK_NATIVE_REQUIRE_TURNS="1",
                   CK_NATIVE_RESIDENT_SLOTS="1")
        first = self.post(input="Hi", store=True, max_output_tokens=3)
        second = self.post(input="Next", previous_response_id=first["id"], max_output_tokens=2)
        self.assertEqual(second["usage"]["input_tokens_details"]["cached_tokens"],
                         first["performance"]["prefix_cache"]["committed_tokens"])
        for lead in ("", "<think>\n"):
            cold = self.post(input=[dict(role="user", content="Hi"),
                                    dict(role="assistant", content=lead + first["output_text"]),
                                    dict(role="user", content="Next")], max_output_tokens=2)
            self.assertEqual(second["usage"]["input_tokens"], cold["usage"]["input_tokens"])

    def test_native_tool_roundtrip(self):
        self.start(False, generated="tools", CK_NATIVE_REQUIRE_TOOLS="1")
        fn = dict(name="lookup", parameters=dict(type="object", properties=dict(n=dict(type="integer"))))
        opts = dict(tools=[dict(type="function", **fn)], tool_choice="auto", parallel_tool_calls=True)
        parts = [dict(type="input_text", text=x) for x in ("one", "two")]
        with self.stream(input=[dict(role="user", content=parts)], store=True, **opts) as f:
            events = [json.loads(line[6:]) for line in f if line.startswith(b"data: ")]
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertIn("response.function_call_arguments.done", [e["type"] for e in events])
        self.assertFalse(any("output_text" in e["type"] for e in events))
        response = events[-1]["response"]
        call, = response["output"]
        self.assertEqual(call["name"], "lookup")
        self.assertEqual(json.loads(call["arguments"]), {"n": 3})
        result = dict(type="function_call_output", call_id=call["call_id"], output="answer")
        with self.assertRaises(HTTPError) as err:
            self.post(input=[dict(result, call_id="wrong")], previous_response_id=response["id"], **opts)
        self.assertEqual(err.exception.code, 400)
        for data in (dict(input=[result], previous_response_id=response["id"]),
                     dict(input=[dict(role="user", content="one"), call, result])):
            self.assertEqual(self.post(**data, **opts)["output_text"], "done")
        incomplete = self.post(input="Hi", max_output_tokens=7, **opts)
        self.assertEqual(incomplete["output"][0]["type"], "message")
        chat = "/v1/chat/completions"
        messages = [dict(role="user", content="one")]
        tools = [dict(type="function", function=fn)]
        with self.stream(chat, messages=messages, tools=tools) as f:
            chunks = [json.loads(line[6:])["choices"][0] for line in f if line.startswith(b"data: {")]
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        self.assertEqual(chunks[1]["delta"]["tool_calls"][0]["index"], 0)
        choice = self.post(chat, messages=messages, tools=tools)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        entry, = choice["message"]["tool_calls"]
        messages.extend([choice["message"], dict(role="tool", tool_call_id=entry["id"], content="answer")])
        self.assertEqual(self.post(chat, messages=messages, tools=tools)["choices"][0]["message"]["content"], "done")
        for bad in (tools * 2, [dict(type="function", function=dict(fn, strict=True))]):
            with self.assertRaises(HTTPError):
                self.post(chat, messages=messages, tools=bad)

    def test_chat_group(self):
        self.start(False, generated="tools")
        chat = "/v1/chat/completions"
        tools = [dict(type="function", function=dict(name="lookup", parameters=dict(type="object")))]
        messages = [dict(role="user", content="group request")]
        opts = dict(messages=messages, tools=tools, max_tokens=180)
        bad = self.post(chat, messages=[dict(role="user", content="bad group")],
                        tools=tools, max_tokens=180)["choices"][0]
        self.assertNotIn("tool_calls", bad["message"])
        serial = self.post(chat, parallel_tool_calls=False, **opts)["choices"][0]
        self.assertNotIn("tool_calls", serial["message"])
        with self.stream(chat, **opts) as f:
            chunks = [json.loads(line[6:])["choices"][0] for line in f if line.startswith(b"data: {")]
        self.assertEqual([i["index"] for i in chunks[1]["delta"]["tool_calls"]], [0, 1])
        assistant = self.post(chat, **opts)["choices"][0]["message"]
        first, second = assistant["tool_calls"]
        self.assertNotEqual(first["id"], second["id"])
        reply = dict(role="tool", tool_call_id=second["id"], content="second")
        messages.extend([assistant, reply])
        with self.assertRaises(HTTPError):
            self.post(chat, **opts)
        messages.append(dict(reply))
        with self.assertRaises(HTTPError):
            self.post(chat, **opts)
        messages[-1] = dict(reply, tool_call_id=first["id"], content="answer")
        self.assertEqual(self.post(chat, **opts)["choices"][0]["message"]["content"], "done")

    def test_json_delimiter_inside_code_argument(self):
        self.start(False, generated="tools")
        def ask(text):
            fn = dict(name="lookup", parameters=dict(type="object"))
            return self.post("/v1/chat/completions", messages=[dict(role="user", content=text)],
                             tools=[dict(type="function", function=fn)], max_tokens=128)["choices"][0]["message"]
        call, = ask("source excerpt")["tool_calls"]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"text": "literal </tool_call> in code"})
        self.assertNotIn("tool_calls", ask("bad suffix"))
        mixed = ask("premature verdict")
        self.assertNotIn("tool_calls", mixed)
        self.assertTrue(mixed["content"].endswith("PASS"))

    def test_tool_contract_and_schema_rejection(self):
        self.start(False, generated=True)
        tool = dict(type="function", name="lookup", parameters=dict(type="object"))
        with self.assertRaises(HTTPError) as err:
            self.post(input="Hi", tools=[tool])
        self.assertEqual(err.exception.code, 501)
        for malformed in (None, [None], [dict(tool, name="")],
                          [dict(tool, parameters=dict(type="object", required=["missing"]))]):
            with self.assertRaises(HTTPError) as err:
                self.post(input="Hi", tools=malformed)
            self.assertEqual(err.exception.code, 400)

    def test_generated_dialogue(self):
        folder = self.start(False, generated=True)
        model = ctypes.CDLL(str(folder / "libmodel.so"))
        turns = (ctypes.c_char_p * 3)(b"Hi", b"xx", b"Next")
        expected = (b"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                    b"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nxx<|im_end|>\n"
                    b"<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n")
        n = model.ck_model_format_turns(None, turns, 3, None, 0)
        self.assertEqual(n, len(expected))
        out = ctypes.create_string_buffer(n+1)
        self.assertEqual(model.ck_model_format_turns(None, turns, 3, out, n+1), n)
        self.assertEqual(out.value, expected)
        self.assertLess(model.ck_model_format_turns(None, turns, 2, out, n+1), 0)
        self.assertLess(model.ck_model_format_turns(None, turns, 3, out, n), 0)
        first = self.post(input="Hi", max_output_tokens=2, store=True)
        follow = self.post(input="Next", previous_response_id=first["id"], max_output_tokens=2)
        messages = [{"role": role, "content": text} for role, text in
                    (("user", "Hi"), ("assistant", "xx"), ("user", "Next"))]
        explicit = self.post(input=messages, max_output_tokens=2)
        chat = self.post("/v1/chat/completions", messages=messages, max_tokens=2)
        self.assertEqual(follow["output_text"], explicit["output_text"])
        self.assertEqual(follow["output_text"], chat["choices"][0]["message"]["content"])
        for body, status in ((dict(input=messages[:2]), 400),
                             (dict(input="test", previous_response_id=explicit["id"]), 404)):
            with self.assertRaises(HTTPError) as error:
                self.post(**body)
            self.assertEqual(error.exception.code, status)
            error.exception.close()

    def test_automatic_templated_reuse(self):
        self.start(False, generated=True, CK_NATIVE_RESIDENT_SLOTS="2", CK_NATIVE_STATE_BYTES="4096")
        first = self.post(input="Hello", max_output_tokens=3, store=True)
        self.post(input="Other", user="other", max_output_tokens=2)
        follow = self.post(input="Next", previous_response_id=first["id"], max_output_tokens=3)
        state = follow["performance"]["prefix_cache"]
        self.assertEqual(state["previous_request_id"], first["id"])
        self.assertEqual(state["reused_tokens"], first["usage"]["input_tokens"] + 2)
        changed = self.post(input="Next", instructions="Changed", previous_response_id=first["id"],
                            max_output_tokens=3)
        self.assertEqual(changed["performance"]["prefix_cache"]["reused_tokens"], 0)

    def test_continuous_refill(self):
        self.start(False, CK_NATIVE_BATCH2="phase", CK_NATIVE_STATE_BYTES="4096")
        def observe(key):
            with urlopen(self.url + "/v1/cke/batch-observation/" + key, timeout=5) as f:
                return json.load(f)
        with self.stream(input="A", max_output_tokens=55) as f:
            for line in f:
                if line.startswith(b"data: "):
                    event = json.loads(line[6:])
                    if event["type"] == "response.created":
                        rid = event["response"]["id"]
                    if event["type"] == "response.output_text.delta":
                        break
            for text in ("B", "CC"):
                second = self.post(input=text, max_output_tokens=3, store=True)
                self.assertEqual(second["output_text"], "xxx")
                peer = second["id"]
                self.assertEqual(observe(peer)["mixed_with"][rid], len(text))
                self.assertEqual(observe(peer)["shared_with"][rid], len(text)+2)
                self.assertEqual(observe(rid)["shared_with"][peer], len(text)+2)
                with urlopen(self.url + "/v1/responses/" + peer, timeout=5) as stored:
                    self.assertEqual(json.load(stored), second)
            self.post(f"/v1/responses/{rid}/cancel")
            terminal = [json.loads(line[6:]) for line in f if line.startswith(b"data: ")][-1]
            self.assertEqual(terminal["type"], "response.cancelled")
        self.assertTrue(observe(rid)["native_done"])
        self.assertEqual(self.post(input="D", max_output_tokens=1)["output_text"], "x")

    def test_conversations_and_cache_identity(self):
        self.start(False, CK_NATIVE_RESIDENT_SLOTS="1")
        root = "/v1/conversations"
        created = self.post(root, items=[{"role":"user","content":"A"}])
        path = root + "/" + created["id"]
        self.assertEqual(created["object"], "conversation")
        updated = self.post(path + "/items", items=["new item"])
        self.assertEqual(updated["items"], created["items"] + ["new item"])
        with self.assertRaises(HTTPError) as error:
            self.post(path + "/items", items=[None] * 1024)
        self.assertEqual(error.exception.code, 413)
        error.exception.close()
        with urlopen(self.url + path, timeout=5) as f:
            self.assertEqual(json.load(f), updated)
        key = dict(conversation=created["id"], user="tenant", prompt_cache_key="key",
                   safety_identifier="id", max_output_tokens=2)
        first = self.post(input="A", **key)
        self.assertEqual(first["conversation"], {"id": created["id"]})
        self.assertEqual(first["usage"]["input_tokens"], 1)
        key["conversation"] = first["conversation"]
        second = self.post(input="Axx next", **key)
        self.assertEqual(second["usage"]["input_tokens_details"]["cached_tokens"], 2)
        for name in ("user", "conversation", "prompt_cache_key", "safety_identifier"):
            self.post(input="A", **key)
            changed = self.post(input="Axx next", **{**key, name: "other"})
            self.assertEqual(changed["usage"]["input_tokens_details"]["cached_tokens"], 0)
        for _ in range(16):
            self.post(root)
        with self.assertRaises(HTTPError) as error:
            urlopen(self.url + path, timeout=5)
        self.assertEqual(error.exception.code, 404)
        error.exception.close()

    def test_sampling_controls(self):
        self.start(False, CK_NATIVE_BATCH2="1", CK_NATIVE_STATE_BYTES="4096")
        for data in (dict(temperature=-1), dict(top_p=0), dict(top_p=1.1), dict(temperature=True)):
            with self.assertRaises(HTTPError) as error:
                self.post(input="A", **data)
            self.assertEqual(error.exception.code, 400)
            error.exception.close()
        sampled = self.post(input="A", temperature=0.001, top_p=0.75, max_output_tokens=2)
        self.assertEqual(sampled["output_text"], "xx")
        self.assertEqual(sampled["top_p"], 0.75)

    def test_batch_budget_includes_two_logits_and_workspace(self):
        # Two 128-float logits buffers, two 64-byte slots and 64 bytes of work.
        self.start(True, CK_NATIVE_BATCH2="replay", CK_NATIVE_RESIDENT_SLOTS="2",
                   CK_NATIVE_STATE_BYTES="1", startup_error=b"required extra bytes 1216")

    def test_batch_rewind_during_peer_decode(self):
        self.start(True, rewind=True, CK_NATIVE_BATCH2="replay",
                   CK_NATIVE_RESIDENT_SLOTS="2", CK_NATIVE_STATE_BYTES="4096")
        def ask(prompt, owner="a"):
            return self.post(input=prompt, user=owner, max_output_tokens=3)
        first = ask("prompt:alpha")
        with self.stream(input="prompt:alpha", user="b", max_output_tokens=48) as f:
            for line in f:
                if line.startswith(b"event: response.output_text.delta"):
                    break
            for text, keep, dropped in (("prompt:beta", 7, 7), ("prompt:beta", 10, 3), ("prompt", 5, 8)):
                nxt = ask(text)
                cache = nxt["performance"]["prefix_cache"]
                self.assertEqual(cache["previous_request_id"], first["id"])
                self.assertEqual((cache["reused_tokens"], cache["rewound_tokens"]), (keep, dropped))
                self.assertEqual(cache["decode_prompt_rows"], len(text) - keep)
                self.assertEqual(cache["committed_tokens"], len(text) + 2)
                first = nxt
            self.assertIn(b"response.incomplete", f.read())
        # The peer still owns the full evaluated prefix including decode rows.
        peer = ask("prompt:alpha" + "x"*48, "b")
        self.assertEqual(peer["performance"]["prefix_cache"]["reused_tokens"], 59)
        self.assertEqual(ask("prompt:gamma", "c")["performance"]["prefix_cache"]["reused_tokens"], 0)

    def test_batch_legacy_state_rejects_partial_match(self):
        self.start(True, CK_NATIVE_BATCH2="replay", CK_NATIVE_RESIDENT_SLOTS="2",
                   CK_NATIVE_STATE_BYTES="4096")
        for text in ("prompt:a", "prompt:b", "prompt:b"):
            cache = self.post(input=text, user="a", max_output_tokens=2)["performance"]["prefix_cache"]
            self.assertEqual((cache["reused_tokens"], cache["rewound_tokens"]), (0, 0))

    def test_resident_batch_replay(self):
        self.start(True, CK_NATIVE_BATCH2="replay", CK_NATIVE_RESIDENT_SLOTS="2",
                   CK_NATIVE_STATE_BYTES="4096")
        first = self.post(input="A", user="A", max_output_tokens=3)
        with self.stream(input="B", user="B", max_output_tokens=55) as f:
            for line in f:
                if line.startswith(b"event: response.output_text.delta"):
                    break
            # The last sampled x has not run through the decoder.
            nxt = self.post(input="Axxx!", user="A", max_output_tokens=3)
            cache = nxt["performance"]["prefix_cache"]
            self.assertEqual(cache["previous_request_id"], first["id"])
            self.assertEqual(cache["reused_tokens"], 3)
            self.assertEqual(cache["suffix_tokens"], 2)
            self.assertEqual(cache["decode_prompt_rows"], 2)
            self.assertEqual(cache["committed_tokens"], 7)
            self.assertEqual(nxt["performance"]["shared_decode_steps"], 4)
            self.assertEqual(nxt["usage"]["input_tokens_details"]["cached_tokens"], 3)
            different = self.post(input="Axxx!xxx?", user="other", max_output_tokens=2)
            self.assertEqual(different["usage"]["input_tokens_details"]["cached_tokens"], 0)
            end = [json.loads(line[6:]) for line in f if line.startswith(b"data: ")][-1]
            self.assertEqual(end["response"]["output_text"], "x"*55)
        resumed = self.post(input="B" + "x"*55 + "!", user="B", max_output_tokens=1)
        self.assertEqual(resumed["performance"]["prefix_cache"]["reused_tokens"], 55)
