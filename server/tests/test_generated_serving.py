"""Check the HTTP boundary separately from generated protocol behavior."""
from pathlib import Path
import re
import subprocess
import tempfile
import sys
import json
import unittest

from version.v8.dsl_compiler.serving import PROVIDERS, generate_serving_adapter

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "build/ck-host-v8"
SOURCE = ROOT / "version/v8/src"
MARKERS = (
    "<tool_call>", "<|tool_response>", "<atem:invoke", "<SPECIAL_11>",
    "to=self<|message|>", "<|im_start|>system", "<TOOLCALL>",
)


def violations(source):
    blocked = (*PROVIDERS, *MARKERS, "ck_session_v8_tool_protocol", "ck_model_tool_protocol",
               "serving/grammar.h", "serving/codec.h", "serving/gemma.h")
    for n, line in enumerate(source.splitlines(), 1):
        if any(term in line for term in blocked) or re.search(r'\b(ToolWire|tool_wire)\b', line):
            yield n, line.strip()


class ServingOwnership(unittest.TestCase):
    def test_http_does_not_interpret_model_protocols(self):
        for path in [*SOURCE.glob("ck_http*.[ch]"), SOURCE / "serving/validation.h"]:
            self.assertEqual(list(violations(path.read_text())), [], str(path))
        for token in ('if (tool_wire(s))', 'return "qwen_xml";', 'fputs("<tool_call>", f);'):
            self.assertTrue(list(violations(token)))

    @unittest.skipUnless(HOST.is_file(), "build ck-host-v8 first")
    def test_host_does_not_embed_tool_syntax(self):
        binary = HOST.read_bytes()
        for token in (*PROVIDERS, *MARKERS):
            self.assertFalse(token.encode() in binary, f"host contains protocol literal {token!r}")

    @unittest.skipUnless(HOST.is_file(), "build ck-host-v8 first")
    def test_strict_c11_model_build(self):
        from version.v8.scripts.ck_run_v8 import _serving_flags
        sys.path[:0] = [str(ROOT / "version/v8"), str(ROOT / "version/v8/scripts")]
        try:
            from dsl_compiler.configuration import _generate_chat_contract_c_api
        finally:
            del sys.path[:2]
        spec = json.loads((ROOT / "version/v8/dsl_compiler/tagged_json.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            for protocol in PROVIDERS:
                with self.subTest(protocol=protocol):
                    source = '#include <string.h>\n#define CK_EXPORT\n' + _generate_chat_contract_c_api(
                        dict(turn_prefix="{role}", assistant_generation_prefix="assistant",
                             tool_protocol=protocol, tool_grammar=spec))
                    self.assertIn("ck_model_serving_v1", source)
                    flags = _serving_flags({"abi": 1, "protocol": protocol})
                    subprocess.run(["cc", "-std=c11", "-Werror=implicit-function-declaration",
                                    "-shared", "-fPIC", "-Wl,-z,defs", "-I", ROOT / "include", "-I", SOURCE,
                                    "-x", "c", "-", "-o", Path(tmp) / "model.so", *flags],
                                   input=source, text=True, check=True)
                    dynamic = subprocess.check_output(["readelf", "-d", Path(tmp) / "model.so"], text=True)
                    self.assertNotIn("libjson-c", dynamic)
                    subprocess.run([sys.executable, "-c",
                                    "import ctypes, sys; ctypes.CDLL(sys.argv[1])",
                                    Path(tmp) / "model.so"], check=True)

    def test_no_undeclared_or_incomplete_tool_grammar(self):
        self.assertEqual(generate_serving_adapter("", {}), "")
        with self.assertRaisesRegex(ValueError, "unregistered"):
            generate_serving_adapter("unknown", {})
        for spec in ({}, {"before": "start"}, {"source": "return 1;"}):
            with self.assertRaisesRegex(ValueError, "tool_grammar"):
                generate_serving_adapter("tagged_json_v1", {"tool_grammar": spec})
        spec = dict(before="A", after="B", call_open="X", call_close="XY", result_open="Z", result_close="W")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            generate_serving_adapter("tagged_json_v1", {"tool_grammar": spec})
        with self.assertRaisesRegex(ValueError, "literal"):
            generate_serving_adapter("tagged_json_v1", {"tool_grammar": dict(spec, call_close="\0")})
