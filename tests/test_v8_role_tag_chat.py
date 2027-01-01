"""An exact publisher template selects a reusable role-tag formatter."""
import ctypes
import json
import os
from pathlib import Path

import pytest

from scripts.chat_contract import build_chat_contract, resolve_declared_chat_contract


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = (ROOT / "tests/fixtures/v8_role_tag_eos.jinja").read_bytes().decode()


def test_role_contract_digest():
    circuit = json.loads((ROOT / "version/v8/circuits/tinyllama_1_1b_chat.json").read_text())
    contract = build_chat_contract(template_data=circuit, chat_template=TEMPLATE)
    assert contract["name"] == "role_tag_eos"
    assert not contract["raw_prompt_allowed"]
    assert resolve_declared_chat_contract(circuit["contract"], TEMPLATE + " ") is None
    assert contract["turn_prefix"].format(role="user") == "<|user|>\n"
    assert contract["turn_suffix"] == "</s>\n"
    assert contract["assistant_generation_prefix"] == "<|assistant|>\n"


def test_native_role_template():
    if not os.getenv("CK_ROLE_TAG_RUN"):
        pytest.skip("set CK_ROLE_TAG_RUN to a compiled role-tag model directory")
    root = Path(os.environ["CK_ROLE_TAG_RUN"])
    assert (root / "chat_template.jinja").read_bytes() == TEMPLATE.encode()
    manifest = json.loads((root / "weights_manifest.json").read_text())
    config = json.loads((root / "config.json").read_text())
    assert manifest["chat_contract"]["name"] == config["chat_contract"]["name"] == "role_tag_eos"
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(TEMPLATE)
    lib = ctypes.CDLL(str((root / "ck-kernel-inference.so").resolve()))
    render = lib.ck_model_format_chat
    render.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    render.restype = ctypes.c_int
    for system in ("", "Answer briefly."):
        turns = [dict(role="system", content=system)] if system else []
        turns.append(dict(role="user", content="Solar énergie?"))
        expected = template.render(messages=turns, add_generation_prompt=True, eos_token="</s>").encode()
        out = ctypes.create_string_buffer(len(expected) + 1)
        assert render(system.encode(), turns[-1]["content"].encode(), out, len(out)) == len(expected)
        assert out.value == expected
