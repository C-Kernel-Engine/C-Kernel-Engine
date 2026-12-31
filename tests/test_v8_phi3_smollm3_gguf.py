"""Asset-free regressions for the observed mixed Q4_K_M export layouts."""

import json
from pathlib import Path
import pytest
import subprocess
import sys

from tests.test_v8_gguf_source_integrity import fixture
from version.v8.scripts import convert_gguf_to_bump_v8 as gguf


SCRIPTS = Path(gguf.__file__).parent


# Native template from bartowski/Phi-3-mini-4k-instruct-GGUF at e1447f6d.
PHI3_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}{% if (message['role'] in ['user', 'system']) %}{{'<|user|>' + '\n"
    "' + message['content'] + '<|end|>' + '\n"
    "' + '<|assistant|>' + '\n"
    "'}}{% elif message['role'] == 'assistant' %}{{message['content'] + '<|end|>' + '\n"
    "'}}{% endif %}{% endfor %}"
)


def run_converter(root, blob, *options):
    source = root / "source.gguf"
    source.write_bytes(blob)
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "convert_gguf_to_bump_v8.py"),
         "--gguf", str(source), *options],
        text=True, capture_output=True,
    )


def phi3_fixture():
    # Scale Phi-3 Mini 4K down to one layer, retaining 96-wide heads, 256-value
    # quantization blocks and distinct byte patterns for each packed projection.
    meta = [
        ("general.architecture", "phi3"),
        ("tokenizer.chat_template", PHI3_TEMPLATE),
        ("phi3.block_count", 1),
        ("phi3.context_length", 4096),
        ("phi3.embedding_length", 768),
        ("phi3.feed_forward_length", 512),
        ("phi3.attention.head_count", 8),
        ("phi3.attention.head_count_kv", 8),
        ("phi3.rope.dimension_count", 96),
    ]
    entries = []
    payload = bytearray()

    def put(name, dims, dtype, markers):
        offset = len(payload)
        entries.append((name, dims, dtype, offset))
        size = gguf.ggml_tensor_bytes(gguf.TensorInfo(name, dims, dtype, offset))
        assert size % len(markers) == 0
        for marker in markers:
            payload.extend(bytes([marker]) * (size // len(markers)))
        payload.extend(bytes(-len(payload) % 32))

    put("token_embd.weight", (768, 32), 12, [1])
    put("output.weight", (768, 32), 14, [2])
    put("output_norm.weight", (768,), 0, [0])
    put("blk.0.attn_norm.weight", (768,), 0, [0])
    put("blk.0.ffn_norm.weight", (768,), 0, [0])
    put("blk.0.attn_qkv.weight", (768, 2304), 13, [3, 4, 5])
    put("blk.0.attn_output.weight", (768, 768), 12, [6])
    put("blk.0.ffn_up.weight", (768, 1024), 12, [7, 8])
    put("blk.0.ffn_down.weight", (512, 768), 14, [9])
    return fixture(entries, meta, payload_bytes=0) + payload


def test_phi3_packed_bindings(tmp_path):
    out = tmp_path / "weights.bump"
    manifest = tmp_path / "weights_manifest.json"
    # Exercise the native formatter with a small allowed tokenizer asset.
    # These synthetic IDs do not test publisher tokenizer parity.
    tokenizer = tmp_path / "tokenizer.json"
    tokens = ["<unk>", "<s>", "</s>", "<|user|>", "<|assistant|>", "<|end|>", "<|system|>"]
    tokens.extend(f"t{i}" for i in range(25))
    tokenizer.write_text(json.dumps({"model": {
        "type": "BPE", "vocab": {token: i for i, token in enumerate(tokens)}, "merges": [],
    }}))
    result = run_converter(tmp_path, phi3_fixture(), "--output", str(out),
                           "--manifest-out", str(manifest), "--tokenizer-json", str(tokenizer))
    assert result.returncode == 0, result.stderr
    doc = json.loads(manifest.read_text())
    entries = {row["name"]: row for row in doc["entries"]}
    data = out.read_bytes()
    # Every matrix has one 768-wide axis. Compute sizes independently of the converter.
    for name, dtype, other_dim, markers in [
        ("token_emb", "q4_k", 32, [1]), ("output.weight", "q6_k", 32, [2]),
        ("layer.0.wq", "q5_k", 768, [3]), ("layer.0.wk", "q5_k", 768, [4]),
        ("layer.0.wv", "q5_k", 768, [5]), ("layer.0.wo", "q4_k", 768, [6]),
        ("layer.0.w1", "q4_k", 1024, [7, 8]), ("layer.0.w2", "q6_k", 512, [9]),
    ]:
        entry = entries[name]
        assert entry["dtype"].lower() == dtype
        start, size = entry["file_offset"], entry["size"]
        assert size == other_dim * (768 // 256) * {"q4_k": 144, "q5_k": 176, "q6_k": 210}[dtype]
        expected = b"".join(bytes([marker]) * (size // len(markers)) for marker in markers)
        assert data[start:start + size] == expected, name

    config = doc["config"]
    assert config["head_dim"] == config["rotary_dim"] == 96
    assert config["tie_word_embeddings"] is False
    assert config["chat_template"] == PHI3_TEMPLATE
    assert (tmp_path / "chat_template.jinja").read_text() == PHI3_TEMPLATE
    assert doc["chat_contract"] == config["chat_contract"]
    assert doc["chat_contract"]["turn_prefix_by_role"]["system"] == "<|user|>\n"
    assert doc["chat_contract"]["token_stop_markers"] == ["<|end|>"]

    # Both call graphs must preserve packed row ownership and the untied head.
    for phase in ("prefill", "decode"):
        calls = tmp_path / f"{phase}.call.json"
        subprocess.run(
            [sys.executable, str(SCRIPTS / "build_ir_v8.py"),
             "--manifest", str(manifest), "--mode", phase, "--context-len", "32",
             "--output", str(tmp_path / f"{phase}.ir.json"),
             "--layout-output", str(tmp_path / f"{phase}.layout.json"),
             "--lowered-output", str(tmp_path / f"{phase}.lowered.json"),
             "--init-output", str(tmp_path / "init.json"),
             "--call-output", str(calls)],
            check=True, cwd=tmp_path,
        )
        graph = json.loads(calls.read_text())
        assert not graph["errors"]
        assert graph["config"]["chat_template"] == PHI3_TEMPLATE
        assert graph["config"]["chat_contract"] == doc["chat_contract"]
        ops = {op["op"]: op for op in graph["operations"]}
        for op, weight in [
            ("q_proj", "layer.0.wq"), ("k_proj", "layer.0.wk"),
            ("v_proj", "layer.0.wv"), ("out_proj", "layer.0.wo"),
            ("mlp_gate_up", "layer.0.w1"), ("mlp_down", "layer.0.w2"),
            ("logits", "output.weight"),
        ]:
            assert weight in {a.get("weight_ref") for a in ops[op]["args"]}
        assert "prescale" in ops["attn"]["function"]

    generated = tmp_path / "ck-kernel-inference.c"
    subprocess.run(
        [sys.executable, str(SCRIPTS / "codegen_v8.py"), "--strict-contracts",
         "--ir", str(tmp_path / "decode.call.json"),
         "--layout", str(tmp_path / "decode.layout.json"),
         "--prefill", str(tmp_path / "prefill.call.json"),
         "--prefill-layout", str(tmp_path / "prefill.layout.json"),
         "--init", str(tmp_path / "init_call.json"), "--output", str(generated)],
        check=True, cwd=tmp_path,
    )
    code = generated.read_text()
    assert "ck_model_format_chat" in code and "ck_model_is_stop_token" in code
    assert "<|assistant|>" in code and "<|end|>" in code


def test_smollm3_inventory_and_no_rope_schedule(tmp_path):
    # ggml-org/SmolLM3-3B-GGUF 4965cb60 has no separate output.weight.
    arch = "smollm3"
    meta = {"general.architecture": arch, "smollm3.block_count": 36}
    names = {"token_embd.weight", "output_norm.weight"}
    names.update(
        f"blk.{layer}.{name}.weight"
        for layer in range(36)
        for name in ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                     "ffn_norm", "ffn_gate", "ffn_up", "ffn_down")
    )
    report = gguf.gguf_ck_tensor_inventory_report(arch, meta, names)
    assert report["status"] == "complete"
    assert report["matched_tensors"] == 326
    names.remove("blk.35.attn_v.weight")
    names.add("output.weight")
    report = gguf.gguf_ck_tensor_inventory_report(arch, meta, names)
    assert report["status"] == "incomplete"
    assert report["missing_tensors"] == ["blk.35.attn_v.weight"]
    assert report["undeclared_tensors"] == ["output.weight"]
    kinds = gguf.gguf_ck_layer_kinds_from_map(arch, 36, meta)
    assert kinds == ["full_rope", "full_rope", "full_rope", "full_nope"] * 9

    circuit = gguf.load_template_for_arch(arch)
    body = circuit["block_types"]["decoder"]["body"]["ops_by_kind"]
    assert body["full_nope"] == [op for op in body["full_rope"] if op != "rope_qk"]
    assert body["full_rope"].count("rope_qk") == 1
    assert gguf._gguf_pretokenizer_profile({"tokenizer.ggml.pre": "smaug-bpe"}) == "digit_triples"
    with pytest.raises(gguf.GGUFError, match="publisher Jinja"):
        gguf._extract_chat_contract(circuit, {"tokenizer.chat_template": "unexpected"})


def test_smollm3_publisher_jinja():
    import hashlib
    from datetime import datetime
    from server.chat_render import render_selected_template

    template = json.loads((Path(__file__).parent / "fixtures/smollm3_chat_template.json").read_bytes()).encode()
    circuit = gguf.load_template_for_arch("smollm3")
    contract = gguf._extract_chat_contract(circuit, {"tokenizer.chat_template": template.decode()})
    assert contract["name"] == "dated_role_turns"
    assert circuit["serving"]["publisher_template_sha256"] == hashlib.sha256(template).hexdigest()
    defaults = dict.fromkeys(circuit["serving"]["optional_jinja_inputs"], "")
    for mode, policy, suffix in [("visible", "/think", "<|im_start|>assistant\n"),
                                 ("suppressed", "/no_think", "<|im_start|>assistant\n<think>\n\n</think>\n")]:
        text = render_selected_template(template.decode(), [{"role": "user", "content": "Write C."}],
                                        effective_thinking=mode, renderer_tokens=defaults,
                                        render_time=datetime(2026, 12, 31))
        assert "31 December 2026" in text and "Reasoning Mode: " + policy in text
        assert text.endswith("<|im_start|>user\nWrite C.<|im_end|>\n" + suffix)
    override = render_selected_template(template.decode(), [
        {"role": "system", "content": "/system_override No prose."},
        {"role": "user", "content": "Implement a search."}], renderer_tokens=defaults)
    assert override.startswith("<|im_start|>system\n No prose.<|im_end|>\n")
    with pytest.raises(gguf.GGUFError, match="digest"):
        gguf._extract_chat_contract(circuit, {"tokenizer.chat_template": template.decode() + " "})


def _publisher_cases():
    for arch, entry in gguf.load_gguf_ck_map()["architectures"].items():
        for variant in entry.get("artifact_variants", []):
            if "tokenizer.chat_template.sha256" in variant["match"]:
                yield pytest.param(arch, variant["template"], variant["match"], id=variant["id"])
    yield pytest.param("smollm3", "smollm3", {}, id="smollm3")


@pytest.mark.parametrize("arch,name,selection", list(_publisher_cases()))
def test_generated_text_formatter_matches_jinja(tmp_path, arch, name, selection):
    import ctypes
    from datetime import datetime
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from server.chat_render import _TemplateGeneration
    from version.v8.dsl_compiler.configuration import _generate_chat_contract_c_api

    circuit = gguf.load_template_for_arch(name)
    template = circuit["serving"]["chat_template"]
    meta = {**selection, "general.architecture": arch, "tokenizer.chat_template": template}
    assert gguf.load_template_for_arch(arch, meta) == circuit
    assert gguf._circuit_jinja(circuit, meta) == template
    with pytest.raises(gguf.GGUFError, match="digest"):
        gguf._circuit_jinja(circuit, dict(meta, **{"tokenizer.chat_template": template + " "}))
    from version.v8.scripts.build_ir_v8 import _pinned_native_chat
    staged = tmp_path / "chat_template.jinja"
    staged.write_bytes(template.encode())
    contract = _pinned_native_chat(circuit, staged)
    assert contract["name"] == gguf._extract_chat_contract(circuit, meta)["name"]
    staged.write_bytes(template.encode() + b" ")
    with pytest.raises(ValueError, match="staged Jinja"):
        _pinned_native_chat(circuit, staged)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=[_TemplateGeneration, "jinja2.ext.loopcontrols"])
    reference = env.from_string(template)
    api = _generate_chat_contract_c_api(contract, {"add_bos_token": False})
    path = tmp_path / "formatter.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-Werror", "-x", "c", "-", "-o", str(path)],
                   input="#include <string.h>\n#define CK_EXPORT\n" + api, text=True, check=True)
    render = ctypes.CDLL(str(path)).ck_model_format_turns
    render.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
                       ctypes.c_char_p, ctypes.c_int]
    defaults = dict.fromkeys(circuit["serving"].get("optional_jinja_inputs", []), "")
    defaults.update(bos_token=contract.get("force_bos_text_if_tokenizer_add_bos_false", ""),
                    eos_token="</s>")
    for system in ("", "Be concise.") if contract["system_prompt_mode"] != "disabled" else ("",):
        answer = "\nYes." if contract.get("assistant_strip_leading_newlines") else "Yes."
        for texts in (["Save edits."], ["Draft?", answer, "When?"]):
            messages = [dict(role="system", content=system)] if system else []
            messages.extend(dict(role=role, content=t)
                            for role, t in zip(("user", "assistant", "user"), texts))
            expected = reference.render(messages=messages, add_generation_prompt=True,
                                        enable_thinking=False, tools=None,
                                        strftime_now=datetime.now().strftime, **defaults).encode()
            turns = (ctypes.c_char_p * len(texts))(*(s.encode() for s in texts))
            out = ctypes.create_string_buffer(len(expected)+1)
            assert render(system.encode(), turns, len(turns), out, len(out)) == len(expected)
            assert out.value == expected
    for marker in contract.get("unsupported_system_markers", []):
        assert render(marker.encode(), turns, len(turns), None, 0) < 0


def test_native_release_rejects_fallback_and_stale_jinja(tmp_path):
    from tests.v8_native_release_probe import verify_circuit

    expected = Path(__file__).resolve().parents[1] / "version/v8/circuits/smollm2_135m_instruct.json"
    circuit = json.loads(expected.read_bytes())
    manifest = tmp_path / "weights_manifest.json"
    staged = tmp_path / "chat_template.jinja"
    staged.write_bytes(circuit["serving"]["chat_template"].encode())
    (tmp_path / "model_v8.c").write_text("/* fixture */")
    manifest.write_text(json.dumps(dict(model=circuit["name"], template=circuit)))
    assert verify_circuit(tmp_path, expected)["circuit"] == circuit["name"]
    staged.write_bytes(staged.read_bytes() + b" ")
    with pytest.raises(ValueError, match="staged Jinja"):
        verify_circuit(tmp_path, expected)
    manifest.write_text(json.dumps(dict(model="llama", template=circuit)))
    with pytest.raises(ValueError, match="manifest"):
        verify_circuit(tmp_path, expected)
