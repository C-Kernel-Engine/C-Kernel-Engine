"""Publisher protocol, fused GGUF row views and generated RoPE init regressions."""
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
sys.path.insert(0, str(ROOT / "version/v8"))

import convert_gguf_to_bump_v8 as gguf
from dsl_compiler.initialization import generate_init_ops, _generate_tokenizer_c_code, _resolve_tokenizer_contract
from dsl_compiler.ir_lower_3 import generate_init_ir_lower_3
from scripts.chat_contract import resolve_declared_chat_contract
from server.session_http import complete


def test_digest_scoped_contract():
    template = "{%- set text = 'hello' %}"
    digest = hashlib.sha256(template.encode()).hexdigest()
    policy = {"name": "inst", "turn_prefix": "[INST] ", "assistant_generation_prefix": " [/INST]",
              "template_markers": ["[INST]", "[/INST]"], "default_system_variable": "text"}
    declarations = {"chat_contract_by_template_sha256": {digest: policy}}
    assert resolve_declared_chat_contract(declarations, template + " ") is None
    contract = resolve_declared_chat_contract(declarations, template)
    assert contract["default_system_prompt"] == "hello"
    code = _generate_tokenizer_c_code("sentencepiece", 32, 0, chat_contract=contract)
    assert '"[INST]",' in code["init"] and '"[/INST]",' in code["init"]
    del policy["turn_prefix"]
    with pytest.raises(ValueError, match="incomplete"):
        resolve_declared_chat_contract(declarations, template)


def test_tokenizer_alternatives_must_be_declared():
    template = json.loads((ROOT / "version/v8/circuits/llama.json").read_text())
    manifest = {"tokenizer_contract": {"tokenizer_type": "bpe"}}
    assert _resolve_tokenizer_contract(template, {}, manifest)["tokenizer_type"] == "bpe"
    del template["contract"]["tokenizer_contract"]["accepted_tokenizer_types"]
    with pytest.raises(ValueError, match="mismatch"):
        _resolve_tokenizer_contract(template, {}, manifest)


def test_packed_projection_offsets():
    packed = gguf.TensorInfo("qkv", (256, 12), gguf.GGML_TYPE_Q4_K, 32)
    q, k, v = gguf.split_projection_rows(packed, 256, (8, 2, 2))
    assert [w.offset for w in (q, k, v)] == [32, 32 + 8 * 144, 32 + 10 * 144]
    assert [w.ne1 for w in (q, k, v)] == [8, 2, 2]
    with pytest.raises(gguf.GGUFError):
        gguf.split_projection_rows(packed, 256, (8, 2, 1))


@pytest.mark.parametrize("circuit,provider", [
    ("mixtral", "rope_precompute_cache_factored"),
    ("llama", "rope_precompute_cache_factored_llama_cpu"),
    ("phi3", "rope_precompute_cache_factored_llama_cpu"),
])
def test_generated_factored_rope(tmp_path, circuit, provider):
    manifest = {"template": json.loads((ROOT / "version/v8/circuits" / f"{circuit}.json").read_text())}
    config = dict(rope_theta=10000.0, rotary_dim=4, head_dim=4, context_length=3,
                  rope_scaling_type="none", rope_scaling_factor=1.0, rope_freq_factors=[2., 4.])
    from version.v8.scripts.replay_rope_init_v8 import replay
    values = replay(tmp_path, manifest, config)
    ops = generate_init_ops(manifest, config)
    ir = {"ops": ops, "config": config}
    assert ops[0]["kernel"] == provider
    expected = [fn(t * freq) for fn in (math.cos, math.sin) for t in range(3) for freq in (.5, .0025)]
    assert values == pytest.approx(expected, abs=1e-6)
    with pytest.raises(ValueError, match="long RoPE"):
        generate_init_ops(manifest, dict(config, rope_factor_context_limit=2))
    for invalid in ([1.], [1., 0.], [1., math.nan]):
        ops[0]["params"]["freq_factors"]["value"] = invalid
        with pytest.raises(ValueError, match="divisors"):
            generate_init_ir_lower_3(ir, {})


@pytest.mark.parametrize("extra", [{"stream": True}, {"tools": []}, {"max_tokens": -1}, {"messages": []}])
def test_http_rejects_unsupported_requests_before_generation(extra):
    with pytest.raises(ValueError):
        complete(None, "test", {"messages": [{"role": "user", "content": "hello"}], **extra})


def test_both_conversation_and_document_stops_are_bound():
    circuit = json.loads((ROOT / "version/v8/circuits/phi3.json").read_text())
    protocols = circuit["contract"]["chat_contract_by_template_sha256"].values()
    policy = next(row for row in protocols if row["name"] == "im_sep")
    tokens = [b"<|endoftext|>", b"<|im_start|>", b"<|im_end|>", b"<|im_sep|>"]
    vocab = b"".join(piece + b"\0" for piece in tokens)
    result = gguf._resolve_chat_stop_ids({"eos_token_id": 2}, policy,
                                         [vocab.index(piece) for piece in tokens], vocab)
    assert result["stop_token_ids"] == [0, 2]


def test_generated_yarn_context_boundary(tmp_path):
    from version.v8.scripts.replay_rope_init_v8 import replay
    template = gguf.load_template_for_arch("mistral3")
    manifest = {"template": template}
    config = dict(rope_theta=1_000_000., rotary_dim=128, head_dim=128, context_length=3,
                  rope_scaling_type="yarn", rope_scaling_factor=16., rope_beta_fast=32.,
                  rope_beta_slow=1., rope_original_context_length=16384,
                  attention_temperature_context_limit=16384)
    values = replay(tmp_path, manifest, config)
    for pos in range(3):
        assert values[64 * pos] == pytest.approx(math.cos(pos), abs=1e-6)
        assert values[192 + 64 * pos + 63] == pytest.approx(
            math.sin(pos / (16 * 1_000_000 ** (126 / 128))), abs=1e-10)
    with pytest.raises(ValueError, match="temperature"):
        generate_init_ops(manifest, dict(config, context_length=16385))


def test_indexed_expert_variant_and_bank_order():
    metadata = {"llama.expert_count": 8, "llama.expert_used_count": 2,
                "llama.feed_forward_length": 14336, "llama.embedding_length": 4096}
    artifact = gguf.gguf_ck_artifact_contract("llama", metadata)
    assert artifact["template"] == "mixtral"
    assert gguf.gguf_ck_artifact_contract("llama", {})["template"] == "llama"
    assert gguf.gguf_ck_artifact_contract("llama", {**metadata, "llama.expert_count": 16})["template"] == "llama"
    mapping = artifact["indexed_experts"]
    prefix = "blk.3."
    router = prefix + mapping["router"]
    tensors = {router: gguf.TensorInfo(router, (4096, 8), gguf.GGML_TYPE_F16, 0)}
    for role in ("gate", "up", "down"):
        dims = (14336, 4096) if role == "down" else (4096, 14336)
        for expert in reversed(range(8)):
            name = prefix + mapping[role].format(expert=expert)
            tensors[name] = gguf.TensorInfo(name, dims, gguf.GGML_TYPE_Q4_K, expert)

    def bank(tensors):
        return gguf.indexed_expert_bank(tensors, 3, mapping, 8, 4096, 14336)

    assert [t.offset for t in bank(tensors)["gate"]] == list(range(8))
    key = "blk.3.ffn_down.1.weight"
    for invalid in (
        {k: v for k, v in tensors.items() if k != key},
        {**tensors, "blk.3.ffn_gate.8.weight": tensors[key]},
        {**tensors, key: gguf.TensorInfo(key, (4096, 14336), gguf.GGML_TYPE_Q4_K, 1)},
        {**tensors, key: gguf.TensorInfo(key, (14336, 4096), gguf.GGML_TYPE_Q6_K, 1)},
        {**tensors, router: gguf.TensorInfo(router, (8, 4096), gguf.GGML_TYPE_F16, 0)},
    ):
        with pytest.raises(gguf.GGUFError):
            bank(invalid)


def test_widen_fused_projection_views():
    import io
    import struct

    raw = io.BytesIO(b"hdr" + struct.pack("<12e", *range(12)))
    packed = gguf.TensorInfo("attn_qkv.weight", (2, 6), gguf.GGML_TYPE_F16, 0)
    q, k, v = gguf.split_projection_rows(packed, 2, (2, 2, 2))
    result = io.BytesIO()
    for part in (v, q, k):
        assert gguf.dense_storage_name(part) == "fp32"
        gguf.copy_qk_head_packed(raw, 3, part, result, 1, 2, 2, 2)
    assert struct.unpack("<12f", result.getvalue()) == (*range(8, 12), *range(8))
    with pytest.raises(gguf.GGUFError):
        gguf.copy_qk_head_packed(raw, 3, v, result, 1, 2, 4, 2)


@pytest.mark.parametrize("circuit,head,rotary,theta,divisor", [
    ("mixtral", 64, 64, 500000., 32.),
    ("llama", 64, 64, 500000.0, 32.0),
    ("llama", 128, 128, 500000.0, 8.0),
    ("phi3", 128, 96, 10000.0, 1.0),
])
def test_generated_factored_cache_against_torch(tmp_path, circuit, head, rotary, theta, divisor):
    """Exercise full cache strides, including partial rotary heads and changing factors."""
    import torch
    from version.v8.scripts.replay_rope_init_v8 import replay

    manifest = {"template": json.loads((ROOT / "version/v8/circuits" / f"{circuit}.json").read_text())}
    length = 2048
    # Synthetic frequency bands exercise the ABI without requiring any checkpoint.
    factors = torch.linspace(1.0, divisor, rotary // 2, dtype=torch.float32)
    config = dict(rope_theta=theta, rotary_dim=rotary, head_dim=head, context_length=length,
                  rope_scaling_type="none", rope_scaling_factor=1.0, rope_freq_factors=factors.tolist())
    actual = torch.tensor(replay(tmp_path, manifest, config), dtype=torch.float32)
    positions = torch.arange(length, dtype=torch.float32)
    if circuit == "mixtral":
        exponent = torch.arange(0, rotary, 2, dtype=torch.float32) / rotary
        denominator = torch.pow(torch.tensor(theta, dtype=torch.float64), exponent.double()).float()
        angles = torch.outer(positions, 1.0 / denominator) / factors
    else:
        # The pinned CPU schedule rounds theta after each recursive FP32 multiply.
        exponent = torch.tensor(-2.0 / rotary, dtype=torch.float32)
        scale = torch.tensor(theta, dtype=torch.float64).pow(exponent.double()).float()
        bands = []
        for factor in factors:
            bands.append(positions / factor)
            positions = positions * scale
        angles = torch.stack(bands, dim=1)
    reference = torch.stack((torch.cos(angles.double()), torch.sin(angles.double()))).float()
    torch.testing.assert_close(actual.reshape_as(reference), reference, atol=5e-5, rtol=0)
