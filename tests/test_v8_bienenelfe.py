"""Offline, multi-layer generated C parity, including the first expired KV slot."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from version.v8.bienenelfe.compiler import Config, parameters
from tests.bienenelfe_replay.runtime import Checkpoint, Decoder, run
from tests.bienenelfe_replay.parity import verify


def tiny(root, dense=False, qwen=False):
    doc = dict(
        architectures=["Bienenelfe1ForCausalLM"],
        model_type="bienenelfe1",
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hidden_act="silu",
        vocab_size=100,
        layer_types=["sliding_attention", "full_attention"],
        rms_norm_eps=1e-6,
        rope_theta=2000.0,
        sliding_window=2,
        use_sliding_window=True,
        tie_word_embeddings=False,
        norm_topk_prob=False,
        head_dtype="float32",
        quantization_config=dict(
            quant_method="fp8", activation_scheme="dynamic", weight_block_size=[64, 64]
        ),
    )
    if dense:
        doc.update(
            architectures=["LlamaForCausalLM"], model_type="llama", intermediate_size=96
        )
        del doc["quantization_config"]
    if qwen:
        doc.update(
            architectures=["Qwen3MoeForCausalLM"],
            model_type="qwen3_moe",
            use_sliding_window=False,
            norm_topk_prob=True,
            decoder_sparse_step=1,
            use_qk_norm=True,
            tie_word_embeddings=True,
        )
        del doc["quantization_config"]
    c = Config.read(doc)
    g = torch.Generator().manual_seed(99)
    weights = {}
    for name, shape, dtype in parameters(c):
        x = torch.randn(shape, generator=g)
        if dtype == "BF16":
            weights[name] = (1 + x * 0.1 if len(shape) == 1 else x * 0.1).bfloat16()
        else:
            weights[name] = x.to(torch.float8_e4m3fn)
            grid = tuple(d // c.block for d in shape)
            weights[name + "_scale_inv"] = torch.rand(grid, generator=g) * 0.08 + 0.04
    (root / "config.json").write_text(json.dumps(doc))
    if qwen:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"].clone()
    save_file(weights, root / "weights.safetensors")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "weights.safetensors")})
    )
    return Checkpoint(root)


@pytest.mark.parametrize("dense", [False, True])
def test_reverse_and_cached_decode(tmp_path, dense):
    model = tiny(tmp_path, dense)
    result = verify(model, [3, 7, 7, 5], [7, 7, 5, 4], tmp_path)
    assert result["routes"] == (0 if dense else 16)
    memory = result["memory"]
    assert memory["verified_layers"] == 2
    assert memory["saved_bytes"] == 2 * memory["bytes_per_layer"] < memory["tape_bytes"]
    assert memory["guards_intact"] and memory["short_tape_rejected"]
    assert result["checks"]["cached_logits"]["elements"] == 400
    assert result["checks"]["hidden_gradients"]["tensors"] == 2
    assert result["checks"]["parameters"]["tensors"] > 10


def test_invalid_geometry_and_cache_bounds(tmp_path):
    m = tiny(tmp_path)
    with pytest.raises(ValueError):
        run(m, [-1], tmp_path)
    doc = json.loads((tmp_path / "config.json").read_text())
    for change in [
        dict(num_experts_per_tok=5),
        dict(norm_topk_prob=True),
        dict(layer_types=["sliding_attention"]),
        dict(num_key_value_heads=3),
    ]:
        with pytest.raises(ValueError):
            Config.read({**doc, **change})
    cache = Decoder(m, tmp_path, 1)
    cache.step(3)
    with pytest.raises(RuntimeError, match="position 1"):
        cache.step(2)
    m.weights[4].elements -= 1
    with pytest.raises(RuntimeError, match="status -6"):
        run(m, [3], tmp_path)


def test_invalid_tools():
    from tests.bienenelfe_replay.tool_replay import parse

    for text in (
        '{"name":"get_weather","arguments":{"city":"Heidelberg"}}',
        '<tool_call>{"name":"unknown","arguments":{}}</tool_call>',
        '<tool_call>{"name":"get_weather","arguments":{"city":4}}</tool_call>',
    ):
        with pytest.raises(ValueError):
            parse(text)


def test_svg_gate():
    from tests.bienenelfe_replay.svg import validate_svg

    xml = '<svg xmlns="http://www.w3.org/2000/svg"><text>C-Kernel-Engine</text><text>Compiler</text><text>Generated C</text><text>CPU</text></svg>'
    assert validate_svg(xml)["elements"] == 5
    for mutation in (
        "<script/>",
        '<image href="external"/>',
        '<rect width="-3"/>',
        '<g onclick="test"/>',
    ):
        with pytest.raises(ValueError):
            validate_svg(xml.replace("</svg>", mutation + "</svg>"))


def test_normalized_moe(tmp_path):
    model = tiny(tmp_path, qwen=True)
    report = verify(model, [3, 7, 7, 5], [7, 7, 5, 4], tmp_path)
    assert report["routes"] == 16


def test_qwen_rejects_mismatched_tied_head(tmp_path):
    model = tiny(tmp_path, qwen=True)
    model.weights[2].data = model.weights[5].data
    with pytest.raises(RuntimeError):
        Decoder(model, tmp_path, 1).step(3)
