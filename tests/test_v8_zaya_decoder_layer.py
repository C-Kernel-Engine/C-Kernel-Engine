"""Compare a connected generated ZAYA layer with eager PyTorch."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_zaya_cca_ingress import SHARD_SHA256
from tests.zaya_reference_inputs import rope_tables
from version.v8.scripts.build_zaya_decoder_layer_v8 import build_layer
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.zaya_packed_weights_v8 import PackedDecoderWeights


def run_layer(directory, torch, config, weights, hidden, prior=None, prefix=None):
    rows, width = hidden.shape
    graph, source, schema = build_layer(
        rows, prefix_rows=0 if prefix is None else prefix["key_rotary"].shape[0],
        width=width, use_prior_state=prior is not None, **config,
    )
    directory.mkdir()

    def bits(tensor):
        return tensor.contiguous().view(torch.uint16).numpy()

    payload = {name: bits(weights[name]) if dtype == "BF16" else weights[name].numpy()
               for name, (_, dtype) in schema.items()}
    if config.get("packed"):
        payload = PackedDecoderWeights(graph, payload)
    run, arena, view, _ = compile_checked_weight_graph(directory, graph, payload, schema, source_config=source)
    view("hidden", np.float32)[:] = hidden.numpy()
    if prior is not None:
        view("prior_state", np.uint16)[:] = bits(prior)
    start = 0 if prefix is None else prefix["key_rotary"].shape[0]
    stop = start + rows
    limits = np.arange(start + 1, stop + 1, dtype=np.int32)
    view("ranges", np.int32)[:] = np.stack((np.zeros_like(limits), limits, limits, limits), axis=1)
    rotary = config.get("rotary_dim", 64)
    cosine, sine = rope_tables(torch, start, stop, rotary)
    view("cosine", np.uint16)[:] = bits(cosine)
    view("sine", np.uint16)[:] = bits(sine)
    for key in ("qk_history", "v_history"):
        view(key, np.uint16).fill(0)
    if prefix is not None:
        for target, origin in (("qk_history", "qk_next_history"), ("v_history", "v_next_history"),
                               ("prefix_key", "key_rotary"), ("prefix_value", "v_mixed")):
            view(target, np.uint16)[:] = prefix[origin]
    assert run(arena, len(arena)) == 0

    def bf16(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    def affine(branch, residual, stem):
        stem = f"post_{stem}_residual_scale."
        return ((branch + weights[stem + "hidden_states_bias"]) * weights[stem + "hidden_states_scale"] +
                (residual + weights[stem + "residual_bias"]) * weights[stem + "residual_scale"])

    post_attention = torch.from_numpy(view("post_attention").copy())
    output = torch.from_numpy(view("output").copy())
    torch.testing.assert_close(post_attention, affine(bf16("attention_output"), hidden, "attention"), rtol=0, atol=0)
    torch.testing.assert_close(output, affine(bf16("expert_output"), post_attention, "mlp"), rtol=0, atol=0)
    result = {key: view(key, np.uint16).copy() for key in (
        "qk_next_history", "v_next_history", "key_rotary", "v_mixed", "router_input", "router_state")}
    result.update(output=output.numpy(), expert=view("expert", np.int32).copy())
    view("hidden", np.float32)[-1, -1] = np.inf
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), result["output"])
    view("hidden", np.float32)[:] = hidden.numpy()
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), result["output"])
    return result


def test_generated_zaya_layer(tmp_path):
    torch = pytest.importorskip("torch")
    random = torch.Generator().manual_seed(211)
    config = {"heads": 4, "kv_heads": 2, "head_dim": 8, "rotary_dim": 4,
              "router_width": 7, "experts": 3, "expert_inner": 9}
    _, _, schema = build_layer(5, width=17, use_prior_state=True, **config)
    weights = {}
    for key, (shape, dtype) in schema.items():
        value = torch.randn(shape, generator=random) * 0.25
        if key.endswith("_scale"):
            value = value + 1
        weights[key] = value.bfloat16() if dtype == "BF16" else value
    weights["mlp.gate.balancing_biases"][-1] = -1
    hidden, prior = torch.randn((5, 17), generator=random), torch.randn((5, 7), generator=random).bfloat16()
    whole = run_layer(tmp_path / "whole", torch, config, weights, hidden, prior)
    first = run_layer(tmp_path / "first", torch, config, weights, hidden[:2], prior[:2])
    tail = run_layer(tmp_path / "tail", torch, config, weights, hidden[2:], prior[2:], first)
    for key in ("output", "router_state", "expert", "key_rotary", "v_mixed"):
        np.testing.assert_array_equal(whole[key][2:], tail[key])
    for key in ("qk_next_history", "v_next_history"):
        np.testing.assert_array_equal(whole[key], tail[key])


def test_released_zaya_layer(tmp_path):
    shard = os.environ.get("CK_ZAYA_LAYER0_SHARD")
    text = os.environ.get("CK_ZAYA_TEXT_REFERENCE")
    router = os.environ.get("CK_ZAYA_ROUTER_REFERENCE")
    if not shard or not text or not router:
        pytest.skip("pinned ZAYA shard, prompt and layer-zero publisher captures are required")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    with Path(shard).open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == SHARD_SHA256
    with np.load(text, allow_pickle=False) as source:
        hidden = torch.from_numpy(source["layer0_prefill_bf16"][0].copy()).view(torch.bfloat16).float()
    with np.load(router, allow_pickle=False) as source:
        expected = source["layer_output"][0].copy()
        expected_ids = source["selected_expert"].copy()
        expected_router_input = source["router_input"][0].copy()
    _, _, schema = build_layer(hidden.shape[0])
    with safe_open(shard, framework="pt", device="cpu") as source:
        weights = {key: source.get_tensor("model.layers.0." + key) for key in schema}
    native = run_layer(tmp_path / "pinned", torch, {}, weights, hidden)
    np.testing.assert_array_equal(native["expert"], expected_ids)
    router_input = torch.from_numpy(native["router_input"]).view(torch.bfloat16).float().numpy()
    np.testing.assert_allclose(router_input, expected_router_input, rtol=0.016, atol=0.001)
    diff = np.abs(native["output"] - expected)
    print(f"Connected layer max_abs={diff.max():.8g} rmse={np.sqrt(np.mean(diff**2)):.8g}")
    np.testing.assert_allclose(native["output"], expected, rtol=0.016, atol=0.001)



def test_released_zaya_layer36_cached_partition(tmp_path):
    shard = os.environ.get("CK_ZAYA_LAYER36_SHARD")
    boundaries = os.environ.get("CK_ZAYA_LAYER36_CACHED_BOUNDARIES")
    reference = os.environ.get("CK_ZAYA_CACHED_TEXT_REFERENCE")
    if not shard or not boundaries or not reference:
        pytest.skip("released ZAYA layer-36 shard, cache and text trajectory are required")
    from scripts.zaya_checkpoint import packed_cpu_profile
    try:
        packed_cpu_profile()
    except (OSError, ValueError):
        pytest.skip("packed BF16 is unavailable")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    with np.load(reference, allow_pickle=False) as capture:
        hidden = torch.from_numpy(capture["layer_35_output_step_1"][0].copy())
        prior = torch.from_numpy(capture["layer_35_router_state_step_1"][0].copy()).bfloat16()
        expected = capture["layer_36_output_step_1"][0].copy()
    with np.load(boundaries, allow_pickle=False) as capture:
        prefix = {name: capture[name].copy() for name in ("qk_next_history", "v_next_history", "key_rotary", "v_mixed")}
        np.testing.assert_array_equal(capture["oracle_output"], expected)
    _, _, schema = build_layer(1, use_prior_state=True, packed=True)
    with safe_open(shard, framework="pt", device="cpu") as source:
        weights = {name: source.get_tensor("model.layers.36." + name) for name in schema}
    native = run_layer(tmp_path / "replay", torch, {"packed": True}, weights, hidden, prior, prefix)
    np.testing.assert_array_equal(native["output"], expected)


def test_layer_zero_packed_operands(tmp_path):
    """Replay independent publisher taps on identical operands for issue #1606."""
    from tests.test_v8_bf16_packed_grouped_conv import PROJECTION_STEM, check_conv
    from tests.test_v8_bf16_packed_bias import run_projection
    from tests.test_v8_bf16_packed_expert_partitions import run_experts

    shard = os.getenv("CK_ZAYA_LAYER0_SHARD")
    taps = os.getenv("CK_ZAYA_LAYER0_TAPS")
    if not shard or not taps:
        pytest.skip("set CK_ZAYA_LAYER0_SHARD and CK_ZAYA_LAYER0_TAPS for the France capture")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    with Path(shard).open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == SHARD_SHA256
    with np.load(taps, allow_pickle=False) as capture:
        data = {key: torch.from_numpy(capture[key].copy()) for key in (
            "qk_depthwise", "qk_mixed", "router_input", "router_state", "expert", "moe_route", "expert_output")}
    with safe_open(shard, framework="pt", device="cpu") as source:
        def get(name):
            return source.get_tensor("model.layers.0." + name)

        stem = PROJECTION_STEM + "conv_qk_grouped."
        args = (torch, data["qk_depthwise"].bfloat16(), get(stem+"weight"), get(stem+"bias"),
                10, data["qk_mixed"].bfloat16())
        assert check_conv(tmp_path/"packed", *args)
        check_conv(tmp_path/"ordered", *args, packed=False, expected_mismatches=1)
        x = data["router_input"].bfloat16()
        (tmp_path/"router").mkdir()
        projected = run_projection(tmp_path/"router", torch, x, get("mlp.gate.down_proj.weight"),
                                   get("mlp.gate.down_proj.bias"), chunk=512)
        torch.testing.assert_close(projected, data["router_state"].bfloat16(), rtol=0, atol=0)
        selected, ids = torch.unique(data["expert"], sorted=True, return_inverse=True)
        gate, down = [get("mlp.experts." + name)[selected.long()] for name in ("gate_up_proj", "down_proj")]
        expert = run_experts(tmp_path/"experts", torch, x, ids.int(), data["moe_route"], gate, down, 256, 512)
        torch.testing.assert_close(expert, data["expert_output"].bfloat16(), rtol=0, atol=0)
