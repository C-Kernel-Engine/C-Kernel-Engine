"""Compare a connected generated ZAYA layer with eager PyTorch."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_zaya_cca_ingress import SHARD_SHA256
from version.v8.scripts.build_zaya_decoder_layer_v8 import build_layer
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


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
    run, arena, view, _ = compile_checked_weight_graph(directory, graph, payload, schema, source_config=source)
    view("hidden", np.float32)[:] = hidden.numpy()
    if prior is not None:
        view("prior_state", np.uint16)[:] = bits(prior)
    start = 0 if prefix is None else prefix["key_rotary"].shape[0]
    stop = start + rows
    limits = np.arange(start + 1, stop + 1, dtype=np.int32)
    view("ranges", np.int32)[:] = np.stack((np.zeros_like(limits), limits, limits, limits), axis=1)
    rotary = config.get("rotary_dim", 64)
    angles = torch.arange(start, stop)[:, None] / (5000000.0 ** (torch.arange(0, rotary, 2) / rotary))
    view("cosine", np.uint16)[:] = bits(angles.cos().bfloat16())
    view("sine", np.uint16)[:] = bits(angles.sin().bfloat16())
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
