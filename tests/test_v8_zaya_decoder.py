"""Exercise generated ZAYA token input, tied readout, and continuation."""

from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np
import pytest

from tests.zaya_reference_inputs import rope_tables

from version.v8.scripts.build_zaya_decoder_v8 import build_decoder
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.zaya_packed_weights_v8 import PackedDecoderWeights


def run_decoder(directory, torch, ids, geometry, weights, history=None, *, file_backed=False, timings=None, trace=None, repeats=0):
    prefix = 0 if history is None else history[0]["prefix_key"].shape[0]
    rows = len(ids)
    graph, config, schema = build_decoder(rows, prefix_rows=prefix, **geometry)
    if geometry.get("packed"):
        weights = PackedDecoderWeights(graph, weights)
    directory.mkdir(parents=True)
    compile_started = perf_counter()
    run, arena, view, _ = compile_checked_weight_graph(
        directory, graph, weights, schema, source_config=config, file_backed=file_backed,
    )
    if timings is not None:
        timings["compile_and_load_seconds"] = perf_counter() - compile_started
    view("prompt_ids", np.int32)[:] = ids
    rotary = geometry.get("rotary_dim", 64)
    cosine, sine = rope_tables(torch, prefix, prefix + rows, rotary)
    view("cosine", np.uint16)[:] = cosine.view(torch.uint16).numpy()
    view("sine", np.uint16)[:] = sine.view(torch.uint16).numpy()
    limits = np.arange(prefix + 1, prefix + rows + 1, dtype=np.int32)
    view("ranges", np.int32)[:] = np.stack((np.zeros_like(limits), limits, limits, limits), axis=1)

    def read(layer, key):
        return view(f"layer_{layer}__{key}", np.uint16)

    for layer in range(geometry["layers"]):
        for key in ("qk_history", "v_history"):
            read(layer, key).fill(0)
        if history is not None:
            for key, value in history[layer].items():
                read(layer, key)[:] = value
    run_started = perf_counter()
    assert run(arena, len(arena)) == 0
    if timings is not None:
        timings["native_seconds"] = perf_counter() - run_started
    logits = view("readout_logits", np.uint16).copy()
    if repeats:
        samples = []
        for _ in range(repeats):
            before = getrusage(RUSAGE_SELF)
            started = perf_counter()
            status = run(arena, len(arena))
            elapsed = perf_counter() - started
            after = getrusage(RUSAGE_SELF)
            assert status == 0
            np.testing.assert_array_equal(view("readout_logits", np.uint16), logits)
            samples.append({"seconds": elapsed, "major_faults": after.ru_majflt - before.ru_majflt})
        timings["warm_decode" if prefix else "warm_prefill"] = samples
    diagnostics = []
    for layer in range(geometry["layers"]):
        diagnostics.append({
            "qk_history": read(layer, "qk_next_history").copy(),
            "v_history": read(layer, "v_next_history").copy(),
            "prefix_key": read(layer, "memory_key" if prefix else "key_rotary").copy(),
            "prefix_value": read(layer, "memory_value" if prefix else "v_mixed").copy(),
        })
    if trace is not None:
        for layer in range(geometry["layers"]):
            trace[f"layer_{layer}_output"] = view(f"layer_{layer}__output", np.float32).copy()
            state = torch.from_numpy(read(layer, "router_state").copy()).view(torch.bfloat16)
            trace[f"layer_{layer}_router_state"] = state.float().numpy()
            trace[f"layer_{layer}_expert_ids"] = view(f"layer_{layer}__expert", np.int32).copy()
            trace[f"layer_{layer}_route_weights"] = view(f"layer_{layer}__moe_route", np.float32).copy()
            logits_bf16 = torch.from_numpy(read(layer, "moe_logits").copy()).view(torch.bfloat16)
            trace[f"layer_{layer}_router_logits"] = logits_bf16.float().numpy()
    if not file_backed:
        tokens = view("prompt_ids", np.int32)
        tokens[0] = -1
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("readout_logits", np.uint16), logits)
        tokens[0] = (ids[0] + 1) % geometry["vocab"]
        assert run(arena, len(arena)) == 0
        assert not np.array_equal(view("readout_logits", np.uint16), logits)
        tokens[:] = ids
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(view("readout_logits", np.uint16), logits)
    return torch.from_numpy(logits).view(torch.bfloat16).float(), diagnostics


def test_generated_zaya_decoder(tmp_path):
    torch = pytest.importorskip("torch")
    geometry = dict(layers=2, vocab=23, width=17, heads=4, kv_heads=2, head_dim=8, rotary_dim=4,
                    router_width=7, experts=3, expert_inner=9)
    _, _, schema = build_decoder(5, **geometry)
    generator = torch.Generator().manual_seed(877)
    weights = {}
    for key, (shape, dtype) in schema.items():
        values = torch.randn(shape, generator=generator) * 0.25
        if key.endswith("_scale"):
            values = values + 1
        if key.endswith("balancing_biases"):
            values[-1] = -1
        weights[key] = values.bfloat16().view(torch.uint16).numpy() if dtype == "BF16" else values.numpy()
    tokens = np.array([3, 8, 4, 2, 11], dtype=np.int32)
    full_trace, tail_trace = {}, {}
    timings = {}
    full, expected = run_decoder(tmp_path / "full", torch, tokens, geometry, weights,
                                 trace=full_trace, repeats=2, timings=timings)
    assert len(timings["warm_prefill"]) == 2
    first, cache = run_decoder(tmp_path / "prefill", torch, tokens[:3], geometry, weights)
    tail, observed = run_decoder(tmp_path / "append", torch, tokens[3:], geometry, weights,
                                 history=cache, trace=tail_trace)
    assert set(full_trace) == set(tail_trace)
    for tensor, observed_slice in tail_trace.items():
        np.testing.assert_array_equal(observed_slice, full_trace[tensor][3:])
    assert not torch.equal(first, full)
    assert torch.count_nonzero(full) == geometry["vocab"]
    torch.testing.assert_close(tail, full, atol=0, rtol=0)
    for actual, oracle in zip(observed, expected, strict=True):
        for name in oracle:
            np.testing.assert_array_equal(actual[name], oracle[name])


def test_packed_profile_declares_providers_and_weight_layouts():
    geometry = dict(layers=2, vocab=23, width=32, heads=4, kv_heads=2, head_dim=16, rotary_dim=4,
                    router_width=7, experts=3, expert_inner=16)
    graph, _, schema = build_decoder(3, packed=True, **geometry)
    unmodified, _, plain_schema = build_decoder(3, **geometry)
    assert schema == plain_schema
    ops = graph["block_types"]["block"]["body"]["ops"]
    kernels = {op["id"]: op["kernel"] for op in ops}
    assert kernels["layer_0__q"] == "linear_rows_bf16_packed_checked"
    assert kernels["layer_0__qk_mixed"] == "conv1d_token_major_bf16_packed_checked"
    assert kernels["layer_0__context"] == "attention_ranges_checked_bf16_pv_f32"
    assert kernels["layer_0__moe_expert_output"] == "routed_swiglu_packed_bf16_checked"
    assert kernels["layer_0__qk_depthwise"] == "conv1d_token_major_bf16_checked"
    assert kernels["layer_0__moe_fc1"] == "linear_rows_bias_bf16_checked"
    assert kernels["readout_logits"] == unmodified["block_types"]["block"]["body"]["ops"][-1]["kernel"]
    weights = {name: np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
               for name, (shape, dtype) in schema.items() if dtype == "BF16"}
    prepared = PackedDecoderWeights(graph, weights)
    for key in prepared.transforms:
        assert prepared[key].shape == weights[key].shape
        assert prepared[key].dtype == weights[key].dtype
        assert not np.shares_memory(prepared[key], weights[key])
    assert prepared["model.embed_tokens.weight"] is weights["model.embed_tokens.weight"]
    assert len(prepared.transforms) == 16
    with pytest.raises(ValueError, match="complete 16-channel tiles"):
        build_decoder(3, packed=True, **{**geometry, "head_dim": 8})



def test_packed_cca_partitions_follow_projection_row_count():
    for rows, expected in ((1, 256), (6, 512)):
        graph, _, _ = build_decoder(rows, layers=1, packed=True)
        ops = {node["id"]: node for node in graph["block_types"]["block"]["body"]["ops"]}
        for name in ("q", "k", "v_current", "v_delayed"):
            assert ops[f"layer_0__{name}"]["params"]["call_constants"]["pair_chunk"] == expected
        assert ops["layer_0__attention_output"]["params"]["call_constants"]["pair_chunk"] == 256
