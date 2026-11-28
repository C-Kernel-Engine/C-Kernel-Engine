"""Exercise layer connection and independent state across the generated stack."""
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_nemotron_asr_conformer_block import build_circuit, build_stack
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def run_stack(folder, graph, weights, chunks, *, layers, width, taps):
    state = [dict(conv_history=np.zeros((width, taps - 1), dtype=np.float32)) for _ in range(layers)]
    for index, chunk in enumerate(chunks):
        root = folder / str(index)
        root.mkdir()
        rows, memory = chunk["mask"].shape
        circuit, config, declared = graph(rows, memory - rows)
        run, arena, view, _ = compile_checked_weight_graph(root, circuit, weights, declared, source_config=config)
        view("input")[:] = chunk["input"]
        view("relative_input")[:] = chunk["relative_input"]
        ranges = view("ranges", np.int32)
        for row, mask in enumerate(chunk["mask"]):
            visible = np.flatnonzero(mask)
            assert len(visible) and np.all(np.diff(visible) == 1)
            first, end = visible[0], visible[-1] + 1
            ranges[row] = [first, end, end, end]
        for layer, saved in enumerate(state):
            stem = f"l{layer}."
            for name in ("content_bias", "position_bias"):
                view(stem + name)[:] = chunk[stem + name]
            for name, value in saved.items():
                view(stem + name)[:] = value
        assert run(arena, len(arena)) == 0
        output = view("output").copy()
        for layer, saved in enumerate(state):
            stem = f"l{layer}."
            saved["key_history"] = view(stem + ("key" if index else "k")).copy()
            saved["value_history"] = view(stem + ("value" if index else "v")).copy()
            saved["conv_history"] = np.concatenate(
                (saved["conv_history"], view(stem + "glu")), axis=-1)[:, 1 - taps:].copy()
        yield output


def test_authoring_binds_independent_layer_state_and_shared_positions():
    graph, _, weights = build_stack(3, 2, width=12, heads=3, inner=17, taps=5, layers=2)
    ops = {node["id"]: node for node in graph["block_types"]["block"]["body"]["ops"]}
    assert ops["l0_ff1_norm"]["graph_slots"]["inputs"]["input"] == "external:input"
    assert ops["l1_ff1_norm"]["graph_slots"]["inputs"]["input"] == "l0.output"
    assert ops["l1_relative"]["graph_slots"]["inputs"]["input"] == "external:relative_input"
    assert ops["l1_key"]["graph_slots"]["inputs"]["prefix"] == "external:l1.key_history"
    assert ops["l0_key"]["graph_slots"]["inputs"]["prefix"] == "external:l0.key_history"
    assert "constant.macaron_half" in weights
    assert ops["l1_output"]["graph_slots"]["outputs"]["output"] == "output"


def test_small_generated_stack_matches_independent_entries(tmp_path):
    from functools import partial

    width, heads, inner, taps, rows, layers = 12, 3, 17, 5, 3, 3
    dimensions = dict(width=width, heads=heads, inner=inner, taps=taps)
    graph, config, local = build_circuit(rows, 0, **dimensions)
    stack = partial(build_stack, **dimensions, layers=layers)
    rng = np.random.default_rng(101)
    chunk = {"input": rng.standard_normal((rows, width), dtype=np.float32),
             "relative_input": rng.standard_normal((2 * rows - 1, width), dtype=np.float32),
             "mask": np.ones((rows, rows), dtype=bool)}
    weights = {}
    reference = chunk["input"].copy()
    for layer in range(layers):
        prepared = {name: rng.standard_normal(shape, dtype=np.float32) * 0.2
                    for name, (shape, _) in local.items()}
        prepared["constant.macaron_half"].fill(0.5)
        prepared["conv.depthwise_conv.bias"].fill(0)
        stem = f"l{layer}."
        weights.update({name if name.startswith("constant.") else stem + name: value
                        for name, value in prepared.items()})
        folder = tmp_path / f"independent{layer}"
        folder.mkdir()
        run, arena, view, _ = compile_checked_weight_graph(folder, graph, prepared, local, source_config=config)
        view("input")[:] = reference
        view("relative_input")[:] = chunk["relative_input"]
        view("ranges", np.int32)[:] = [0, rows, rows, rows]
        for name in ("content_bias", "position_bias"):
            chunk[stem + name] = rng.standard_normal(width, dtype=np.float32)
            view(name)[:] = chunk[stem + name]
        assert run(arena, len(arena)) == 0
        reference = view("output").copy()
    actual, = run_stack(tmp_path, stack, weights, [chunk], layers=layers, width=width, taps=taps)
    np.testing.assert_array_equal(actual, reference)


def test_released_full_stack(tmp_path):
    trace = os.environ.get("CK_NEMOTRON_ASR_STACK_REFERENCE")
    checkpoint = os.environ.get("CK_NEMOTRON_ASR_CHECKPOINT")
    if not trace or not checkpoint:
        pytest.skip("pinned released stack capture and model unavailable")
    from safetensors import safe_open
    from version.v8.scripts.capture_nemotron_asr_streaming_reference import MODEL_SHA256, digest

    artifact = Path(checkpoint) / "model.safetensors"
    assert digest(artifact) == MODEL_SHA256
    _, _, schema = build_stack(2, 0)
    with safe_open(artifact, framework="numpy") as store, np.load(trace, allow_pickle=False) as ref:
        weights, extra = {}, {}
        for name, (shape, _) in schema.items():
            if name == "constant.macaron_half":
                value = np.full(shape, 0.5, dtype=np.float32)
            elif name.endswith(".conv.depthwise_conv.bias"):
                value = np.zeros(shape, dtype=np.float32)
            else:
                layer, parameter = name.split(".", 1)
                value = store.get_tensor(f"encoder.layers.{layer[1:]}.{parameter}").reshape(shape)
            weights[name] = value
        for layer in range(24):
            for name, symbol in (("content_bias", "bias_u"), ("position_bias", "bias_v")):
                extra[f"l{layer}.{name}"] = store.get_tensor(
                    f"encoder.layers.{layer}.self_attn.{symbol}").reshape(-1)
        for lk in (1, 6):
            folder = tmp_path / str(lk)
            folder.mkdir()
            chunks = [{**extra, **{name: ref[f"lk{lk}_{index}_{name}"]
                       for name in ("input", "relative_input", "mask", "output")}}
                      for index in (0, 1)]
            for index, actual in enumerate(run_stack(folder, build_stack, weights, chunks,
                                                     layers=24, width=1024, taps=9)):
                expected = chunks[index]["output"]
                print(f"lookahead {lk}, chunk {index}: max abs {np.abs(actual - expected).max():.9g}", flush=True)
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
