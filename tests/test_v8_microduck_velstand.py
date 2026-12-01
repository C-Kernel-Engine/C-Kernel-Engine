"""Replay Microduck observation vectors against the released ONNX policy."""

import hashlib
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest

from version.v8.scripts.build_microduck_velstand_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def test_generated_standardized_elu_policy(tmp_path):
    graph, config, schema = build_circuit((7, 11, 13, 5, 3))
    rng = np.random.default_rng(258)
    weights = {name: rng.normal(0, 0.25, shape).astype(np.float32) for name, (shape, _) in schema.items()}
    weights["obs.scale"] = rng.uniform(0.2, 2, 7).astype(np.float32)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)
    obs = rng.normal(0, 0.5, (1, 7)).astype(np.float32)
    view("obs")[:] = obs
    assert run(arena, len(arena)) == 0
    expected = (obs - weights["obs.mean"]) / weights["obs.scale"]
    np.testing.assert_array_equal(view("normalized"), expected)
    for index in (0, 2, 4, 6):
        expected = expected @ weights[f"mlp.{index}.weight"].T + weights[f"mlp.{index}.bias"]
        if index != 6:
            expected = np.where(expected > 0, expected, np.expm1(expected))
    np.testing.assert_allclose(view("actions"), expected, atol=2e-6, rtol=2e-6)
    first = view("actions").copy()
    view("obs")[0, -1] = np.nan
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(view("actions"), first)
    view("obs")[:] = obs
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("actions"), first)


def test_released_microduck_velstand_onnx(tmp_path):
    asset = os.environ.get("CK_MICRODUCK_VELSTAND_ONNX")
    if not asset:
        pytest.skip("pinned Microduck velstand ONNX is required")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    asset = Path(asset)
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == (
        "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a")
    model = onnx.load(asset)
    assert [node.op_type for node in model.graph.node] == ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]
    graph, config, schema = build_circuit()
    tensors = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
    weights = {n: tensors[n] for n in schema if n.startswith("mlp.")}
    weights["obs.mean"] = tensors[model.graph.node[0].input[1]].reshape(61)
    weights["obs.scale"] = tensors[model.graph.node[1].input[1]].reshape(61)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, schema, source_config=config,
        target_isa=os.environ.get("CK_MICRODUCK_TARGET_ISA", "portable"),
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(asset), sess_options=opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(732)
    max_error = 0.0
    for values in rng.normal(0, 0.15, (32, 1, 61)).astype(np.float32):
        view("obs")[:] = values
        assert run(arena, len(arena)) == 0
        reference = session.run(None, {"obs": values})[0]
        observed = view("actions")
        np.testing.assert_allclose(observed, reference, atol=3e-5, rtol=3e-5)
        max_error = max(max_error, float(np.max(np.abs(observed - reference))))
    previous = view("actions").copy()

    def timed(fn):
        for _ in range(16):
            fn()
        samples = []
        for _ in range(128):
            t = perf_counter_ns()
            fn()
            samples.append((perf_counter_ns() - t) / 1000)
        return np.percentile(samples, [50, 95]).tolist()

    native_us = timed(lambda: run(arena, len(arena)))
    reference_us = timed(lambda: session.run(None, {"obs": values}))
    np.testing.assert_array_equal(view("actions"), previous)
    print(dict(max_abs=max_error, cke_us=native_us, onnxruntime_us=reference_us), flush=True)
