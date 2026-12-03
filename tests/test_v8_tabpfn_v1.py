"""Test the tabular circuit boundary and the pinned native classifier."""
import ctypes
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from version.v8.tabular.tabpfn_v1 import build, circuit
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, select_contiguous_sgemm
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

FIXTURE = Path(__file__).parent / "fixtures/tabpfn_v1/classification.json"


def test_attention_memory_contains_only_training_rows():
    graph = circuit(7, 2)
    attention = [op for op in graph.ops if op["op"] == "attention_cross_token_major_checked"]
    assert len(attention) == 12
    for op in attention:
        assert op["params"]["call_constants"]["memory_tokens"] == 7
        assert op["params"]["call_constants"]["query_tokens"] == 9
        for port in ("key", "value"):
            assert graph.buffers[op["graph_slots"]["inputs"][port]]["shape"] == [7, 512]
    with pytest.raises(ValueError):
        circuit(1, 3)


def test_generated_sgemm_bias_and_rejection(tmp_path, monkeypatch):
    from ctypes.util import find_library
    blas = os.environ.get("CK_BLAS_LIBRARY") or find_library("blas")
    if not blas or not hasattr(ctypes.CDLL(blas), "cblas_sgemm"):
        pytest.skip("LP64 CBLAS unavailable")
    monkeypatch.setenv("CK_BLAS_LIBRARY", blas)
    graph = Graph("linear_sgemm_probe", 3, 4, 1, 4)
    graph.project("result", "external:input", 4, 5, "p")
    select_contiguous_sgemm(graph.ops[0])
    graph.finish()
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    w = np.arange(20, dtype=np.float32).reshape(5, 4) / 8
    bias = np.arange(5, dtype=np.float32)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph.circuit, {"p.weight": w, "p.bias": bias}, graph.weights)
    view("input")[:] = x
    assert run(arena, len(arena)) == 0
    expected = x @ w.T + bias
    np.testing.assert_array_equal(view("result"), expected)
    view("input")[2, 1] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("result"), expected)
    view("input")[:] = x
    assert run(arena, len(arena)) == 0


def table_text(case):
    labels = case["labels"]
    lines = [f"{len(case['features'][0])} {len(set(labels))}"]
    for i, row in enumerate(case["features"]):
        values = ([labels[i]] if i < len(labels) else []) + row
        lines.append(" ".join(map(str, values)))
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("provider", ["portable", "sgemm", "fast_fp32", "packed_fp32"])
def test_released_native_classifier(tmp_path, monkeypatch, provider):
    checkpoint = os.environ.get("CK_TABPFN_V1_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_TABPFN_V1_CHECKPOINT to the pinned epoch-42 checkpoint")
    if provider != "portable" and not os.environ.get("CK_BLAS_LIBRARY"):
        from ctypes.util import find_library
        blas = find_library("blas")
        if not blas or not hasattr(ctypes.CDLL(blas), "cblas_sgemm"):
            pytest.skip("LP64 CBLAS unavailable")
        monkeypatch.setenv("CK_BLAS_LIBRARY", blas)
    if provider in ("fast_fp32", "packed_fp32") and not hasattr(ctypes.CDLL(os.environ["CK_BLAS_LIBRARY"]), "vsErf"):
        pytest.skip("optional vector erf unavailable")
    cases = json.loads(FIXTURE.read_text())["cases"]
    bundle = tmp_path / "model"
    build(bundle, Path(checkpoint), 12, 3, sgemm=provider == "sgemm",
          fast_fp32=provider == "fast_fp32", packed_fp32=provider == "packed_fp32",
          target_isa=local_target() if provider == "packed_fp32" else "portable")
    files = []
    for case in cases:
        path = tmp_path / case["dataset"]
        path.write_text(table_text(case))
        files.append(path)
    for raw in (False, True):
        cmd = [bundle/"classify", *(["--logits"] if raw else []), bundle/"weights.arena"]
        actual = subprocess.check_output([*cmd, *files, files[0]], text=True).splitlines()
        assert len(actual) == 9
        for i, case in enumerate([*cases, cases[0]]):
            values = np.array([list(map(float, row.split())) for row in actual[3*i:3*i+3]])
            np.testing.assert_allclose(values, case["logits" if raw else "probabilities"],
                                       atol=2e-4 if raw else 2e-5, rtol=0)
            if not raw:
                np.testing.assert_array_equal(values.argmax(1), case["target"])
    cmd = [bundle/"classify", bundle/"weights.arena"]
    # An unrelated query cannot enter the memory prefix of any transformer layer.
    changed = json.loads(json.dumps(cases[0]))
    changed["features"][-1] = [-12.0] * len(changed["features"][-1])
    predicted = subprocess.check_output(cmd, input=table_text(changed), text=True)
    unchanged = np.array([list(map(float, row.split())) for row in predicted.splitlines()[:2]])
    np.testing.assert_allclose(unchanged, cases[0]["probabilities"][:2], atol=2e-5, rtol=0)
    tokens = table_text(cases[0]).split()
    tokens[3] = "nan"
    for bad in ("2 2\n", " ".join(tokens), table_text(cases[0])+"extra"):
        rejected = subprocess.run(cmd, input=bad, capture_output=True, text=True)
        assert rejected.returncode and not rejected.stdout


def test_replay_publisher_oracle(monkeypatch):
    """Reproduce the frozen outputs directly with the pinned publisher implementation."""
    import hashlib
    import typing
    reference = os.environ.get("CK_TABPFN_V1_ORACLE")
    checkpoint = os.environ.get("CK_TABPFN_V1_CHECKPOINT")
    if not reference or not checkpoint:
        pytest.skip("set CK_TABPFN_V1_ORACLE and CK_TABPFN_V1_CHECKPOINT for live replay")
    from version.v8.tabular.tabpfn_v1 import CHECKPOINT_SHA256
    fixture = json.loads(FIXTURE.read_text())
    assert subprocess.check_output(["git", "-C", reference, "rev-parse", "HEAD"],
                                   text=True).strip() == fixture["source"].split("@")[1]
    path = Path(checkpoint)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CHECKPOINT_SHA256
    import torch
    import torch.nn.modules.transformer as transformer
    # The v1 release imported this typing alias from an older PyTorch namespace.
    monkeypatch.setattr(transformer, "Optional", typing.Optional, raising=False)
    monkeypatch.syspath_prepend(reference)
    from tabpfn.scripts.model_builder import load_model_only_inference
    from tabpfn.scripts.transformer_prediction_interface import transformer_predict
    (_, _, model), cfg = load_model_only_inference(path.parent, path.name, "cpu")
    rows = []
    hook = model.decoder.register_forward_hook(lambda m, inputs, out: rows.append(out[-3:, 0].detach().numpy()))
    try:
        for case in fixture["cases"]:
            x = torch.tensor(case["features"])[:, None, :]
            y = torch.tensor(case["labels"])[:, None]
            result = transformer_predict(model, x, y, len(y), inference_mode=True,
                                         preprocess_transform="none", multiclass_decoder="none",
                                         N_ensemble_configurations=1,
                                         normalize_with_sqrt=cfg.get("normalize_with_sqrt", False))
            np.testing.assert_allclose(result.numpy()[0], case["probabilities"], atol=2e-5, rtol=0)
            np.testing.assert_allclose(rows[-1], case["logits"], atol=2e-4, rtol=0)
    finally:
        hook.remove()


@pytest.mark.parametrize("pool", [False, True])
def test_cross_sgemm_head_stride_and_failure_atomicity(tmp_path, monkeypatch, pool):
    from ctypes.util import find_library

    blas = os.environ.get("CK_BLAS_LIBRARY") or find_library("blas")
    if not blas or not hasattr(ctypes.CDLL(blas), "cblas_sgemm"):
        pytest.skip("LP64 CBLAS unavailable")
    monkeypatch.setenv("CK_BLAS_LIBRARY", blas)
    root = Path(__file__).resolve().parents[1]
    library = tmp_path / "checked.so"
    subprocess.run(["cc", "-std=c11", "-O2", "-shared", "-fPIC",
                    root / "src/kernels/linear_rows_sgemm_checked.c",
                    root / "src/ck_threadpool.c", root / "src/ckernel_strict.c",
                    "-I", root / "include", "-o", library, "-lm", "-ldl", "-pthread"], check=True)
    dll = ctypes.CDLL(str(library))
    monkeypatch.setenv("CK_NUM_THREADS", "4")
    operate = dll.ck_attention_cross_sgemm_pool_f32 if pool else dll.ck_attention_cross_sgemm_f32
    size = ctypes.c_size_t
    ptr = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    operate.argtypes = [ptr, size] * 5 + [size] * 4
    rng = np.random.default_rng(101)
    q, k, v = [rng.standard_normal((rows, 2, 3)).astype("f") for rows in (21, 3, 3)]
    scratch = np.empty(21 * (3 + 6), np.float32)
    output = np.full_like(q, -11)

    def run(space):
        return operate(q, q.size, k, k.size, v, v.size, output, output.size,
                       scratch, space, 21, 3, 2, 3)

    scores = np.einsum("qhd,khd->qhk", q, k) / np.sqrt(3)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    expected = np.einsum("qhk,khd->qhd", weights / weights.sum(-1, keepdims=True), v)
    assert run(scratch.size - 1) != 0
    assert (output == -11).all()
    saved = v[-1, -1, -1]
    v[-1, -1, -1] = np.nan
    assert run(scratch.size) != 0
    assert (output == -11).all()
    v[-1, -1, -1] = saved
    assert run(scratch.size) == 0
    np.testing.assert_allclose(output, expected, atol=5e-7, rtol=1e-6)

def local_target():
    from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
    for target in ("avx512_vnni", "avx2_fma"):
        try:
            checked_target_flags(target)
            return target
        except ValueError:
            continue
    return "portable"


@pytest.mark.parametrize("target", ["portable", "host"])
def test_generated_immutable_panel_weights(tmp_path, monkeypatch, target):
    monkeypatch.setenv("CK_NUM_THREADS", "4")
    rng = np.random.default_rng(93)
    rows, inputs, outputs = 13, 17, 96
    x = rng.standard_normal((rows, inputs)).astype("f")
    weights = rng.standard_normal((outputs, inputs)).astype("f")
    bias = rng.standard_normal(outputs).astype("f")
    graph = Graph("panel_projection_probe", rows, inputs, 1, inputs)
    graph.project("result", "external:input", inputs, outputs, "projection")
    op = graph.ops[0]
    select_contiguous_sgemm(op)
    op["kernel"] = "linear_rows_panel32_checked_f32"
    graph.weights["projection.weight"] = ([outputs // 32, 2, inputs, 16], "F32")
    packed = weights.reshape(-1, 2, 16, inputs).transpose(0, 1, 3, 2).copy()
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph.finish().circuit, {"projection.weight": packed, "projection.bias": bias},
        graph.weights, target_isa=local_target() if target == "host" else "portable")
    view("input")[:] = x
    assert run(arena, len(arena)) == 0
    result = view("result").copy()
    np.testing.assert_allclose(result, x.astype("d") @ weights.astype("d").T + bias,
                               atol=3e-6, rtol=1e-6)
    view("input")[-1, -1] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("result"), result)
    view("input")[:] = x
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("result"), result)
