"""Compare generated Inkling core-gate scores with independent arithmetic."""

import ast
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.decision.build_inkling_decision_core_gate import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def verify_scores(tmp_path, weights, width, pointer_width, reference, *, atol):
    graph, config, schema = build_circuit(2, 5, width=width, pointer_width=pointer_width)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)
    rng = np.random.default_rng(17)
    decide = rng.standard_normal((2, width), dtype=np.float32)
    options = rng.standard_normal((5, width), dtype=np.float32)
    # Include a low-amplitude row where the declared RMS epsilon matters.
    decide[1] *= np.float32(1e-4)
    options[2] *= np.float32(1e-4)
    owner = np.array([0, 0, 1, 1, 1], dtype=np.int32)
    view("decide")[:] = decide
    view("option")[:] = options
    view("owner", np.int32)[:] = owner
    assert run(arena, len(arena)) == 0
    original = view("scores").copy()
    expected = reference(decide, options)
    print("core-gate score max absolute error", np.max(np.abs(original - expected)))
    np.testing.assert_allclose(original, expected, atol=atol, rtol=0)
    order = [4, 1, 3, 0, 2]
    view("owner", np.int32)[:] = owner[order]
    view("option")[:] = options[order]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("scores"), original[order])
    prior = view("scores").copy()
    view("owner", np.int32)[0] = 2
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("scores"), prior)
    view("owner", np.int32)[:] = owner
    view("option")[:] = options
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("scores"), original)


def test_generated_gate_grouping_and_recovery(tmp_path):
    width, pointer_width = 13, 7
    _, _, schema = build_circuit(2, 5, width=width, pointer_width=pointer_width)
    rng = np.random.default_rng(954)
    weights = {name: rng.standard_normal(shape, dtype=np.float32) * np.float32(.15)
               for name, (shape, _) in schema.items()}

    def project(features, prefix):
        normalized = features * weights["norm.weight"] / np.sqrt(
            np.mean(features * features, axis=-1, keepdims=True) + np.float32(2.0 ** -23)
        )
        return normalized @ weights[prefix + ".weight"].T + weights[prefix + ".bias"]

    def reference(decide, options):
        queries = project(decide, "q")
        keys = project(options, "k")
        return np.concatenate((keys[:2] @ queries[0], keys[2:] @ queries[1])) / math.sqrt(pointer_width)

    verify_scores(tmp_path, weights, width, pointer_width, reference, atol=2e-6)


def test_released_core_gate_against_publisher(tmp_path):
    asset_dir = os.environ.get("CK_INKLING_DECISION_GATE_ASSETS")
    if not asset_dir:
        pytest.skip("set CK_INKLING_DECISION_GATE_ASSETS to the pinned heads.pt and modeling.py")
    torch = pytest.importorskip("torch")
    directory = Path(asset_dir)
    assets = {
        "heads.pt": "0e00c0a0a7d187b31a799ad006429997200fa77153f9f2ed9414b6589a15f86b",
        "modeling.py": "07750982af1c7bd139e9c5d6f02e1ea920568cbb8abd364bac79542c229e9063",
    }
    for filename, sha256 in assets.items():
        with (directory / filename).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == sha256
    source = ast.parse((directory / "modeling.py").read_text())
    gate = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "CoreGateHead")
    namespace = {"torch": torch, "nn": torch.nn, "math": math}
    exec(compile(ast.Module(body=[gate], type_ignores=[]), "publisher CoreGateHead", "exec"), namespace)
    tensors = torch.load(directory / "heads.pt", map_location="cpu", weights_only=True)["core_gate"]
    oracle = namespace["CoreGateHead"]().eval()
    oracle.load_state_dict(tensors, strict=True)
    weights = {name: tensor.numpy() for name, tensor in tensors.items()}

    def reference(decide, options):
        questions, candidates = torch.from_numpy(decide), torch.from_numpy(options)
        with torch.inference_mode():
            return torch.cat((oracle(questions[0], candidates[:2]), oracle(questions[1], candidates[2:]))).numpy()

    verify_scores(tmp_path, weights, 2304, 256, reference, atol=2e-5)
