"""Generated Strands pointer scores on independent and publisher fixtures."""

import hashlib
from math import sqrt
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.decision.build_strands_pointer_head import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def check_scores(tmp_path, query, key, owner, weights, expected, pointer_width):
    graph, config, declarations = build_circuit(
        len(query), len(key), query.shape[1], pointer_width,
    )
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, declarations, source_config=config,
    )
    view("decide")[:] = query
    view("option")[:] = key
    view("owner", np.int32)[:] = owner
    assert run(arena, len(arena)) == 0
    scores = view("scores")
    np.testing.assert_allclose(scores, expected, atol=4e-6, rtol=2e-6)
    # Independently check the map's FP64 reduction and FP32 scale boundary.
    projected_queries, projected_keys = view("query"), view("key")
    exact = np.array([
        np.float32(sum(float(q) * float(k) for q, k in zip(projected_queries[index], row, strict=True)))
        for index, row in zip(owner, projected_keys, strict=True)
    ], dtype=np.float32) * np.float32(1.0 / sqrt(pointer_width))
    np.testing.assert_array_equal(scores, exact)
    initial = scores.copy()
    print(f"pointer max score error: {np.max(np.abs(initial - expected)):.8g}")

    # Reorder the rows while retaining the owner and option identity together.
    reverse = np.arange(len(key) - 1, -1, -1)
    view("option")[:] = key[reverse]
    view("owner", np.int32)[:] = owner[reverse]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(scores, initial[reverse])

    view("owner", np.int32)[-1] = len(query)
    assert run(arena, len(arena)) < 0
    np.testing.assert_array_equal(scores, initial[reverse])
    view("owner", np.int32)[:] = owner
    view("option")[:] = key
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(scores, initial)


def test_synthetic_pointer_scores(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    generator = np.random.default_rng(194)
    _, _, declarations = build_circuit(3, 6, 19, 7)
    weights = {name: generator.standard_normal(shape, dtype=np.float32) * np.float32(.1)
               for name, (shape, _) in declarations.items()}
    query = generator.standard_normal((3, 19), dtype=np.float32)
    key = generator.standard_normal((6, 19), dtype=np.float32)
    owner = np.array([2, 0, 1, 2, 2, 0], dtype=np.int32)

    def project(x, name):
        norm = torch.nn.functional.layer_norm(
            torch.tensor(x), (19,), torch.tensor(weights["norm.weight"]),
            torch.tensor(weights["norm.bias"]),
        )
        return torch.nn.functional.linear(
            norm, torch.tensor(weights[f"{name}.weight"]), torch.tensor(weights[f"{name}.bias"]),
        )

    expected = (project(query, "q")[owner] * project(key, "k")).sum(dim=-1) / sqrt(7)
    check_scores(tmp_path, query, key, owner, weights, expected.numpy(), 7)


def test_released_pointer_scores(tmp_path):
    location = os.environ.get("CK_STRANDS_POINTER_ASSETS")
    if not location:
        pytest.skip("set CK_STRANDS_POINTER_ASSETS to the pinned pointer weights and feature capture")
    from safetensors.numpy import load_file

    assets = Path(location)
    for file, digest in {
        "head-0.npz": "0011065e5e5daa709c1059fd734f2d08fa3ab56eaf3792dff289ac91f6e66afe",
        "head.safetensors": "ace56742545b505e6fae34ada85c8edbeedb23ba8974d8680aebe0380d6083a1",
    }.items():
        with (assets / file).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == digest
    weights = load_file(assets / "head.safetensors")
    with np.load(assets / "head-0.npz", allow_pickle=False) as capture:
        decide, options, scores = (capture[name] for name in ("decide", "options", "scores"))
    questions, count, width = options.shape
    assert (questions, count, width) == (2, 3, 2048)
    # The publisher batches the questions at a common option width. Keep two
    # active options on the first question and all three on the second.
    valid = [0, 1, 3, 4, 5]
    owner = np.repeat(np.arange(questions, dtype=np.int32), count)[valid]
    check_scores(tmp_path, decide, options.reshape(-1, width)[valid], owner,
                 weights, scores.ravel()[valid], weights["q.weight"].shape[0])
