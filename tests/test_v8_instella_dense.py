"""Packed dense Instella-3B, native token-ID to logits versus independent NumPy.

CK_INSTELLA_Q8_GGUF pins Melechtna/Instella-3B-Instruct-GGUF, revision
52593ca6b5e0be449450cf596ddddc6a8e1fe302, Instella-3B-Q8.gguf.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.instella_dense_v8 import decoder, load_q8


def reference(ids, weights, heads, depth):
    """Decode 34-byte Q8_0 blocks and apply the publisher's full-width Q/K RMSNorm."""
    def unpack(key):
        rows = np.asarray(weights[key]).reshape(-1, 34)
        scale = rows[:, :2].view("<f2").astype(np.float32)
        return (scale * rows[:, 2:].view(np.int8)).ravel()

    def project(x, key):
        matrix = unpack(key + ".weight").reshape(-1, x.shape[-1])
        return (x.astype(np.float64) @ matrix.astype(np.float64).T).astype(np.float32)

    def norm(x, key):
        values = x.astype(np.float64)
        rms = np.sqrt((values**2).mean(axis=-1, keepdims=True) + 1e-5)
        return ((values / rms) * weights[key + ".weight"]).astype(np.float32)

    rows = len(ids)
    width = len(weights["output_norm.weight"])
    d = width // heads
    angles = np.outer(np.arange(rows), 10000. ** (-np.arange(0, d, 2) / d))
    cos, sin = np.cos(angles), np.sin(angles)

    def rotary(x):
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate((a * cos - b * sin, a * sin + b * cos), axis=-1)

    x = unpack("token_embd.weight").reshape(-1, width)[ids]
    for i in range(depth):
        prefix = f"blk.{i}."
        hidden = norm(x, prefix + "attn_norm")

        def heads_for(role):
            key = prefix + "attn_" + role
            output = project(hidden, key)
            if role != "v":
                output = norm(output, key + "_norm")
            return output.reshape(rows, heads, d).transpose(1, 0, 2)

        q, k, v = map(heads_for, ("q", "k", "v"))
        logits = (rotary(q) @ rotary(k).transpose(0, 2, 1)) / np.sqrt(d)
        logits[:, np.triu(np.ones((rows, rows), dtype=bool), 1)] = -np.inf
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        attn = (probs @ v).transpose(1, 0, 2).reshape(rows, width).astype(np.float32)
        x += project(attn, prefix + "attn_output")
        hidden = norm(x, prefix + "ffn_norm")
        gate = project(hidden, prefix + "ffn_gate")
        up = project(hidden, prefix + "ffn_up")
        x += project((gate / (1 + np.exp(-gate))) * up, prefix + "ffn_down")
    return project(norm(x, "output_norm"), "output")


def test_declared_inventory():
    graph, _ = decoder(2)
    assert len(graph.weights) == 399
    for key in ("q", "k"):
        assert graph.weights[f"blk.0.attn_{key}_norm.weight"] == ([2560], "F32")
    with pytest.raises(ValueError):
        decoder(4097)
    for rows, capacity in ((2, 4), (1, 0), (1, 4097), (1, True)):
        with pytest.raises(ValueError, match="cached decode"):
            decoder(rows, capacity=capacity)
    step, _ = decoder(1, capacity=8)
    assert step.weights == graph.weights
    assert sum(b.get("lifetime") == "sequence" for b in step.buffers.values()) == 72


@pytest.mark.parametrize("publisher", [False, True], ids=["fixture", "checkpoint"])
@pytest.mark.parametrize("cached", [False, True], ids=["prefill", "cached"])
def test_instella_generated(tmp_path, publisher, cached):
    if publisher:
        if not os.getenv("CK_INSTELLA_Q8_GGUF"):
            pytest.skip("provide the pinned Instella-3B-Q8.gguf")
        path = Path(os.environ["CK_INSTELLA_Q8_GGUF"])
        with path.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == (
                "6ebf2fd91258182c978ab1f2f1470926e816f267ce602bc8e7e2236d6f0888a1")
        ids, heads, layers = [101, 1055], 32, 36
        graph, config, weights = load_q8(path, 1 if cached else len(ids), capacity=len(ids) if cached else None)
    else:
        ids, heads, layers = [13, 7, 15], 4, 2
        graph, config = decoder(1 if cached else len(ids), capacity=len(ids) if cached else None,
                                width=64, heads=heads, inner=96, layers=layers, vocab=23)
        weights = {}
        rng = np.random.default_rng(510)
        for key, (shape, dtype) in graph.weights.items():
            if dtype == "F32":
                weights[key] = rng.uniform(.8, 1.2, shape).astype(np.float32)
            else:
                raw = rng.integers(0, 256, (np.prod(shape)//32, 34), dtype=np.uint8)
                raw[:, :2] = np.array([.001], dtype="<f2").view(np.uint8)
                weights[key] = raw.ravel()
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph.circuit, weights, graph.weights, source_config=config,
        provider_warnings="report", c_standard="gnu11")
    if cached:
        logits = []
        for position, token in enumerate(ids):
            view("ids", np.int32)[0] = token
            assert run(arena, len(arena), position) == 0
            logits.append(view("logits")[0].copy())
        logits = np.stack(logits)
        assert run(arena, len(arena), len(ids)) != 0
        view("ids", np.int32)[0] = ids[0]
        assert run(arena, len(arena), 0) == 0
        np.testing.assert_array_equal(view("logits")[0], logits[0])
    else:
        view("ids", np.int32)[:] = ids
        assert run(arena, len(arena)) == 0
        logits = view("logits")
    expected = reference(ids, weights, heads, layers)
    print("logits", logits.size, "arena", len(arena), "top", logits.argmax(1), expected.argmax(1),
          "max error", np.max(abs(logits - expected)))
    np.testing.assert_array_equal(logits.argmax(1), expected.argmax(1))
    np.testing.assert_allclose(logits, expected, atol=5e-4, rtol=0)
    view("ids", np.int32)[0] = config["vocab_size"]
    assert run(arena, len(arena), *([0] if cached else [])) != 0
