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


@pytest.fixture(scope="module")
def released_heads():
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
    namespace = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "math": math}
    classes = [node for node in source.body
               if isinstance(node, ast.ClassDef) and node.name in ("CoreGateHead", "JointSchemaHead")]
    exec(compile(ast.Module(body=classes, type_ignores=[]), "publisher decision heads", "exec"), namespace)
    return namespace, torch.load(directory / "heads.pt", map_location="cpu", weights_only=True)


def test_released_core_gate_against_publisher(tmp_path, released_heads):
    namespace, archive = released_heads
    torch = namespace["torch"]
    tensors = archive["core_gate"]
    oracle = namespace["CoreGateHead"]().eval()
    oracle.load_state_dict(tensors, strict=True)
    weights = {name: tensor.numpy() for name, tensor in tensors.items()}

    def reference(decide, options):
        questions, candidates = torch.from_numpy(decide), torch.from_numpy(options)
        with torch.inference_mode():
            return torch.cat((oracle(questions[0], candidates[:2]), oracle(questions[1], candidates[2:]))).numpy()

    verify_scores(tmp_path, weights, 2304, 256, reference, atol=2e-5)


def put_joint_inputs(view, rows, evidence):
    options = len(rows) - 1
    view("decision_and_options")[:] = rows
    view("evidence_rows")[:] = evidence
    view("type_ids", np.int32)[:] = [0] + [1] * options
    view("query_span", np.int32)[:] = [[0, 1]]
    indices = np.arange(1, options + 1, dtype=np.int32)
    view("option_spans", np.int32)[:] = np.stack((indices, indices + 1), axis=1)
    view("owner", np.int32).fill(0)


def verify_joint_head(tmp_path, oracle, options, context, channels, width, heads, *, atol):
    from version.v8.decision.build_inkling_decision_joint_head import build_circuit, split_attention_weights

    torch = pytest.importorskip("torch")
    graph, config, schema = build_circuit(options, context, channels=channels, width=width, heads=heads)
    weights = split_attention_weights({name: value.numpy() for name, value in oracle.state_dict().items()})
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)
    rng = np.random.default_rng(957)
    rows = rng.normal(0, 1, (options + 1, channels)).astype(np.float32)
    evidence = rng.normal(0, 1, (context, channels)).astype(np.float32)
    evidence[0] *= np.float32(1e-5)
    put_joint_inputs(view, rows, evidence)

    def compare(option_rows):
        with torch.inference_mode():
            expected = oracle(torch.from_numpy(rows[0]), torch.from_numpy(option_rows),
                              torch.from_numpy(evidence)).numpy()
        assert run(arena, len(arena)) == 0
        scores = view("scores").ravel().copy()
        print(f"{options} option scores max absolute error", np.max(np.abs(scores - expected)))
        np.testing.assert_allclose(scores, expected, atol=atol, rtol=0)
        return scores

    first = compare(rows[1:])
    view("decision_and_options")[1:] = rows[1:][::-1]
    reordered = compare(rows[1:][::-1].copy())
    np.testing.assert_allclose(reordered, first[::-1], atol=atol, rtol=0)
    view("query_span", np.int32)[0] = [0, options + 2]
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("scores").ravel(), reordered)
    view("query_span", np.int32)[0] = [0, 1]
    view("decision_and_options")[:] = rows
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("scores").ravel(), first)


@pytest.mark.parametrize("options,context", [(2, 4), (3, 7)])
def test_generated_joint_head_against_independent_small_reference(tmp_path, options, context):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    channels, width, heads = 11, 12, 3

    class Reference(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj_q = nn.Linear(channels, width)
            self.proj_ctx = nn.Linear(channels, width)
            self.type_emb = nn.Embedding(2, width)
            self.cross_attn = nn.MultiheadAttention(width, heads, batch_first=True)
            self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
            for name in ("norm1_q", "norm1_kv", "norm2", "norm3", "norm_out"):
                setattr(self, name, nn.RMSNorm(width))
            self.ffn_up, self.ffn_down = nn.Linear(width, width * 2), nn.Linear(width * 2, width)
            self.ptr_q, self.ptr_k = nn.Linear(width, width), nn.Linear(width, width)
            self.opt_bias = nn.Linear(width, 1)

        def forward(self, question, candidates, evidence):
            stacked = torch.vstack((question, candidates))
            typed = self.type_emb(torch.tensor([0] + [1] * len(candidates)))
            x = self.proj_q(stacked) + typed
            kv = self.norm1_kv(self.proj_ctx(evidence))
            x = x + self.cross_attn(self.norm1_q(x), kv, kv)[0]
            normalized = self.norm2(x)
            x = x + self.self_attn(normalized, normalized, normalized)[0]
            x = self.norm_out(x + self.ffn_down(torch.nn.functional.silu(self.ffn_up(self.norm3(x)))))
            return self.ptr_k(x[1:]) @ self.ptr_q(x[0]) / math.sqrt(width) + self.opt_bias(x[1:]).ravel()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(173)
        oracle = Reference().eval()
    verify_joint_head(tmp_path, oracle, options, context, channels, width, heads, atol=4e-6)


@pytest.mark.parametrize("options,context", [(2, 8), (3, 17)])
def test_released_joint_head_against_publisher(tmp_path, released_heads, options, context):
    namespace, archive = released_heads
    oracle = namespace["JointSchemaHead"]().eval()
    oracle.load_state_dict(archive["joint_head"], strict=True)
    verify_joint_head(tmp_path, oracle, options, context, 2304, 512, 8, atol=3e-5)


@pytest.mark.parametrize("depth", [1, 2])
def test_generated_heads_on_released_backbone_rows(tmp_path, released_heads, depth):
    from version.v8.decision.build_inkling_decision_joint_head import (
        build_circuit as build_joint, split_attention_weights,
    )

    location = os.environ.get("CK_INKLING_DECISION_BACKBONE_CAPTURE")
    if not location:
        pytest.skip("set CK_INKLING_DECISION_BACKBONE_CAPTURE to the pinned fixed-depth oracle")
    _, archive = released_heads
    filename = Path(location) / f"loop-{depth}.npz"
    expected_sha = {
        1: "ca8b1190666dcc198749ed6eafe6fb5bd4e6241d65ac0c5220e7cfa92c17276d",
        2: "5c9a1b0bd4ab021879019a2ac989cd1cdbec6d0a8ad7e3cdc403d25d1514963b",
    }
    with filename.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected_sha[depth]
    weights = {kind: {name: tensor.numpy() for name, tensor in archive[source].items()}
               for kind, source in (("gate", "core_gate"), ("joint", "joint_head"))}
    weights["joint"] = split_attention_weights(weights["joint"])
    compiled = {}
    errors = {"gate": [], "joint": []}
    with np.load(filename, allow_pickle=False) as packet:
        for tensor in (name for name in packet.files if name.endswith(".out")):
            kind, position, _ = tensor.split(".")
            prefix = f"{kind}.{position}."
            decision, candidates = (packet[prefix + name] for name in ("in0", "in1"))
            count = len(candidates)
            evidence = packet[prefix + "in2"] if kind == "joint" else None
            context = 0 if evidence is None else len(evidence)
            key = kind, count, context
            if key not in compiled:
                graph, config, schema = build_circuit(1, count) if kind == "gate" else build_joint(count, context)
                folder = tmp_path / f"{kind}-{count}-{context}"
                folder.mkdir()
                compiled[key] = compile_checked_weight_graph(
                    folder, graph, weights[kind], schema, source_config=config,
                )
            run, arena, view, _ = compiled[key]
            view("owner", np.int32).fill(0)
            if kind == "gate":
                view("decide")[0] = decision
                view("option")[:] = candidates
            else:
                put_joint_inputs(view, np.vstack((decision, candidates)), evidence)
            assert run(arena, len(arena)) == 0
            actual, expected = view("scores").ravel(), packet[tensor].ravel()
            errors[kind].append(float(np.abs(actual - expected).max()))
            np.testing.assert_allclose(actual, expected, atol=2e-5 if kind == "gate" else 3e-5, rtol=0)
            assert actual.argmax() == expected.argmax()
    assert len(errors["gate"]) == 2 * depth
    assert len(errors["joint"]) == 2
    print(f"depth {depth} max gate error={max(errors['gate']):.9g}, joint error={max(errors['joint']):.9g}")
