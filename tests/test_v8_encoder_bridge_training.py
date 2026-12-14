"""Generated gradients from a decoder loss through a trainable memory bridge.

Synthetic feature rows enter a noncausal attention encoder. A separate
decoder query bank attends to its projected memory. The patch case uses fixed preprocessing outside the graph.
"""
import json
from copy import deepcopy
import unittest

import numpy as np

from tests.test_v8_circuit_training_lowering import ROOT, fixture
from tests.v8_training_test_helpers import certify_training
from version.v8.scripts.lower_circuit_training_v8 import lower_circuit_training, training_registry
from version.v8.scripts.lower_ir2_backward_v8 import synthesize_ir2_backward


def encoder_bridge(features):
    graph, weights, args = fixture()
    lookup, up, bridge, score = graph["block_types"]["component"]["body"]["ops"]
    rng = np.random.default_rng(132)
    weights["features"] = features
    rows = len(features)
    weights["up"] += np.eye(4, dtype="f")
    weights["bridge"] += np.eye(4, dtype="f")
    weights["queries"] = np.eye(4, dtype="f")[::-1].copy()
    args["frozen"] = {"features", "queries"}
    args["inputs"]["query_ids"] = dict(shape=[4], dtype="i32")
    args["bindings"]["query_ids"] = "input.query_ids"
    query_lookup = deepcopy(lookup)
    query_lookup.update(id="query_lookup", weight_refs=dict(table="queries"),
                        graph_slots=dict(inputs=dict(ids="query_ids"), outputs=dict(output="decoder")))
    buffers = graph["activation_buffers"]
    buffers["decoder"] = dict(shape=[4, 4])

    args["inputs"]["ids"]["shape"] = [rows]
    lookup["params"]["call_constants"].update(tokens=rows, vocabulary=rows)
    for name in ("embedded", "up", "bridge"):
        buffers[name]["shape"] = [rows, 4]

    def resize(op, count):
        op["params"]["call_constants"].update(
            linear_rows=count, linear_input_elements=count*4, linear_output_elements=count*4)

    resize(up, rows)
    resize(bridge, rows)

    def project(name, source):
        op = deepcopy(up)
        op.update(id=name, weight_refs=dict(weight=name),
                  graph_slots=dict(inputs=dict(input=source), outputs=dict(output=name)))
        count = buffers[source]["shape"][0]
        resize(op, count)
        buffers[name] = dict(shape=[count, 4])
        weights[name] = (np.eye(4) + rng.normal(0, .2, (4, 4))).astype("f")
        return op

    def attention(name, q, k, v):
        queries = buffers[q]["shape"][0]
        buffers[name] = dict(shape=[queries, 4])
        return dict(id=name, kernel="attention_cross_token_major_checked_f32",
                    graph_slots=dict(inputs=dict(query=q, key=k, value=v), outputs=dict(output=name)),
                    params=dict(call_constants=dict(query_tokens=queries, memory_tokens=rows, heads=2,
                        head_dim=2, query_elements=queries*4, key_elements=rows*4, value_elements=rows*4,
                        output_elements=queries*4, scratch_elements=queries*4+rows)))

    bridge["graph_slots"]["inputs"]["input"] = "encoder"
    score["graph_slots"]["inputs"]["input"] = "decoded"
    sections = {
        "encoder": [lookup, up, project("eq", "up"), project("ek", "up"), project("ev", "up"),
                    attention("encoder", "eq", "ek", "ev")],
        "bridge": [bridge],
        "decoder": [query_lookup, project("q", "decoder"), project("k", "bridge"),
                    project("v", "bridge"), attention("decoded", "q", "k", "v"), score],
    }
    graph["sequence"] = list(sections)
    graph["block_types"] = {k: dict(body=dict(ops=ops)) for k, ops in sections.items()}
    return graph, weights, args


class EncoderBridgeTraining(unittest.TestCase):
    def test_decoder_loss_reaches_encoder(self):
        self.certify(np.eye(4, dtype="f"))

    def test_six_patches_four_queries(self):
        # Fixed patch extraction precedes the first trainable projection.
        image = np.random.default_rng(97).random((4, 6), dtype=np.float32)
        patches = image.reshape(2, 2, 3, 2).transpose(0, 2, 1, 3).reshape(6, 4)
        # Normalize pixel values from [0, 1] to [-1, 1] before projection.
        self.certify(2 * patches - 1)

    def certify(self, features):
        try:
            import torch
        except ImportError as exc:
            self.skipTest(str(exc))
        graph, weights, args = encoder_bridge(features)
        ir = lower_circuit_training(graph, weights, **args)
        registry = training_registry()
        lowered = synthesize_ir2_backward(
            ir, registry, json.loads((ROOT / "version/v8/training/kernel_bindings.json").read_text()),
            json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text()),
            strict=True, allow_partial=False, checkpoint_policy="none")
        self.assertEqual(sum(o["kernel_id"] == "attention_cross_backward_checked_f32"
                             for o in lowered["backward"]), 2)

        def oracle(p):
            def attend(query, memory, prefix):
                q, k, v = [(x @ p[prefix+n].T).reshape(len(x), 2, 2).transpose(0, 1)
                           for n, x in zip("qkv", [query, memory, memory])]
                # Use an independent high-precision SDPA oracle for the checked
                # kernel's double reductions. Keep the projection and optimizer
                # boundaries in the original dtype, including FP64 grad checks.
                y = torch.nn.functional.scaled_dot_product_attention(
                    q.double(), k.double(), v.double()
                ).to(q.dtype)
                # Cross-check the same inputs against PyTorch's native SDPA
                # without accumulating backend-specific rounding over 40 steps.
                with torch.no_grad():
                    torch.testing.assert_close(
                        y, torch.nn.functional.scaled_dot_product_attention(q, k, v)
                    )
                return y.transpose(0, 1).reshape(len(query), 4)
            x = p["features"] @ p["up"].T
            memory = attend(x, x, "e") @ p["bridge"].T
            return attend(p["queries"], memory, "") @ p["score"].T

        def assert_gradients(step, p):
            if step == 0:
                for name in ("up", "ev", "bridge", "k", "v", "score"):
                    self.assertGreater(p[name].grad.abs().max().item(), 1e-8, name)

        certify_training(self, lowered, registry, weights, set(weights)-args["frozen"], oracle,
                         integer_inputs=[2, 2, *range(len(features)), 0, 1, 0, 1, 2, 3],
                         loss_function=lambda x: torch.nn.functional.cross_entropy(
                             x.reshape(2, 2), torch.arange(2)),
                         gradient_check=assert_gradients, check_evaluation=True, learning_rate=.01,
                         fresh_process=True, extra_sources=("src/kernels/linear_rows_checked.c",))
