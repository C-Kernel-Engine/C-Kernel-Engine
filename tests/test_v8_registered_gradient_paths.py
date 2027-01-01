"""Exercise registered VJPs through a shared circuit and independent autograd."""
import unittest

import numpy as np

from tests.test_v8_circuit_training_lowering import (
    backend, broadcast_fixture, certify_training, lower_circuit_training, training_registry,
)
from version.v8.training.bf16_projection import use_bf16_projection


def gradient_fixture():
    graph, weights, args = broadcast_fixture()
    ops = graph["block_types"]["component"]["body"]["ops"]
    weights.pop("offsets")
    args["bindings"].pop("row_shift")
    weights.update(bias=np.array([.1, -.2, .3, -.4], dtype="f"),
                   gamma=np.ones(4, dtype="f"), beta=np.zeros(4, dtype="f"),
                   shift=np.linspace(-.3, .2, 16, dtype="f").reshape(4, 4))
    for name, size in (("left_ids", 4), ("right_ids", 4), ("span", 2)):
        args["inputs"][name] = dict(shape=[size], dtype="i32")
        args["bindings"][name] = "input." + name
    ops[1]["kernel"] = "linear_rows_checked_f32"
    ops[1]["weight_refs"]["bias"] = "bias"
    ops[1]["params"]["call_constants"]["linear_bias_elements"] = 4
    ops[-2]["kernel"] = "linear_rows_checked_no_bias_lanes8_f32"
    buffers = graph["activation_buffers"]
    buffers.update(norm=dict(shape=[4, 4]), last=dict(shape=[1, 4]), joined=dict(shape=[4, 4]))

    def node(name, kernel, inputs, constants, weights=None, **params):
        return dict(id=name, kernel=kernel, graph_slots=dict(inputs=inputs, outputs=dict(output=name)),
                    weight_refs=weights or {}, params=dict(call_constants=constants, **params))

    ops[2:3] = [
        node("norm", "layernorm_rows_checked_param_epsilon_f32", dict(input="up"),
             dict(norm_input_elements=16, norm_input_stride=4, norm_gamma_elements=4,
                  norm_beta_elements=4, norm_output_elements=16, norm_output_stride=4,
                  norm_scratch_elements=16, norm_rows=4, norm_channels=4),
             dict(gamma="gamma", beta="beta"), epsilon=.03),
        node("last", "last_valid_row_checked_f32", dict(input="norm", span="span"),
             dict(input_elements=16, input_stride=4, token_capacity=4, valid_tokens=4,
                  channels=4, span_elements=2, output_elements=4)),
        node("joined", "indexed_sum_rows_checked_f32",
             dict(left="norm", right="last", left_indices="left_ids", right_indices="right_ids"),
             dict(left_elements=16, left_stride=4, left_rows=4, right_elements=4, right_stride=4,
                  right_rows=1, left_index_elements=4, right_index_elements=4, output_elements=16,
                  output_stride=4, rows=4, channels=4)),
        node("shifted", "add_weight_vector_checked_f32", dict(left="joined"),
             dict(left_elements=16, right_elements=16, output_elements=16, elements=16),
             dict(right="shift")),
    ]
    return graph, weights, args


class RegisteredGradientPaths(unittest.TestCase):
    def test_connected_projections_and_gathers(self):
        import torch
        import torch.nn.functional as F

        registry = training_registry()
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                graph, weights, args = gradient_fixture()
                ir = lower_circuit_training(graph, weights, **args)
                if mixed:
                    ir = use_bf16_projection(ir, 1)
                lowered = backend.backward.synthesize_ir2_backward(
                    ir, registry, backend.BINDINGS, backend.RULES, strict=True,
                    allow_partial=False, checkpoint_policy="none")

                def operand(x):
                    if mixed:
                        return x.detach().bfloat16().float() + (x - x.detach())
                    return x

                def forward(p):
                    y = operand(p["features"]) @ operand(p["up"]).T + p["bias"]
                    norm = F.layer_norm(y, (4,), p["gamma"], p["beta"], .03)
                    # A repeated gather and the final valid row both contribute to row 3.
                    joined = norm[[3, 1, 3, 0]] + norm[3:4]
                    return F.gelu(joined + p["shift"]) @ p["bridge"].T @ p["score"].T

                # Integer arrays in name order: counts, ids, labels, left_ids, right_ids, span.
                certify_training(
                    self, lowered, registry, weights, set(weights) - args["frozen"], forward,
                    integer_inputs=[2, 2, 0, 1, 2, 3, 0, 1, 3, 1, 3, 0, 0, 0, 0, 0, 3, 4],
                    loss_function=lambda z: F.cross_entropy(z.reshape(2, 2), torch.arange(2)),
                    extra_sources=("src/kernels/linear_rows_checked.c",),
                    finite_difference=not mixed, match_step_inputs=True, check_evaluation=True,
                    checked_runtime=True, verify_build=True, fresh_process=True,
                    precision_label="BF16 projection" if mixed else "FP32")
