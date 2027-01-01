"""Shared circuit adapter, non-Clef graph, native gradients and AdamW."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
import numpy as np
from version.v8.scripts.lower_circuit_training_v8 import (
    lower_circuit_training,
    training_registry,
)
from version.v8.decision.build_clef_training_ir import build_training_ir
from tests import test_v8_selective_training as backend
from tests.v8_training_test_helpers import certify_training

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    rng = np.random.default_rng(96)
    weights = {
        n: rng.normal(0, 0.3, (4, 4)).astype("f4")
        for n in ("features", "up", "bridge", "score")
    }
    weights["score"] = weights["score"][:1].copy()
    buffers = {n: dict(shape=[4, 4]) for n in ("embedded", "up", "bridge", "score")}
    buffers["score"]["shape"] = [4, 1]
    ops = [
        dict(
            id="lookup",
            kernel="audio_text_embedding_token_major_f32",
            params=dict(call_constants=dict(tokens=4, vocabulary=4, channels=4)),
            graph_slots=dict(inputs=dict(ids="ids"), outputs=dict(output="embedded")),
            weight_refs=dict(table="features"),
        )
    ]
    prev = "embedded"
    for name in ("up", "bridge", "score"):
        oc = 1 if name == "score" else 4
        ops.append(
            dict(
                id=name,
                kernel="linear_rows_checked_no_bias_f32",
                params=dict(
                    call_constants=dict(
                        linear_rows=4,
                        linear_input_channels=4,
                        linear_output_channels=oc,
                        linear_input_elements=16,
                        linear_input_stride=4,
                        linear_weight_elements=4 * oc,
                        linear_weight_stride=4,
                        linear_output_elements=4 * oc,
                        linear_output_stride=oc,
                    )
                ),
                graph_slots=dict(inputs=dict(input=prev), outputs=dict(output=name)),
                weight_refs=dict(weight=name),
            )
        )
        prev = name
    graph = dict(
        sequence=["component"],
        block_types=dict(component=dict(body=dict(ops=ops))),
        activation_buffers=buffers,
    )
    inputs = dict(
        ids=dict(shape=[4], dtype="i32"),
        counts=dict(shape=[2], dtype="i32"),
        labels=dict(shape=[2], dtype="i32"),
    )
    loss = dict(
        kernel_id="grouped_cross_entropy_checked_f32",
        inputs=dict(logits="act.score", counts="input.counts", targets="input.labels"),
        params=dict(
            call_constants=dict(
                logits_elements=4,
                count_elements=2,
                target_elements=2,
                gradient_elements=4,
                loss_elements=1,
                scratch_elements=5,
                groups=2,
                options=4,
            )
        ),
        scratch=dict(scratch=5),
    )
    args = dict(
        inputs=inputs,
        bindings={n: "input." + n for n in inputs},
        frozen={"features", "bridge"},
        config=dict(
            hidden_size=4,
            intermediate_size=4,
            num_heads=1,
            num_kv_heads=1,
            head_dim=4,
            vocab_size=4,
            train_tokens=4,
            train_batch_policy="fixed",
        ),
        loss=loss,
    )
    return graph, weights, args


def broadcast_fixture():
    graph, weights, args = fixture()
    weights["offsets"] = np.array([[0.2, -0.1, 0.3, -0.2]], dtype="f4")
    args["bindings"]["row_shift"] = "weight.offsets"
    graph["activation_buffers"].update(
        shifted=dict(shape=[4, 4]), nonlinear=dict(shape=[4, 4])
    )
    operations = graph["block_types"]["component"]["body"]["ops"]
    operations[2]["graph_slots"]["inputs"]["input"] = "nonlinear"
    operations[2:2] = [
        dict(
            id="unrelated_row_adjustment",
            kernel="broadcast_add_rows_checked_f32",
            graph_slots=dict(
                inputs=dict(left="up", right="row_shift"),
                outputs=dict(output="shifted"),
            ),
            params=dict(call_constants={}),
        ),
        dict(
            id="nonlinear_shift",
            kernel="gelu_rows_erf_checked_f32",
            graph_slots=dict(
                inputs=dict(input="shifted"), outputs=dict(output="nonlinear")
            ),
            params=dict(
                call_constants=dict(
                    gelu_input_elements=16,
                    gelu_input_stride=4,
                    gelu_output_elements=16,
                    gelu_output_stride=4,
                    gelu_scratch_elements=16,
                    gelu_rows=4,
                    gelu_channels=4,
                )
            ),
        ),
    ]
    return graph, weights, args


def residual_fixture():
    graph, weights, args = fixture()
    ops = graph["block_types"]["component"]["body"]["ops"]
    graph["activation_buffers"]["combined"] = dict(shape=[4, 4])
    ops[-1]["graph_slots"]["inputs"]["input"] = "combined"
    ops.insert(-1, dict(
        id="combine", kernel="add_rows_checked_f32",
        graph_slots=dict(inputs=dict(left="up", right="bridge"), outputs=dict(output="combined")),
        params=dict(call_constants=dict(left_elements=16, right_elements=16,
                                        output_elements=16, elements=16))))
    return graph, weights, args


class CircuitTrainingTests(unittest.TestCase):
    def test_bf16_shared_bias_reduction(self):
        import torch

        graph, weights, args = broadcast_fixture()
        item = graph["block_types"]["component"]["body"]["ops"][2]
        item.update(kernel="broadcast_add_rows_bf16_checked",
                    graph_slots=dict(inputs=dict(input="up", bias="row_shift"), outputs=dict(out="shifted")),
                    params=dict(call_constants=dict(elements=16, bias_elements=4)))
        registry = training_registry()
        rules = json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text())
        ir = lower_circuit_training(graph, weights, **args)
        lowered = backend.backward.synthesize_ir2_backward(
            ir, registry, backend.BINDINGS, rules, strict=True, allow_partial=False, checkpoint_policy="none")

        def rounded(x):
            return x.detach().bfloat16().float() + (x - x.detach())

        def forward(p):
            x = rounded(p["features"] @ p["up"].T)
            y = torch.nn.functional.gelu(rounded(x + rounded(p["offsets"])))
            return y @ p["bridge"].T @ p["score"].T

        certify_training(
            self, lowered, registry, weights, {"up", "score", "offsets"}, forward,
            integer_inputs=np.array([2, 2, 0, 1, 2, 3, 0, 1], dtype="i4"),
            loss_function=lambda z: torch.nn.functional.cross_entropy(z.reshape(2, 2), torch.arange(2)),
            extra_sources=("src/kernels/linear_rows_checked.c",),
            finite_difference=False, match_step_inputs=True, check_evaluation=True, checked_runtime=True,
            fresh_process=True, verify_build=True, precision_label="BF16 broadcast / FP32 bias gradient reduction")
        item["params"]["call_constants"]["bias_elements"] = 3
        with self.assertRaisesRegex(ValueError, "BF16 broadcast spans"):
            lower_circuit_training(graph, weights, **args)

    def test_checked_bf16_weight_training(self):
        import torch

        registry = training_registry()
        rules = json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text())

        def rounded(x):
            return x.detach().bfloat16().float() + (x - x.detach())

        for biased in (False, True):
            with self.subTest(bias=biased):
                graph, weights, args = fixture()
                ops = graph["block_types"]["component"]["body"]["ops"]
                for item in ops[1:]:
                    n = weights[item["id"]].shape[0]
                    c = dict(rows=4, input_width=4, output_width=n, input_elements=16,
                             weight_elements=4*n, output_elements=4*n, staged_elements=4*n)
                    item["kernel"] = "linear_rows_bf16_checked"
                    if biased and item["id"] == "up":
                        item["kernel"] = "linear_rows_bias_bf16_checked"
                        weights["bias"] = np.array([.1, -.2, .3, -.4], dtype="f")
                        item["weight_refs"]["bias"] = "bias"
                        c["bias_elements"] = n
                    item["params"] = dict(call_constants=c)

                if biased:
                    # A uniform shift cancels from grouped softmax. Make dBias
                    # observable before comparing the reduction and AdamW update.
                    graph["activation_buffers"]["activated"] = dict(shape=[4, 4])
                    ops[2]["graph_slots"]["inputs"]["input"] = "activated"
                    ops.insert(2, dict(id="gate", kernel="silu_bf16_checked",
                                       params=dict(call_constants=dict(elements=16)),
                                       graph_slots=dict(inputs=dict(input="up"), outputs=dict(out="activated"))))
                ir = lower_circuit_training(graph, weights, **args)
                for item in ir["ops"][1:]:
                    if item["op"] == "gate":
                        continue
                    self.assertEqual(item["save_for_backward"]["saved_weight"]["dtype"], "bf16")
                lowered = backend.backward.synthesize_ir2_backward(
                    ir, registry, backend.BINDINGS, rules, strict=True,
                    allow_partial=False, checkpoint_policy="none")
                self.assertNotIn("grad.weight.bridge", lowered["tensors"])
                self.assertEqual(lowered["tensors"]["grad.weight.up"]["dtype"], "fp32")

                def forward(p):
                    x = p["features"]
                    for layer in ("up", "bridge", "score"):
                        result = rounded(x).double() @ rounded(p[layer]).double().T
                        if layer == "up" and biased:
                            result = result + rounded(p["bias"]).double()
                        x = rounded(result.float())
                        if layer == "up" and biased:
                            x = rounded(torch.nn.functional.silu(x))
                    return x

                certify_training(
                    self, lowered, registry, weights, {"up", "score"} | ({"bias"} if biased else set()),
                    forward, integer_inputs=np.array([2, 2, 0, 1, 2, 3, 0, 1], dtype="i4"),
                    loss_function=lambda z: torch.nn.functional.cross_entropy(z.reshape(2, 2), torch.arange(2)),
                    finite_difference=False, match_step_inputs=True, check_evaluation=True,
                    checked_runtime=True, fresh_process=True, verify_build=True,
                    precision_label="Checked BF16 weights / FP32 masters")
                ops[1]["params"]["call_constants"]["weight_elements"] -= 1
                with self.assertRaisesRegex(ValueError, "BF16 projection geometry"):
                    lower_circuit_training(graph, weights, **args)

    def test_bf16_inference_pointwise_training(self):
        import ctypes
        import torch
        from torch.nn import functional as F

        registry = training_registry()
        rules = json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text())

        # Exercise the host-preloaded engine as well as the fresh resume
        # process. Compiling a second strict-parity owner used to split them.
        engine = ROOT / "build/libckernel_engine.so"
        if not engine.is_file():
            self.skipTest("native engine required")
        self.preloaded_engine = ctypes.CDLL(str(engine))

        def rounded(x):
            return x.detach().bfloat16().float() + (x - x.detach())

        ops = {
            "relu2": lambda x, b: x.relu().square(),
            "silu": lambda x, b: F.silu(x),
            "add": lambda x, b: x + b,
            "mul": lambda x, b: x * b,
            "sigmoid_mul": lambda x, b: rounded(x.sigmoid()) * b,
            "swiglu": lambda x, b: rounded(F.silu(x)) * b,
            "geglu_tanh": lambda x, b: rounded(F.gelu(x, approximate="tanh")) * b,
        }
        for name, fn in ops.items():
            with self.subTest(name=name):
                graph, weights, args = broadcast_fixture()
                item = graph["block_types"]["component"]["body"]["ops"][3]
                item["kernel"] = name + "_bf16_checked"
                ports = rules["bf16_training_rewrites"][item["kernel"]]["ports"]
                item["graph_slots"] = dict(inputs=dict(zip(ports, ["shifted", "up"])),
                                           outputs=dict(out="nonlinear"))
                item["params"] = dict(call_constants=dict(elements=16))
                if name == "add":
                    # A shared additive shift through linear layers cancels in
                    # grouped softmax. Put it before SiLU to keep d_offsets observable.
                    graph["activation_buffers"]["pre_silu"] = dict(shape=[4, 4])
                    item["graph_slots"]["outputs"]["out"] = "pre_silu"
                    graph["block_types"]["component"]["body"]["ops"].insert(4, dict(
                        id="post_add_silu", kernel="silu_bf16_checked",
                        graph_slots=dict(inputs=dict(input="pre_silu"), outputs=dict(out="nonlinear")),
                        params=dict(call_constants=dict(elements=16))))
                ir = lower_circuit_training(graph, weights, **args)
                lowered = backend.backward.synthesize_ir2_backward(
                    ir, registry, backend.BINDINGS, rules, strict=True,
                    allow_partial=False, checkpoint_policy="none")

                def forward(p):
                    up = p["features"] @ p["up"].T
                    y = fn(rounded(up + p["offsets"]), rounded(up))
                    if name == "add":
                        y = F.silu(rounded(y))
                    return rounded(y) @ p["bridge"].T @ p["score"].T

                certify_training(
                    self, lowered, registry, weights, {"up", "score", "offsets"}, forward,
                    integer_inputs=np.array([2, 2, 0, 1, 2, 3, 0, 1], dtype="i4"),
                    loss_function=lambda z: F.cross_entropy(z.reshape(2, 2), torch.arange(2)),
                    finite_difference=False, match_step_inputs=True,
                    precision_label="BF16 inference arithmetic / matched FP32 masters",
                    extra_sources=("src/kernels/linear_rows_checked.c",),
                    check_evaluation=True, checked_runtime=True, fresh_process=True, verify_build=True,
                )

    def test_pointwise_training_rejects_partial_geometry_and_unused_precision(self):
        graph, weights, args = broadcast_fixture()
        with self.assertRaisesRegex(ValueError, "unsupported BF16"):
            lower_circuit_training(graph, weights, **args, bf16_saved_activations=["unknown"])
        item = graph["block_types"]["component"]["body"]["ops"][3]
        item["kernel"] = "gelu_rows_tanh_checked_f32"
        for key, value in [("gelu_rows", True), ("gelu_input_stride", 8), ("gelu_output_elements", 15)]:
            bad = deepcopy(graph)
            bad["block_types"]["component"]["body"]["ops"][3]["params"]["call_constants"][key] = value
            with self.assertRaisesRegex(ValueError, "contiguous span"):
                lower_circuit_training(bad, weights, **args)

    def test_generated_expert_training(self):
        import torch
        from torch.nn import functional as F

        for kind in ("relu2", "swiglu"):
            with self.subTest(expert=kind):
                graph, weights, args = fixture()
                ops = graph["block_types"]["component"]["body"]["ops"]
                rng = np.random.default_rng(589)
                weights["features"] *= 2.5
                route = deepcopy(ops[1])
                route["id"] = "route"
                route["weight_refs"]["weight"] = "route"
                route["graph_slots"]["outputs"]["output"] = "route"
                route["params"]["call_constants"].update(
                    linear_output_channels=2, linear_weight_elements=8,
                    linear_output_elements=8, linear_output_stride=2)
                graph["activation_buffers"].update(
                    route=dict(shape=[4, 2]), routed=dict(shape=[4, 4]),
                    combined=dict(shape=[4, 4]), squared=dict(shape=[4, 4]))
                args["inputs"]["slots"] = dict(shape=[4, 2], dtype="i32")
                args["bindings"]["slots"] = "input.slots"
                weights["route"] = rng.normal(0, .5, (2, 4)).astype("f4")
                expert = {}
                shared = {}
                for key, dims in (("up", (5, 4)), ("down", (4, 5)), ("gate", (5, 4))):
                    shared["shared_" + key] = "shared_" + key
                    weights["shared_" + key] = rng.normal(0, .35, dims).astype("f4")
                    if key != "gate" or kind == "swiglu":
                        expert["expert_" + key] = "expert_" + key
                        weights["expert_" + key] = rng.normal(0, .4, (3, *dims)).astype("f4")
                dims = dict(rows=4, hidden_dim=4, intermediate_dim=5)
                ops[2]["graph_slots"]["inputs"]["input"] = "squared"
                ops[2:2] = [
                    route,
                    dict(id="experts", kernel=f"moe_{kind}_expert_forward_f32",
                         params=dict(call_constants=dict(dims, n_experts=3, top_k=2)),
                         graph_slots=dict(inputs=dict(hidden="up", indices="slots",
                                                       routing_weights="route"),
                                          outputs=dict(output="routed")), weight_refs=expert),
                    dict(id="shared", kernel="moe_swiglu_shared_forward_f32",
                         params=dict(call_constants=dims), weight_refs=shared,
                         graph_slots=dict(inputs=dict(hidden="up", routed="routed"),
                                          outputs=dict(output="combined"))),
                    dict(id="square", kernel="relu2_forward",
                         params=dict(call_constants=dict(n=16)),
                         graph_slots=dict(inputs=dict(x="combined"), outputs=dict(out="squared"))),
                ]
                slots = [[1, 1], [0, 2], [1, 0], [2, 1]]
                ir = lower_circuit_training(graph, weights, **args)
                lowered = backend.lower(ir)
                # The continuous coefficients learn even when expert IDs repeat.
                self.assertIn("grad.weight.route", lowered["tensors"])
                self.assertNotIn("grad.input.slots", lowered["tensors"])
                self.assertNotIn("grad.weight.features", lowered["tensors"])
                # A transpose has identical capacity but the wrong expert layout.
                bad = deepcopy(lowered)
                bad["tensors"]["weight.expert_up"]["shape"] = [3, 4, 5]
                manifest = {"config": bad["config"]}
                layout = backend.planner.build_layout(bad, manifest, 64, strict=True)
                with self.assertRaisesRegex(ValueError, "exact tensor shape"):
                    backend.codegen.generate_c(bad, training_registry(), manifest=manifest, layout=layout)
                malformed = deepcopy(args)
                malformed["inputs"]["slots"]["dtype"] = "fp32"
                with self.assertRaisesRegex(ValueError, "integer routing metadata"):
                    lower_circuit_training(graph, weights, **malformed)
                ids = {op["kernel_id"] for op in lowered["backward"]}
                self.assertTrue({"relu2_backward_f32", f"moe_{kind}_expert_backward_f32",
                                 "moe_swiglu_shared_backward_f32"} <= ids)

                def forward(p):
                    x = p["features"] @ p["up"].T
                    scores = p["features"] @ p["route"].T
                    outputs = []
                    for r, indices in enumerate(slots):
                        total = 0
                        for slot, e in enumerate(indices):
                            h = p["expert_up"][e] @ x[r]
                            if kind == "relu2":
                                h = h.relu().square()
                            else:
                                h = F.silu(p["expert_gate"][e] @ x[r]) * h
                            total = total + scores[r, slot] * (p["expert_down"][e] @ h)
                        outputs.append(total)
                    z = F.silu(x @ p["shared_gate"].T) * (x @ p["shared_up"].T)
                    y = (torch.stack(outputs) + z @ p["shared_down"].T).relu().square()
                    return y @ p["bridge"].T @ p["score"].T

                certify_training(
                    self, lowered, training_registry(), weights, set(weights) - args["frozen"],
                    forward, integer_inputs=np.array([2, 2, 0, 1, 2, 3, 0, 1,
                                                      *np.ravel(slots)], dtype="i4"),
                    loss_function=lambda z: F.cross_entropy(z.reshape(2, 2), torch.arange(2)),
                    checked_runtime=True, check_evaluation=True, fresh_process=True,
                    extra_sources=("src/kernels/linear_rows_checked.c",),
                )

    def test_generated_pointwise_training(self):
        import torch
        from torch.nn import functional as F

        registry = training_registry()
        rules = json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text())
        sizes = dict(input_elements=16, output_elements=16)
        cases = [
            ("relu2_rows_checked_f32", dict(sizes, rows=4, width=4), lambda x: x.relu().square()),
            ("silu_flat_f32_checked", dict(sizes, n=16), F.silu),
            ("tanh_strided_f32_checked", dict(tanh_input_elements=16, tanh_input_stride=4,
                 tanh_output_elements=16, tanh_output_stride=4, tanh_rows=4, tanh_columns=4), torch.tanh),
            ("gelu_rows_tanh_checked_f32", None, lambda x: F.gelu(x, approximate="tanh")),
            ("gelu_rows_erf_checked_f32", None, F.gelu),
        ]
        for kernel, constants, fn in cases:
            for mode in ("fp32", "saved", "projections"):
                mixed = mode != "fp32"
                projections = mode == "projections"
                with self.subTest(kernel=kernel, mode=mode):
                    graph, weights, args = broadcast_fixture()
                    item = graph["block_types"]["component"]["body"]["ops"][3]
                    item["kernel"] = kernel
                    if constants:
                        item["params"]["call_constants"] = constants
                    ir = lower_circuit_training(graph, weights, **args,
                        bf16_saved_activations=[item["id"]] if mixed else [])
                    if projections:
                        from version.v8.training.bf16_projection import use_bf16_projection
                        for op in ir["ops"]:
                            if op["op"] in {"up", "bridge", "score"}:
                                ir = use_bf16_projection(ir, op["op_id"])
                        self.assertEqual(sum(op["kernel_id"] == "projection_bf16_train_forward"
                                             for op in ir["ops"]), 3)
                    lowered = backend.backward.synthesize_ir2_backward(
                        ir, registry, backend.BINDINGS, rules, strict=True,
                        allow_partial=False, checkpoint_policy="none")
                    if mixed:
                        self.assertEqual(lowered["tensors"]["aux.activation.nonlinear_shift"]["dtype"], "bf16")
                        self.assertTrue(any(op["kernel_id"] == "activation_train_bf16_backward"
                                            for op in lowered["backward"]))

                    def operand(x):
                        if not mixed:
                            return x
                        rounded = x.bfloat16().float()
                        return rounded.detach() + (x - x.detach())

                    def forward(p):
                        def project(x, w):
                            return operand(x) @ operand(w).T if projections else x @ w.T

                        x = project(p["features"], p["up"]) + p["offsets"]
                        activated = fn(operand(x).double()).to(x.dtype)
                        return project(project(activated, p["bridge"]), p["score"])

                    certify_training(
                        self, lowered, registry, weights, {"up", "score", "offsets"}, forward,
                        integer_inputs=np.array([2, 2, 0, 1, 2, 3, 0, 1], dtype="i4"),
                        loss_function=lambda z: F.cross_entropy(z.reshape(2, 2), torch.arange(2)),
                        finite_difference=not mixed, match_step_inputs=projections,
                        precision_label={"fp32": "FP32", "saved": "BF16 saved input",
                                         "projections": "BF16 projections and activation / matched masters"}[mode],
                        extra_sources=("src/kernels/linear_rows_checked.c",),
                        check_evaluation=True, checked_runtime=True, fresh_process=True,
                    )

    def test_provider_prefix_does_not_establish_training_support(self):
        graph, weights, args = fixture()
        for block in graph["block_types"].values():
            for op in block.get("body", {}).get("ops", []):
                if op["kernel"] == "linear_rows_checked_no_bias_f32":
                    op["kernel"] = "linear_rows_checked_unregistered_variant"
        with self.assertRaisesRegex(ValueError, "provider"):
            lower_circuit_training(graph, weights, **args)

    def test_direct_binding_rejects_undeclared_output_port(self):
        graph, weights, args = fixture()
        for block in graph["block_types"].values():
            for op in block.get("body", {}).get("ops", []):
                if op["kernel"] == "linear_rows_checked_no_bias_f32":
                    outputs = op["graph_slots"]["outputs"]
                    outputs["unexpected"] = outputs.pop("output")
        with self.assertRaisesRegex(ValueError, "output ports"):
            lower_circuit_training(graph, weights, **args)

    def test_containers_do_not_change_forward_or_backward_ir(self):
        graph, weights, args = fixture()
        block = graph["block_types"]["component"]
        ops = block["body"]["ops"]
        registry = training_registry()
        rules = json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text())

        def lower():
            forward = lower_circuit_training(graph, weights, **args)
            backward = backend.backward.synthesize_ir2_backward(
                deepcopy(forward), registry, backend.BINDINGS, rules,
                strict=True, allow_partial=False, checkpoint_policy="none",
            )
            return forward, backward

        reference = lower()
        for left in range(len(ops) + 1):
            for right in range(left, len(ops) + 1):
                with self.subTest(header_end=left, body_end=right):
                    block.update(header=ops[:left], body=dict(ops=ops[left:right]), footer=ops[right:])
                    self.assertEqual(lower(), reference)

    def test_training_external_edge_between_blocks(self):
        graph, weights, args = fixture()
        expected = lower_circuit_training(graph, weights, **args)
        ops = graph["block_types"]["component"]["body"]["ops"]
        graph["sequence"] = ["first", "second"]
        graph["block_types"] = {
            "first": dict(body=dict(ops=ops[:2])),
            "second": dict(body=dict(ops=ops[2:])),
        }
        ops[2]["graph_slots"]["inputs"]["input"] = "external:up"
        self.assertEqual(lower_circuit_training(graph, weights, **args), expected)
        graph["sequence"].reverse()
        with self.assertRaisesRegex(ValueError, "read before production"):
            lower_circuit_training(graph, weights, **args)

    def test_training_rejects_consumer_moved_before_producer(self):
        graph, weights, args = fixture()
        block = graph["block_types"]["component"]
        block["header"] = [block["body"]["ops"].pop(1)]
        with self.assertRaisesRegex(ValueError, "read before production"):
            lower_circuit_training(graph, weights, **args)

    def test_training_rejects_inconsistent_phase_order(self):
        graph, weights, args = fixture()
        graph["block_types"]["component"]["sequence"] = ["body", "header", "footer"]
        with self.assertRaisesRegex(ValueError, "execution order"):
            lower_circuit_training(graph, weights, **args)

    def test_native_non_model_specific_composition(self):
        self.check_native_composition(False)

    def test_native_gradient_across_stage_and_block_boundaries(self):
        self.check_native_composition(True)

    def check_native_composition(self, split):
        try:
            import torch
        except ImportError as exc:
            self.skipTest("independent PyTorch comparison unavailable: " + str(exc))
        graph, weights, args = residual_fixture()
        if split:
            embed, up, bridge, *joins, score = graph["block_types"]["component"]["body"]["ops"]
            graph["sequence"] = ["features", "classifier"]
            graph["block_types"] = {
                "classifier": dict(header=[], body=dict(ops=[score]), footer=[]),
                "features": dict(header=[embed], body=dict(ops=[up]), footer=[bridge, *joins]),
            }
        ir = lower_circuit_training(graph, weights, **args)
        registry = training_registry()
        rules = json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text())
        lowered = backend.backward.synthesize_ir2_backward(
            ir,
            registry,
            backend.BINDINGS,
            rules,
            strict=True,
            allow_partial=False,
            checkpoint_policy="none",
        )
        from version.v8.scripts.generated_composition_contract_v8 import (
            audit_generated_composition,
        )

        layout = backend.planner.build_layout(
            lowered, {"config": lowered["config"]}, 64, strict=True
        )
        source, summary = backend.codegen.generate_c(
            lowered, registry, manifest={"config": lowered["config"]}, layout=layout
        )
        evidence = audit_generated_composition(
            ir,
            [dict(tensor="act.bridge", producer="bridge", consumer="combine"),
             dict(tensor="act.up", producer="up", consumer="combine"),
             dict(tensor="act.combined", producer="combine", consumer="score")],
            "act.score",
            summary,
        )
        self.assertEqual(evidence["structural"], "PASS")
        self.assertIn("ck_train_step", source)
        self.assertIn("ck_train_forward_step", source)
        slots = {}

        def forward(p):
            slots["embedded"] = p["features"].detach().requires_grad_()
            x = slots["embedded"]
            for name in ("up", "bridge"):
                x = slots[name] = x @ p[name].T
                x.retain_grad()
            slots["combined"] = slots["up"] + x
            slots["combined"].retain_grad()
            slots["score"] = slots["combined"] @ p["score"].T
            slots["score"].retain_grad()
            return slots["score"]

        def oracle(p, loss):
            values = {"aux.loss": loss.detach().numpy().reshape(1)}
            for name, value in slots.items():
                values["act." + name] = value.detach().numpy()
                values["grad.act.act." + name] = value.grad.numpy()
            for name in ("up", "score"):
                values["grad.weight." + name] = p[name].grad.numpy()
            return values

        # Runtime packs integer inputs in sorted name order: counts, ids, labels.
        ints = np.concatenate(
            (
                np.full(2, 2, dtype="i4"),
                np.arange(4, dtype="i4"),
                np.arange(2, dtype="i4"),
            )
        )
        evidence, _ = certify_training(
            self,
            lowered,
            registry,
            weights,
            {"up", "score"},
            forward,
            integer_inputs=ints,
            loss_function=lambda z: torch.nn.functional.cross_entropy(
                z.reshape(2, 2), torch.arange(2)
            ),
            extra_sources=("src/kernels/linear_rows_checked.c",),
            stitch_oracle=oracle,
            check_evaluation=True,
        )

        from version.v8.scripts.generated_composition_contract_v8 import require_training_trace
        boundaries = [{"tensor": t} for t in ("act.bridge", "act.up", "act.combined")]
        require_training_trace(lowered, evidence, boundaries, "act.score")
        evidence["last_training_xray"]["checkpoints"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete training boundary"):
            require_training_trace(lowered, evidence, boundaries, "act.score")

    def test_broadcast_uses_compiler_constants_with_independent_gradient_oracle(self):
        try:
            import torch
        except ImportError as exc:
            self.skipTest("independent PyTorch unavailable: " + str(exc))
        graph, weights, args = broadcast_fixture()
        ir = lower_circuit_training(graph, weights, **args)
        constants = ir["config"]["training_integer_constants"]
        self.assertEqual(list(constants.values()), [[0, 0, 0, 0]])
        self.assertNotIn("input.broadcast_zeros", ir["tensors"])
        registry = training_registry()
        rules = json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text())
        lowered = backend.backward.synthesize_ir2_backward(
            ir,
            registry,
            backend.BINDINGS,
            rules,
            strict=True,
            allow_partial=False,
            checkpoint_policy="none",
        )
        forward = (
            lambda p: torch.nn.functional.gelu(p["features"] @ p["up"].T + p["offsets"])
            @ p["bridge"].T
            @ p["score"].T
        )
        ints = np.concatenate(
            (
                np.full(2, 2, dtype="i4"),
                np.arange(4, dtype="i4"),
                np.arange(2, dtype="i4"),
            )
        )
        certify_training(
            self,
            lowered,
            registry,
            weights,
            {"up", "score", "offsets"},
            forward,
            integer_inputs=ints,
            loss_function=lambda z: torch.nn.functional.cross_entropy(
                z.reshape(2, 2), torch.arange(2)
            ),
            extra_sources=("src/kernels/linear_rows_checked.c",),
            check_evaluation=True,
        )
        layout = backend.planner.build_layout(
            lowered, {"config": lowered["config"]}, 64, strict=True
        )
        for defect in ("length", "value", "trainable", "write"):
            changed = deepcopy(lowered)
            name = next(iter(constants))
            if defect == "length":
                changed["config"]["training_integer_constants"][name] = [0]
            if defect == "value":
                changed["config"]["training_integer_constants"][name][0] = 2**32
            if defect == "trainable":
                changed["tensors"][name]["requires_grad"] = True
            if defect == "write":
                next(iter(changed["forward"][0]["dataflow"]["outputs"].values()))[
                    "tensor"
                ] = name
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                backend.codegen.generate_c(
                    changed,
                    registry,
                    manifest={"config": changed["config"]},
                    layout=layout,
                )

    def test_unsupported_operation_fails_before_codegen(self):
        graph, weights, args = fixture()
        graph["block_types"]["component"]["body"]["ops"][1]["kernel"] = "unknown"
        with self.assertRaisesRegex(
            ValueError, "unsupported circuit training provider"
        ):
            lower_circuit_training(graph, weights, **args)

    def test_vjp_semantics_do_not_depend_on_op_name(self):
        from tests.test_v8_clef_flash_complete_head import synthetic_weights

        ir, weights, graph = build_training_ir(
            synthetic_weights(),
            np.ones((6, 8), dtype="f4"),
            questions=2,
            options=3,
            heads=2,
            feedforward=16,
        )
        prior = next(
            op
            for b in graph["block_types"].values()
            for op in b.get("body", {}).get("ops", [])
            if op["id"] == "prior_cosine"
        )
        prior["id"] = "arbitrary_name"
        inputs = {
            n.removeprefix("input."): dict(shape=t["shape"], dtype=t["dtype"])
            for n, t in ir["tensors"].items()
            if t["kind"] == "input"
        }
        bindings = {n: "input." + n for n in inputs}
        result = lower_circuit_training(
            graph,
            weights,
            inputs=inputs,
            bindings=bindings,
            frozen={"output_embedding.weight"},
            config=ir["config"],
            activation_dtypes={
                n: "i32" for n in ("option_row_indices", "option_question_indices")
            },
            loss=ir["loss"],
        )
        self.assertEqual(
            next(op for op in result["ops"] if op["op"] == "arbitrary_name")[
                "grad_rule"
            ],
            "indexed_normalized_dot_checked_backward",
        )
        prior.pop("training")
        with self.assertRaisesRegex(ValueError, "explicit training VJP"):
            lower_circuit_training(
                graph,
                weights,
                inputs=inputs,
                bindings=bindings,
                frozen={"output_embedding.weight"},
                config=ir["config"],
                loss=ir["loss"],
            )
