"""Verify generated component calls and run deterministic inputs in a Python-free root."""
import copy
import hashlib
import json
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from audit_checked_entry_v8 import check_declared_bindings, parsed_calls, reconcile
from build_ir_v8 import load_kernel_registry
from build_inkling2_mini_projection_circuit import attention_projections
from checked_circuit_authoring_v8 import declared_f32_weight_shapes
from compile_checked_bundle_v8 import compile_checked_weight_graph, compile_declared_f32_graph
from replay_bf16_projection_bundle_v8 import projection_graph
from replay_checked_entry_v8 import isolated_request
from version.v8.scripts.unlimited_ocr_bridge_v8 import unlimited_ocr_bridge_circuit
from version.v8.tts.build_drama3_feedback_circuit import build_circuit


class ReverseNativeTest(unittest.TestCase):
    def test_reviewed_projection_and_bridge_bindings(self):
        # Independent expectations: Inkling layer 6 attention projection roles
        # and the Unlimited-OCR base-image CLIP-before-SAM projector input.
        inkling = attention_projections(1, 4, 4, 4, 4, 1)
        bridge = unlimited_ocr_bridge_circuit(2, 3, 2, 2, 2)
        for graph, first, first_port, second, second_port in [
            (inkling, "q", "input", "k", "input"),
            (bridge, "join_features", "left", "join_features", "right"),
        ]:
            contract = json.loads((ROOT / "tests/fixtures/v8" / (graph["name"] + "_bindings.json")).read_text())
            with self.subTest(circuit=graph["name"]):
                check_declared_bindings(graph, contract)
                wrong = copy.deepcopy(graph)
                ops = {op["id"]: op for op in wrong["block_types"]["block"]["body"]["ops"]}
                lhs = ops[first]["graph_slots"]["inputs"]
                rhs = ops[second]["graph_slots"]["inputs"]
                lhs[first_port], rhs[second_port] = rhs[second_port], lhs[first_port]
                with self.assertRaisesRegex(ValueError, rf"{first}\.inputs\.{first_port}: expected"):
                    check_declared_bindings(wrong, contract)

    def test_bridge_consumer_before_producer(self):
        graph = unlimited_ocr_bridge_circuit(2, 3, 2, 2, 2)
        contract = json.loads((ROOT / "tests/fixtures/v8/unlimited_ocr_bridge_bindings.json").read_text())
        ops = graph["block_types"]["block"]["body"]["ops"]
        ops[0], ops[1] = ops[1], ops[0]
        with self.assertRaisesRegex(ValueError, "expected drop_clip_class before join_features"):
            check_declared_bindings(graph, contract)

    def test_wrong_projection_weight_reports_named_port_through_cli(self):
        graph = attention_projections(1, 4, 4, 4, 4, 1)
        ops = {op["id"]: op for op in graph["block_types"]["block"]["body"]["ops"]}
        ops["q"]["weight_refs"]["weight"] = ops["k"]["weight_refs"]["weight"]
        with tempfile.TemporaryDirectory() as temp:
            circuit = Path(temp) / "circuit.json"
            circuit.write_text(json.dumps(graph))
            result = subprocess.run([
                sys.executable, str(ROOT / "version/v8/scripts/audit_template_circuit_v8.py"),
                "--template", str(circuit), "--expected-bindings",
                str(ROOT / "tests/fixtures/v8" / (graph["name"] + "_bindings.json")),
            ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["checks"]["reviewed_bindings"], "fail")
        self.assertIn(".q.weights.weight: expected model.llm.layers.6.attn.wq_du.weight, "
                      "found model.llm.layers.6.attn.wk_dv.weight", report["errors"][0])

    def test_component_matrix(self):
        for case in ("inkling", "drama", "bf16_projection"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                if case == "inkling":
                    graph = attention_projections(1, 4, 4, 4, 4, 1)
                    weights = {n: np.full(s, i, np.float32) for i, (n, s) in
                               enumerate(declared_f32_weight_shapes(graph).items(), 1)}
                    _, arena, view, _ = compile_declared_f32_graph(folder, graph, weights)
                    for scale, name in enumerate(("query_input", "key_input", "value_input"), 1):
                        view(name)[:] = np.array([[1, 2, 3, 4]]) * scale
                    expected = {name: (np.float32, value) for name, value in
                                zip(("q", "k", "v", "relative", "sink"), (10, 40, 90, 40, 50))}
                elif case == "drama":
                    graph, cfg = build_circuit(4, 5)
                    _, arena, view, _ = compile_checked_weight_graph(folder, graph, {}, {}, source_config=cfg)
                    view("codebook_embeddings", np.uint16)[:] = 0x3f80  # BF16 one
                    for i in range(1, 10):
                        view(f"row{i}", np.int32)[:] = i
                    expected = {"tower_enrichment": (np.uint16, 0x4100),
                                "backbone_embedding": (np.float32, 0.70703125)}
                else:
                    graph = projection_graph(1, 4, 2)
                    cfg = dict(num_layers=1, embed_dim=4, num_heads=1, num_kv_heads=1, head_dim=4,
                               intermediate_size=2, context_length=1, max_seq_len=1,
                               activation_buffer_dtypes={"input": "bf16", "output": "bf16"})
                    _, arena, view, _ = compile_checked_weight_graph(
                        folder, graph, {"projection.weight": np.array([[0x3f80, 0x3b80, 0, 0],
                                                                [0x3f81, 0x3b80, 0, 0]], dtype=np.uint16)},
                        {"projection.weight": ([2, 4], "BF16")}, source_config=cfg)
                    view("input", np.uint16)[:] = 0x3f80  # BF16 one
                    # Halfway sums at 1 + 1/256 and 1 + 3/256 round to even in opposite directions.
                    expected = {"output": (np.uint16, [[0x3f80, 0x3f82]])}
                pin = hashlib.sha256((folder / "build-identity.json").read_bytes()).hexdigest()
                output, _ = isolated_request(folder, arena, pin, folder)
                np.frombuffer(arena, dtype=np.uint8)[:] = np.frombuffer(output, dtype=np.uint8)
                for name, (dtype, value) in expected.items():
                    np.testing.assert_array_equal(view(name, dtype), value, err_msg=f"{case}.{name}: native output")

    def test_emitter_mutations(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            graph, config = build_circuit(4, 5)
            compile_checked_weight_graph(folder, graph, {}, {}, source_config=config)
            ir, layout = [json.loads((folder / n).read_bytes()) for n in ("call.json", "layout.json")]
            providers = {p["id"]: p for p in load_kernel_registry()["kernels"]}
            source = (folder / "generated.c").read_text()
            line = next(line for line in source.splitlines() if "status =" in line and "A_ROW1)" in line)
            for replacement in ("", "if (0) " + line, line + "\n" + line, line.replace("A_ROW1)", "A_ROW2)"),
                                line.replace("ck_gather_rows_bf16_checked", "wrong_provider")):
                self.assertNotEqual(line, replacement)
                wrong = folder / "wrong.c"
                prototype = next(s for s in source.splitlines()
                                 if s.startswith("int ck_gather_rows_bf16_checked("))
                wrong.write_text(source.replace(line, replacement).replace(
                    prototype, prototype + "\n" + prototype.replace("ck_gather_rows_bf16_checked",
                                                                   "wrong_provider")))
                with self.assertRaises(ValueError):
                    reconcile(graph, ir, layout, parsed_calls(wrong, ir["entry"]["function"], layout), providers)
