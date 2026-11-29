"""Verify generated component calls and run deterministic inputs in a Python-free root."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from audit_checked_entry_v8 import parsed_calls, reconcile
from build_ir_v8 import load_kernel_registry
from build_inkling2_mini_projection_circuit import attention_projections
from checked_circuit_authoring_v8 import declared_f32_weight_shapes
from compile_checked_bundle_v8 import compile_checked_weight_graph, compile_declared_f32_graph
from replay_bf16_projection_bundle_v8 import projection_graph
from version.v8.tts.build_drama3_feedback_circuit import build_circuit


from replay_checked_entry_v8 import isolated_request


class ReverseNativeTest(unittest.TestCase):
    def test_component_matrix(self):
        for case in ("inkling", "drama", "bf16_projection"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                if case == "inkling":
                    graph = attention_projections(1, 4, 4, 4, 4, 1)
                    weights = {n: np.full(s, i, np.float32) for i, (n, s) in
                               enumerate(declared_f32_weight_shapes(graph).items(), 1)}
                    _, arena, view, _ = compile_declared_f32_graph(folder, graph, weights)
                    for name in ("query_input", "key_input", "value_input"):
                        view(name)[:] = [[1, 2, 3, 4]]
                    expected = {name: (np.float32, i * 10) for i, name in
                                enumerate(("q", "k", "v", "relative", "sink"), 1)}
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
                        folder, graph, {"projection.weight": np.full((2, 4), 0x3f80, np.uint16)},
                        {"projection.weight": ([2, 4], "BF16")}, source_config=cfg)
                    view("input", np.uint16)[:] = 0x4000  # BF16 two
                    expected = {"output": (np.uint16, 0x4100)}
                pin = hashlib.sha256((folder / "build-identity.json").read_bytes()).hexdigest()
                output, _ = isolated_request(folder, arena, pin, folder)
                np.frombuffer(arena, dtype=np.uint8)[:] = np.frombuffer(output, dtype=np.uint8)
                for name, (dtype, value) in expected.items():
                    np.testing.assert_array_equal(view(name, dtype), value)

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
