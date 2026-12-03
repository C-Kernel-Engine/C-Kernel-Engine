"""Independent NumPy and rejection controls for checked FP32 decode attention."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
F32 = ctypes.POINTER(ctypes.c_float)
SIZE = ctypes.c_size_t


class CheckedDecodeAttentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        library = Path(cls.temp.name) / "decode.so"
        subprocess.run([
            "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC",
            str(ROOT / "src/kernels/attention_decode_append_checked.c"),
            "-lm", "-o", str(library),
        ], check=True, capture_output=True, text=True)
        loaded = ctypes.CDLL(str(library))
        cls.seed = loaded.ck_kv_cache_seed_checked_f32
        cls.seed.argtypes = [F32, SIZE, F32, SIZE, F32, SIZE, F32, SIZE,
                             SIZE, SIZE, SIZE, SIZE]
        cls.seed.restype = ctypes.c_int
        cls.decode = loaded.ck_attention_decode_append_checked_f32
        cls.decode.argtypes = [F32, SIZE, F32, SIZE, F32, SIZE,
                               F32, SIZE, F32, SIZE, F32, SIZE,
                               F32, SIZE, F32, SIZE,
                               SIZE, SIZE, SIZE, SIZE, SIZE]
        cls.decode.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @staticmethod
    def pointer(array):
        return array.ctypes.data_as(F32)

    def invoke_seed(self, k, v, kc, vc, tokens, capacity):
        return self.seed(self.pointer(k), k.size, self.pointer(v), v.size,
                         self.pointer(kc), kc.size, self.pointer(vc), vc.size,
                         k.shape[0], tokens, capacity, k.shape[-1])

    def invoke_decode(self, q, kn, vn, kc, vc, scores, staged, out, position):
        return self.decode(
            self.pointer(q), q.size, self.pointer(kn), kn.size,
            self.pointer(vn), vn.size, self.pointer(kc), kc.size,
            self.pointer(vc), vc.size, self.pointer(scores), scores.size,
            self.pointer(staged), staged.size, self.pointer(out), out.size,
            q.shape[0], kn.shape[0], kc.shape[1], q.shape[1], position)

    def test_numpy_grouped_attention_seed_append_and_reset(self):
        rng = np.random.default_rng(20261025)
        h, kv, capacity, dim, tokens = 4, 2, 5, 4, 2
        k = rng.normal(size=(kv, tokens, dim)).astype(np.float32)
        v = rng.normal(size=(kv, tokens, dim)).astype(np.float32)
        kc = np.full((kv, capacity, dim), -91, np.float32)
        vc = np.full_like(kc, -91)
        self.assertEqual(self.invoke_seed(k, v, kc, vc, tokens, capacity), 0)
        np.testing.assert_array_equal(kc[:, :tokens], k)
        np.testing.assert_array_equal(vc[:, :tokens], v)
        self.assertTrue(np.all(kc[:, tokens:] == -91))
        for position in (2, 3):
            q = rng.normal(size=(h, dim)).astype(np.float32)
            kn = rng.normal(size=(kv, dim)).astype(np.float32)
            vn = rng.normal(size=(kv, dim)).astype(np.float32)
            prefix_k = kc.copy()
            prefix_v = vc.copy()
            scores = np.full((h, capacity), -77, np.float32)
            staged = np.full((h, dim), -77, np.float32)
            out = np.full((h, dim), -77, np.float32)
            expected = np.zeros((h, dim), dtype=np.float64)
            for head in range(h):
                owner = head // (h // kv)
                keys = np.concatenate((prefix_k[owner, :position],
                                       kn[owner:owner + 1]), axis=0).astype(np.float64)
                values = np.concatenate((prefix_v[owner, :position],
                                         vn[owner:owner + 1]), axis=0).astype(np.float64)
                logits = keys @ q[head].astype(np.float64) / np.sqrt(dim)
                weights = np.exp(logits - logits.max())
                expected[head] = (weights / weights.sum()) @ values
            self.assertEqual(self.invoke_decode(q, kn, vn, kc, vc,
                                                scores, staged, out, position), 0)
            np.testing.assert_allclose(out, expected, atol=2e-7, rtol=2e-7)
            np.testing.assert_array_equal(kc[:, :position], prefix_k[:, :position])
            np.testing.assert_array_equal(vc[:, :position], prefix_v[:, :position])
            np.testing.assert_array_equal(kc[:, position], kn)
            np.testing.assert_array_equal(vc[:, position], vn)
            self.assertTrue(np.all(kc[:, position + 1:] == -91))

        self.assertEqual(self.invoke_seed(k, v, kc, vc, tokens, capacity), 0)
        np.testing.assert_array_equal(kc[:, :tokens], k)

    def test_rejection_preserves_output_and_cache(self):
        q = np.ones((2, 2), np.float32)
        kn = np.ones((1, 2), np.float32)
        vn = np.ones((1, 2), np.float32)
        kc = np.full((1, 3, 2), 3, np.float32)
        vc = np.full_like(kc, 4)
        scores = np.zeros((2, 3), np.float32)
        staged = np.zeros((2, 2), np.float32)
        out = np.full((2, 2), -77, np.float32)
        for position in (3, 2**63):
            self.assertNotEqual(self.invoke_decode(q, kn, vn, kc, vc,
                                                   scores, staged, out, position), 0)
            self.assertTrue(np.all(out == -77))
            self.assertTrue(np.all(kc == 3))
            self.assertTrue(np.all(vc == 4))
        kn[0, 0] = np.nan
        self.assertNotEqual(self.invoke_decode(q, kn, vn, kc, vc,
                                               scores, staged, out, 1), 0)
        self.assertTrue(np.all(out == -77))
        self.assertTrue(np.all(kc == 3))
        kn[0, 0] = 1
        self.assertEqual(self.invoke_decode(q, kn, vn, kc, vc,
                                            scores, staged, out, 1), 0)
        self.assertTrue(np.isfinite(out).all())

    def test_large_finite_score_and_seed_rejection(self):
        q = np.array([[1e10]], np.float32)
        kn = np.array([[1e10]], np.float32)
        vn = np.array([[2]], np.float32)
        kc = np.full((1, 1, 1), -91, np.float32)
        vc = kc.copy()
        scores = np.zeros((1, 1), np.float32)
        staged = np.zeros((1, 1), np.float32)
        out = np.full((1, 1), -77, np.float32)
        self.assertEqual(self.invoke_decode(q, kn, vn, kc, vc,
                                            scores, staged, out, 0), 0)
        np.testing.assert_array_equal(out, vn)
        old = kc.copy()
        bad = kn.copy()
        bad[0, 0] = np.inf
        self.assertNotEqual(self.invoke_seed(bad[:, None], vn[:, None],
                                             kc, vc, 1, 1), 0)
        np.testing.assert_array_equal(kc, old)

    def test_finite_score_overflow_short_capacity_and_partial_overlap(self):
        q = np.array([[1e30, 1e30]], np.float32)
        kn = np.array([[1e30, 1e30]], np.float32)
        vn = np.array([[2, 3]], np.float32)
        kc = np.full((1, 2, 2), -91, np.float32)
        vc = kc.copy()
        scores = np.full((1, 2), -77, np.float32)
        staged = np.full((1, 2), -77, np.float32)
        out = np.full((1, 2), -77, np.float32)
        self.assertNotEqual(self.invoke_decode(q, kn, vn, kc, vc,
                                               scores, staged, out, 0), 0)
        self.assertTrue(np.all(out == -77))
        self.assertTrue(np.all(kc == -91))
        self.assertTrue(np.all(vc == -91))
        q[:] = 1
        kn[:] = 1
        self.assertNotEqual(self.decode(
            self.pointer(q), q.size, self.pointer(kn), kn.size,
            self.pointer(vn), vn.size, self.pointer(kc), kc.size,
            self.pointer(vc), vc.size, self.pointer(scores), scores.size,
            self.pointer(staged), staged.size, self.pointer(out), out.size - 1,
            1, 1, 2, 2, 0), 0)
        self.assertTrue(np.all(out == -77))
        self.assertTrue(np.all(kc == -91))
        pool = np.ones(3, np.float32)
        q_overlap = pool[:2].reshape(1, 2)
        out_overlap = pool[1:].reshape(1, 2)
        self.assertNotEqual(self.invoke_decode(q_overlap, kn, vn, kc, vc,
                                               scores, staged, out_overlap, 0), 0)
        np.testing.assert_array_equal(pool, np.ones(3, np.float32))
        self.assertEqual(self.invoke_decode(q, kn, vn, kc, vc,
                                            scores, staged, out, 0), 0)
        self.assertTrue(np.isfinite(out).all())


def test_generated_projection_cache_and_attention(tmp_path):
    """Exercise each bias mask through emitted C with separate query and KV heads."""
    from itertools import product
    from version.v8.scripts.checked_circuit_authoring_v8 import Graph, runtime_extent
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    heads, kv, dim, capacity = 4, 2, 3, 4
    width = heads * dim
    rng = np.random.default_rng(727)
    for index, mask in enumerate(product((False, True), repeat=3)):
        graph = Graph("attention_geometry", 1, width, heads, width)
        graph.circuit["contract"]["runtime_invariants"]["kv_heads"] = kv
        for port, rows, biased in zip("qkv", (heads, kv, kv), mask):
            graph.project(port, "external:input", width, rows * dim, port)
            if not biased:
                node = graph.ops[-1]
                node["op"] = "linear_rows_checked_no_bias"
                node["kernel"] = "linear_rows_checked_no_bias_f32"
                del node["params"]["call_constants"]["linear_bias_elements"]
                del graph.weights[node["weight_refs"].pop("bias")]
        for name, shape in {"cache_k": [kv, capacity, dim], "cache_v": [kv, capacity, dim],
                            "work_scores": [heads, capacity], "staged": [heads, dim],
                            "out": [heads, dim]}.items():
            graph.buffers[name] = {"shape": shape}
        graph.buffers["position_in"] = {"shape": [1]}
        graph.buffers["position_out"] = {"shape": [1]}
        graph.circuit["runtime_constants"] = {"value_elements": 1, "phoneme_count": 1,
                                              "max_duration": capacity - 1, "expanded_capacity": capacity - 1}
        graph.ops.append(runtime_extent("position_check", "runtime_extent_sum", "position_in",
                                        "decode_position", "position_out", capacity=capacity - 1))
        graph.circuit["runtime_lengths"] = {"decode_position": {"producer": "position_check", "result": "valid_extent",
                                                        "capacity": capacity - 1, "allow_zero": True}}
        graph.ops.append({
            "id": "append", "op": "attention_decode_append_checked",
            "kernel": "attention_decode_append_checked_f32", "returns_status": True,
            "consumes_runtime_lengths": ["decode_position"], "runtime_scalar_bindings": {"position": "decode_position"},
            "graph_slots": {"inputs": {"q": "q", "k_new": "k", "v_new": "v",
                                       "cache_k": "external:cache_k", "cache_v": "external:cache_v"},
                            "outputs": {"work_scores": "work_scores", "staged": "staged", "out": "out",
                                        "cache_k": "external:cache_k", "cache_v": "external:cache_v"}},
            "params": {"H": heads, "KV": kv, "S": capacity, "D": dim, "call_constants": {
                "q_elements": width, "k_new_elements": kv*dim, "v_new_elements": kv*dim,
                "k_cache_elements": kv*capacity*dim, "v_cache_elements": kv*capacity*dim,
                "score_elements": heads*capacity, "staged_output_elements": width, "output_elements": width,
                "heads": heads, "kv_heads": kv, "cache_capacity": capacity, "head_dim": dim}},
        })
        folder = tmp_path / str(index)
        folder.mkdir()
        weights = {name: rng.normal(size=shape).astype(np.float32) for name, (shape, _) in graph.weights.items()}
        run, arena, view, _ = compile_checked_weight_graph(folder, graph.finish().circuit, weights, graph.weights)
        # The generated entry is stateless outside its caller-owned arena. Reuse a
        # physical slot for a replacement while the other has a longer history.
        backing = (ctypes.c_uint8 * (len(arena) + 63))()
        second = type(arena).from_buffer(backing, (-ctypes.addressof(backing)) & 63)
        second[:] = arena[:]
        slots = [arena, second]
        history = [[], []]

        def slot_view(slot, name, dtype=np.float32):
            original = view(name, dtype)
            offset = original.ctypes.data - ctypes.addressof(arena)
            return np.ndarray(original.shape, dtype, buffer=slots[slot], offset=offset)

        for slot, position in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 0), (0, 3)):
            if position == 0 and history[slot]:
                before = {p: slot_view(slot, "cache_" + p).copy() for p in "kv"}
                slot_view(slot, "position_in", np.int32)[:] = capacity
                assert run(slots[slot], len(arena)) != 0
                for port in "kv":
                    np.testing.assert_array_equal(slot_view(slot, "cache_" + port), before[port])
            if position == 0:
                history[slot].clear()
            parked = bytes(slots[1-slot])
            x = rng.normal(size=width).astype(np.float32)
            slot_view(slot, "input")[:] = x
            slot_view(slot, "position_in", np.int32)[:] = position
            expected = {}
            for port, rows in zip("qkv", (heads, kv, kv)):
                y = weights[port + ".weight"].astype(np.float64) @ x + weights.get(port + ".bias", 0)
                expected[port] = y.astype(np.float32).reshape(rows, dim)
            history[slot].append(expected)
            caches = {}
            for port in "kv":
                cache = slot_view(slot, "cache_" + port).copy()
                cache[:, position] = expected[port]
                caches[port] = cache
            assert run(slots[slot], len(arena)) == 0
            assert bytes(slots[1-slot]) == parked
            for port in "qkv":
                np.testing.assert_array_equal(slot_view(slot, port).reshape(expected[port].shape), expected[port])
            for port in "kv":
                np.testing.assert_array_equal(slot_view(slot, "cache_" + port), caches[port])
            for head in range(heads):
                group = head // (heads // kv)
                keys = np.stack([step["k"][group] for step in history[slot]]).astype(np.float64)
                values = np.stack([step["v"][group] for step in history[slot]])
                scores = keys @ expected["q"][head] / np.sqrt(dim)
                probs = np.exp(scores - scores.max())
                output = (probs / probs.sum()) @ values
                np.testing.assert_allclose(slot_view(slot, "out")[head], output, atol=3e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
