"""Independent NumPy and rejection controls for checked FP32 decode attention."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest

from itertools import product

import numpy as np
import pytest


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

    def test_parallel_prefix_and_lane_tail(self):
        lib = Path(self.temp.name) / "parallel.so"
        subprocess.run([
            "cc", "-std=c11", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
            str(ROOT / "src/kernels/attention_decode_append_checked.c"),
            str(ROOT / "src/ck_threadpool.c"), str(ROOT / "src/ckernel_strict.c"),
            "-I", str(ROOT / "include"), "-lm", "-lpthread", "-ldl", "-o", str(lib),
        ], check=True)
        runtime = ctypes.CDLL(str(lib))
        runtime.ck_set_num_threads(4)
        fn = runtime.ck_attention_decode_append_checked_f32
        fn.argtypes = self.decode.argtypes
        rng = np.random.default_rng(1670)
        try:
            for capacity, dim in ((64, 257), (4096, 128), (8192, 64), (32768, 16), (65536, 16)):
                def data(*shape):
                    return rng.standard_normal(shape, dtype=np.float32)
                q, kn, vn = data(4, dim), data(2, dim), data(2, dim)
                kc, vc = data(2, capacity, dim), data(2, capacity, dim)
                scores, staged, expected = data(4, capacity), data(4, dim), data(4, dim)
                args = q, kn, vn, kc, vc, scores, staged
                self.assertEqual(self.invoke_decode(*args, expected, capacity-1), 0)
                self.decode = fn
                actual = np.zeros_like(expected)
                self.assertEqual(self.invoke_decode(*args, actual, capacity-1), 0)
                np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))
                kc[:, -1] = vc[:, -1] = -17
                vc[-1, -2, -1] = np.nan
                actual.fill(-17)
                self.assertEqual(self.invoke_decode(*args, actual, capacity-1), -2)
                self.assertTrue(np.all(actual == -17))
                self.assertTrue(np.all(kc[:, -1] == -17) and np.all(vc[:, -1] == -17))
                del self.decode
        finally:
            runtime.ck_threadpool_global_destroy()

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


HEADS, KV_HEADS, HEAD_DIM, CAPACITY = 4, 2, 4, 4
WIDTH = HEADS * HEAD_DIM


def projection_graph(tokens, mask):
    from version.v8.scripts.checked_circuit_authoring_v8 import Graph

    graph = Graph("attention_geometry", tokens, WIDTH, HEADS, WIDTH)
    graph.circuit["contract"]["runtime_invariants"]["kv_heads"] = KV_HEADS
    for port, rows, biased in zip("qkv", (HEADS, KV_HEADS, KV_HEADS), mask):
        graph.project(port, "external:input", WIDTH, rows * HEAD_DIM, port)
        if not biased:
            node = graph.ops[-1]
            node["op"] = "linear_rows_no_bias_scalar_fp64"
            node["kernel"] = "linear_rows_checked_no_bias_f32"
            del node["params"]["call_constants"]["linear_bias_elements"]
            del graph.weights[node["weight_refs"].pop("bias")]
    for table in ("cosine", "sine"):
        graph.buffers[table] = {"shape": [tokens, HEAD_DIM // 2]}
    for port, count in (("q", HEADS), ("k", KV_HEADS)):
        elements = tokens * count * HEAD_DIM
        graph.op(port + "_pos", "rope_pairwise_rows_checked", "rope_pairwise_rows_f32_checked",
                 {"input": port, "cosine": "external:cosine", "sine": "external:sine"},
                 count * HEAD_DIM, {"rotation_input_elements": elements, "rotation_output_elements": elements,
                               "rotation_table_elements": tokens * HEAD_DIM // 2, "rotation_tokens": tokens,
                               "rotation_heads": count, "rotation_head_dim": HEAD_DIM},
                 T=tokens, H=count, D=HEAD_DIM)
    return graph



def decode_graph(mask, mutation):
    from version.v8.scripts.checked_circuit_authoring_v8 import runtime_extent

    graph = projection_graph(1, mask)
    for name, shape in {"cache_k": [KV_HEADS, CAPACITY, HEAD_DIM], "cache_v": [KV_HEADS, CAPACITY, HEAD_DIM],
                        "work_scores": [HEADS, CAPACITY], "staged": [HEADS, HEAD_DIM],
                        "out": [HEADS, HEAD_DIM]}.items():
        graph.buffers[name] = {"shape": shape}
    graph.buffers["position_in"] = {"shape": [1]}
    graph.buffers["position_out"] = {"shape": [1]}
    graph.circuit["runtime_constants"] = {"value_elements": 1, "phoneme_count": 1,
                                          "max_duration": CAPACITY - 1, "expanded_capacity": CAPACITY - 1}
    graph.ops.append(runtime_extent("position_check", "runtime_extent_sum", "position_in",
                                    "decode_position", "position_out", capacity=CAPACITY - 1))
    graph.circuit["runtime_lengths"] = {"decode_position": {"producer": "position_check", "result": "valid_extent",
                                                    "capacity": CAPACITY - 1, "allow_zero": True}}
    graph.ops.append({
        "id": "append", "op": "attention_decode_append_checked",
        "kernel": "attention_decode_append_checked_f32", "returns_status": True,
        "consumes_runtime_lengths": ["decode_position"], "runtime_scalar_bindings": {"position": "decode_position"},
        "graph_slots": {"inputs": {"q": "q_pos", "k_new": "k_pos", "v_new": "v",
                                   "cache_k": "external:cache_k", "cache_v": "external:cache_v"},
                        "outputs": {"work_scores": "work_scores", "staged": "staged", "out": "out",
                                    "cache_k": "external:cache_k", "cache_v": "external:cache_v"}},
        "params": {"H": HEADS, "KV": KV_HEADS, "S": CAPACITY, "D": HEAD_DIM, "call_constants": {
            "q_elements": WIDTH, "k_new_elements": KV_HEADS*HEAD_DIM, "v_new_elements": KV_HEADS*HEAD_DIM,
            "k_cache_elements": KV_HEADS*CAPACITY*HEAD_DIM, "v_cache_elements": KV_HEADS*CAPACITY*HEAD_DIM,
            "score_elements": HEADS*CAPACITY, "staged_output_elements": WIDTH, "output_elements": WIDTH,
            "heads": HEADS, "kv_heads": KV_HEADS, "cache_capacity": CAPACITY, "head_dim": HEAD_DIM}},
    })
    if mutation == "swap_kv":
        for node in graph.ops:
            if node["id"] in ("k", "v"):
                other = "v" if node["id"] == "k" else "k"
                node["weight_refs"]["weight"] = other + ".weight"
    if mutation == "duplicate_bias":
        graph.buffers["extra_bias"] = {"shape": [1, WIDTH]}
        graph.buffers["before_extra_bias"] = graph.buffers["q"].copy()
        graph.ops[0]["graph_slots"]["outputs"]["output"] = "before_extra_bias"
        graph.add("q_after_extra_bias", "before_extra_bias", "external:extra_bias", WIDTH)
        add = graph.ops.pop()
        add["graph_slots"]["outputs"]["output"] = "q"
        del graph.buffers["q_after_extra_bias"]
        graph.ops.insert(1, add)
    return graph


def prefix_graph(mask):
    prefix = projection_graph(2, mask)
    for port, source, count in (("k", "k_pos", KV_HEADS), ("v", "v", KV_HEADS)):
        elements = 2 * count * HEAD_DIM
        prefix.op(port + "_hm", "token_head_layout_checked", "layout_token_to_head_checked_f32",
                  {"input": source}, count * HEAD_DIM, {"input_elements": elements, "output_elements": elements,
                                               "tokens": 2, "heads": count, "head_dim": HEAD_DIM},
                  T=2, H=count, D=HEAD_DIM)
    for port in "kv":
        prefix.buffers["cache_" + port] = {"shape": [KV_HEADS, CAPACITY, HEAD_DIM]}
    cache = {name: "external:" + name for name in ("cache_k", "cache_v")}
    prefix.ops.append({
        "id": "seed", "op": "kv_cache_seed_checked", "kernel": "kv_cache_seed_checked_f32",
        "returns_status": True, "graph_slots": {"inputs": {"k": "k_hm", "v": "v_hm", **cache},
                                                 "outputs": cache},
        "params": {"KV": KV_HEADS, "T": 2, "S": CAPACITY, "D": HEAD_DIM, "call_constants": {
            "k_elements": 2 * KV_HEADS * HEAD_DIM, "v_elements": 2 * KV_HEADS * HEAD_DIM, "tokens": 2, "kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM, "cache_capacity": CAPACITY, "k_cache_elements": KV_HEADS * CAPACITY * HEAD_DIM,
            "v_cache_elements": KV_HEADS * CAPACITY * HEAD_DIM}},
    })
    prefix.buffers["ranges"] = {"shape": [2, 4]}
    prefix.op("out", "attention_ranges_checked", "attention_ranges_checked_f32",
              {"query": "q_pos", "key": "k_pos", "value": "v", "ranges": "external:ranges"}, WIDTH,
              {"query_elements": 2 * WIDTH, "key_elements": 2 * KV_HEADS * HEAD_DIM, "value_elements": 2 * KV_HEADS * HEAD_DIM,
               "range_elements": 8, "output_elements": 2 * WIDTH, "scratch_elements": 2 * WIDTH + 2,
               "query_tokens": 2, "memory_tokens": 2, "heads": HEADS, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM},
              Q=2, S=2, H=HEADS, G=KV_HEADS, D=HEAD_DIM, X=2 * WIDTH + 2, scale=HEAD_DIM ** -0.5)
    return prefix


def replay_projection_cache(tmp_path, mask, mutation=None):
    """Exercise each bias mask through emitted C with separate query and KV heads."""
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    rng = np.random.default_rng(727)
    graph = decode_graph(mask, mutation)
    folder = tmp_path / "decode"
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

    def reference_row(x, position):
        expected = {}
        for port, rows in zip("qkv", (HEADS, KV_HEADS, KV_HEADS)):
            y = weights[port + ".weight"].astype(np.float64) @ x + weights.get(port + ".bias", 0)
            expected[port] = y.astype(np.float32).reshape(rows, HEAD_DIM)
        # Table column 0 rotates; column 1 leaves the tail pair unchanged.
        cosine = np.float32(np.cos(position))
        sine = np.float32(np.sin(position))
        for port in ("q", "k"):
            raw = expected[port]
            rotated = raw.copy()
            rotated[:, 0] = raw[:, 0] * cosine - raw[:, 1] * sine
            rotated[:, 1] = raw[:, 1] * cosine + raw[:, 0] * sine
            expected[port + "_pos"] = rotated
        return expected

    def check_output(actual, steps):
        for head in range(HEADS):
            group = head // (HEADS // KV_HEADS)
            keys = np.stack([step["k_pos"][group] for step in steps]).astype(np.float64)
            values = np.stack([step["v"][group] for step in steps])
            scores = keys @ steps[-1]["q_pos"][head] / np.sqrt(HEAD_DIM)
            probs = np.exp(scores - scores.max())
            np.testing.assert_allclose(actual[head], (probs / probs.sum()) @ values, atol=3e-6, rtol=2e-6)

    # Seed a two-token prefix through a separately generated entry. The caller
    # transfers the two declared state buffers into the decode entry's arena.
    prefix = prefix_graph(mask)
    folder = tmp_path / "prefix"
    folder.mkdir()
    config = {"num_layers": 1, "embed_dim": WIDTH, "num_heads": HEADS, "num_kv_heads": KV_HEADS,
              "head_dim": HEAD_DIM, "intermediate_size": WIDTH, "context_length": 2, "max_seq_len": 2,
              "activation_buffer_dtypes": {"ranges": "i32"}}
    seed, seed_arena, seed_view, _ = compile_checked_weight_graph(
        folder, prefix.finish().circuit, weights, prefix.weights, source_config=config)
    inputs = rng.normal(size=(2, WIDTH)).astype(np.float32)
    seed_view("ranges", np.int32)[:] = [[0, 1, 1, 1], [0, 2, 2, 2]]
    seed_view("input")[:] = inputs
    seed_view("cosine")[:] = [[1, 1], [np.cos(1), 1]]
    seed_view("sine")[:] = [[0, 0], [np.sin(1), 0]]
    history[0] = [reference_row(x, pos) for pos, x in enumerate(inputs)]
    for name in ("cache_k", "cache_v"):
        seed_view(name)[:] = -91
    assert seed(seed_arena, len(seed_arena)) == 0
    for position in range(2):
        check_output(seed_view("out")[position].reshape(HEADS, HEAD_DIM), history[0][:position + 1])
    # Limit the second query to its own row; the KV seed must still retain both rows.
    seed_view("ranges", np.int32)[1] = [1, 2, 2, 2]
    assert seed(seed_arena, len(seed_arena)) == 0
    check_output(seed_view("out")[1].reshape(HEADS, HEAD_DIM), history[0][1:])
    for name, role in (("cache_k", "k_pos"), ("cache_v", "v")):
        stored = seed_view(name)
        np.testing.assert_array_equal(stored[:, :2], np.stack([row[role] for row in history[0]], axis=1))
        np.testing.assert_array_equal(stored[:, 2:], -91)
        slot_view(0, name)[:] = stored
    for slot, position in ((0, 2), (1, 0), (1, 1), (1, 0), (0, 3)):
        if position == 0 and history[slot]:
            before = {p: slot_view(slot, "cache_" + p).copy() for p in "kv"}
            slot_view(slot, "position_in", np.int32)[:] = CAPACITY
            assert run(slots[slot], len(arena)) != 0
            for port in "kv":
                np.testing.assert_array_equal(slot_view(slot, "cache_" + port), before[port])
        if position == 0:
            history[slot].clear()
        parked = bytes(slots[1-slot])
        x = rng.normal(size=WIDTH).astype(np.float32)
        slot_view(slot, "input")[:] = x
        slot_view(slot, "position_in", np.int32)[:] = position
        expected = reference_row(x, position)
        angle = [position, position if mutation == "extra_pair" else 0]
        slot_view(slot, "cosine")[:] = np.cos(angle)
        slot_view(slot, "sine")[:] = np.sin(angle)
        if mutation == "previous_position" and position:
            slot_view(slot, "position_in", np.int32)[:] = position - 1
        if mutation == "duplicate_bias":
            slot_view(slot, "extra_bias")[:] = weights["q.bias"]
        history[slot].append(expected)
        caches = {}
        for port in "kv":
            cache = slot_view(slot, "cache_" + port).copy()
            cache[:, position] = expected["k_pos" if port == "k" else "v"]
            caches[port] = cache
        assert run(slots[slot], len(arena)) == 0
        assert bytes(slots[1-slot]) == parked
        for port in ("q", "k", "v", "q_pos", "k_pos"):
            np.testing.assert_array_equal(slot_view(slot, port).reshape(expected[port].shape), expected[port],
                                              err_msg="boundary " + port + " output")
        for port in "kv":
            np.testing.assert_array_equal(slot_view(slot, "cache_" + port), caches[port],
                                          err_msg="boundary cache_" + port + " output")
        check_output(slot_view(slot, "out"), history[slot])



@pytest.mark.parametrize("mask", list(product((False, True), repeat=3)))
def test_generated_projection_cache_and_attention(tmp_path, mask):
    replay_projection_cache(tmp_path, mask)


@pytest.mark.parametrize(("mutation", "boundary"), [
    ("swap_kv", "k"), ("duplicate_bias", "q"),
    ("extra_pair", "q_pos"), ("previous_position", "cache_k"),
])
def test_attention_replay_detects_first_wrong_boundary(tmp_path, mutation, boundary):
    with pytest.raises(AssertionError, match="boundary " + boundary + " output"):
        replay_projection_cache(tmp_path, (True, True, True), mutation)


if __name__ == "__main__":
    unittest.main()
