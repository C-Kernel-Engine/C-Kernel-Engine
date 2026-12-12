import ctypes
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_v8_inkling2_routed_moe import pack_quant
from version.v8.scripts import replay_inkling2_text_loop_v8 as replay
from version.v8.scripts.build_inkling2_decoder_block_v8 import first_block_weights
from version.v8.scripts.build_inkling2_text_loop_v8 import resident_text_loop, text_token_loop
from version.v8.scripts.checked_execution_exports_v8 import load_exports
from version.v8.scripts.replay_inkling2_text_loop_v8 import capture_layer_rows, compare_oracle_row
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


CONFIG = {
    "num_hidden_layers": 24, "n_layers_per_attn_res_block": 6,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 4, "is_varloop": False},
    "local_layer_ids": [i for i in range(24) if i % 6 != 5],
    "hidden_size": 32, "n_routed_experts": 4, "num_experts_per_tok": 2, "intermediate_size": 32,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
    "swa_num_attention_heads": 2, "swa_num_key_value_heads": 1, "swa_head_dim": 16,
    "d_rel": 2, "rel_extent": 3, "sliding_window_size": 4, "sconv_kernel_size": 4,
    "vocab_size": 24, "final_logit_softcapping": 30.0,
    "rms_norm_eps": 1e-6, "log_scaling_n_floor": 2, "log_scaling_alpha": .1,
}


class InklingTextLoopTests(unittest.TestCase):
    def test_base_rejects_other_formats_and_configs_before_opening_weights(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text("{}")
            output = root / "output"
            args = ["replay", "--checkpoint", "base", "--gguf", str(root / "missing.gguf"),
                    "--config", str(config), "--tokens-file", str(root / "missing.ids"), "--output", str(output)]
            for extra in ([], ["--weight-format", "q4_k_m"]):
                with self.subTest(extra=extra), patch("sys.argv", args + extra):
                    with self.assertRaises(SystemExit) as error:
                        replay.main()
                    self.assertEqual(error.exception.code, 2)
                    self.assertFalse(output.exists())

    def test_base_checks_weight_identity_and_uses_the_publisher_eos(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text(json.dumps({"text_config": {"unpadded_vocab_size": 24}, "eos_token_id": 7}))
            tokens = root / "prompt.ids"
            tokens.write_text("5 11\n")
            gguf = root / "base.gguf"
            gguf.write_bytes(b"test")
            output = root / "output"
            args = ["replay", "--checkpoint", "base", "--gguf", str(gguf), "--config", str(config),
                    "--tokens-file", str(tokens), "--context-capacity", "4", "--chunk-tokens", "2",
                    "--greedy-tokens", "2", "--stop-id", "9", "--output", str(output)]
            with (
                patch("sys.argv", args),
                patch.object(replay, "BASE_CONFIG_SHA256", hashlib.sha256(config.read_bytes()).hexdigest()),
                patch.object(replay, "BASE_Q8_BYTES", 4),
                patch.object(replay, "read_gguf_header") as read_header,
            ):
                with self.assertRaisesRegex(ValueError, "bytes differ from the pinned artifact"):
                    replay.main()
                read_header.assert_not_called()

            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["checkpoint"], "base")
            self.assertEqual(report["publisher_revision"], replay.BASE_CONFIG_REVISION)
            self.assertEqual(report["gguf_revision"], replay.BASE_Q8_REVISION)
            self.assertEqual(report["stop_ids"], [7, 9])

    def test_native_full_schedule_split_equivalence(self):
        rng = np.random.default_rng(516)
        ids = np.array([5, 11, 3, 14, 5], dtype=np.int32)
        views = {}
        with TemporaryDirectory() as directory:
            for label, count in (("split", 2), ("last", 2), ("full", 5)):
                graph = (text_token_loop(CONFIG, count, f64_norm_sum=True, reference_moe=True, fp32_static_conv=True) if label == "full"
                         else resident_text_loop(CONFIG, count, 6, f64_norm_sum=True,
                                                 last_prefill_logit=label == "last", reference_moe=True, fp32_static_conv=True))
                specs = first_block_weights(graph)
                if label == "split":
                    weights = {
                        name: pack_quant(rng.integers(-2, 3, shape, dtype=np.int8), "q8_0")
                        if dtype == "Q8_0" else rng.normal(.05, .2, shape).astype(np.float32)
                        for name, (shape, dtype) in specs.items()
                    }
                    schedule = graph["contract"]["runtime_invariants"]["layer_schedule"]
                    self.assertEqual(len(schedule), 48)
                    self.assertEqual(len({x["state_slot"] for x in schedule}), 48)
                    self.assertEqual(len({x["weight_layer"] for x in schedule}), 24)

                folder = Path(directory) / label
                folder.mkdir()
                _, arena, view, lib = compile_checked_weight_graph(
                    folder, graph, weights, specs, openmp=label == "last")
                if label == "last":
                    lib.omp_set_dynamic(0)
                    lib.omp_set_num_threads(2)
                exports = load_exports(folder, lib)
                self.assertEqual(exports["properties"]["supports_explicit_position"], label != "full")
                self.assertEqual(exports["ports"]["prefill_token_ids"]["dtype"], "i32")
                logit_rows = 1 if label == "last" else count
                self.assertEqual(exports["ports"]["prefill_logits"]["shape"], [logit_rows, CONFIG["vocab_size"]])
                self.assertEqual(exports["properties"]["expert_accumulation"], "router_slot")
                self.assertEqual(exports["properties"]["static_conv_accumulator"], "fp32")
                self.assertEqual(exports["properties"]["prefill_logits"],
                                 "last_row" if label == "last" else "all_rows")
                for layer in range(CONFIG["num_hidden_layers"]):
                    view(f"router_bias_{layer}")[:] = [-.02, .04, .08, .01]
                view("expert_slots", np.int32)[:] = np.arange(CONFIG["n_routed_experts"])

                def run(phase, rows, expected=0, position=None):
                    if position is not None:
                        view(f"{phase}_request_position", np.int32)[:] = position
                    view(f"{phase}_token_ids", np.int32)[:] = rows
                    fn = getattr(lib, exports["entries"][phase])
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                    fn.restype = ctypes.c_int
                    self.assertEqual(fn(arena, len(arena)), expected)

                if label == "full":
                    invalid = ids.copy()
                    invalid[-1] = CONFIG["vocab_size"]
                    run("prefill", invalid, expected=-3)
                    np.testing.assert_array_equal(view("cache_k_0"), 0)
                    np.testing.assert_array_equal(view("prefill_logits"), 0)
                if label != "full":
                    run("prefill", ids[:count], position=0)
                    initial = view("prefill_logits").copy()
                    history = view("history_attn_post_conv_0").copy()
                    run("prefill", ids[count:4], expected=-2, position=5)
                    np.testing.assert_array_equal(view("history_attn_post_conv_0"), history)
                    np.testing.assert_array_equal(view("prefill_logits"), initial)
                    run("prefill", ids[count:4], position=2)
                    continuation = view("prefill_logits").copy()
                    run("append", ids[4:], position=4)
                    if label == "split":
                        first, second = initial, continuation
                    else:
                        np.testing.assert_array_equal(initial[0].view("u4"), first[-1].view("u4"))
                        np.testing.assert_array_equal(continuation[0].view("u4"), second[-1].view("u4"))
                        archive = folder / "xray"
                        capture_layer_rows(archive, graph, view, "append", 4, 0)
                        index = json.loads((archive / "index.json").read_text())
                        self.assertEqual(index["position"], 4)
                        self.assertEqual([row["state_slot"] for row in index["checkpoints"]],
                                         [row["state_slot"] for row in schedule])
                        row = index["checkpoints"][18]
                        self.assertEqual(row["state_slot"], 24)
                        np.testing.assert_array_equal(
                            np.fromfile(archive / row["filename"], dtype="<f4"),
                            view(row["tensor"])[0])
                else:
                    run("prefill", ids)
                    embedding = view("prefill_embeddings")
                    mean = (np.sum(embedding * embedding, axis=1, dtype=np.float64) / 32).astype(np.float32)
                    scale = np.float32(1) / np.sqrt(mean + np.float32(CONFIG["rms_norm_eps"]))
                    norm = embedding * scale[:, None] * weights["token_embd_norm.weight"]
                    np.testing.assert_array_equal(view("prefill_hidden"), norm)
                views[label] = view

            split, full = views["split"], views["full"]
            actual = np.concatenate((first, second, split("append_logits")))
            self.assertTrue(np.isfinite(actual).all())
            self.assertGreater(float(np.max(np.abs(actual))), .05)
            self.assertEqual(actual.shape, (5, CONFIG["vocab_size"]))
            np.testing.assert_allclose(actual, 30 * np.tanh(full("prefill_raw_logits") / 30), atol=1e-6)
            np.testing.assert_array_equal(actual, full("prefill_logits"))
            last = views["last"]
            np.testing.assert_array_equal(last("append_logits"), split("append_logits"))
            for slot in range(48):
                for kind in ("k", "v"):
                    name = f"cache_{kind}_{slot}"
                    np.testing.assert_array_equal(split(name)[:, :5, :], full(name)[:, :5, :], err_msg=name)
                    np.testing.assert_array_equal(last(name), split(name), err_msg=name)
                for kind in ("k", "v", "attn_post_conv", "ffn_post_conv"):
                    name = f"history_{kind}_{slot}"
                    np.testing.assert_array_equal(split(name), full(name), err_msg=name)
                    np.testing.assert_array_equal(last(name), split(name), err_msg=name)
            self.assertFalse(np.array_equal(full("cache_k_6"), full("cache_k_24")))
            self.assertFalse(np.array_equal(full("cache_k_24"), full("cache_k_36")))


    def test_generated_prefill_and_decode_at_32k_and_64k_positions(self):
        """Compare generated schedules around both long-context boundaries."""
        rng = np.random.default_rng(901)
        capacity = 65538
        graph = resident_text_loop(CONFIG, 2, capacity, f64_norm_sum=True, parallel_decode_experts=True)
        specs = first_block_weights(graph)
        weights = {
            name: pack_quant(rng.integers(-3, 4, shape, dtype=np.int8), "q8_0")
            if dtype == "Q8_0" else rng.normal(.02, .15, shape).astype(np.float32)
            for name, (shape, dtype) in specs.items()
        }
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            _, arena, view, lib = compile_checked_weight_graph(folder, graph, weights, specs, openmp=True)
            exports = load_exports(folder, lib)
            lib.omp_set_dynamic(0)
            lib.omp_set_num_threads(2)
            self.assertEqual(exports["properties"]["context_capacity"], capacity)
            self.assertTrue(exports["properties"]["parallel_decode_experts"])

            for layer in range(CONFIG["num_hidden_layers"]):
                view(f"router_bias_{layer}")[:] = [-.02, .04, .08, .01]
            view("expert_slots", np.int32)[:] = np.arange(CONFIG["n_routed_experts"])
            caches = [view(f"cache_{kind}_{slot}") for slot in range(48) for kind in ("k", "v")]
            histories = [view(f"history_{kind}_{slot}") for slot in range(48)
                         for kind in ("k", "v", "attn_post_conv", "ffn_post_conv")]
            initial_histories = [rng.normal(0, .1, region.shape).astype("f4") for region in histories]
            for position in (32766, 65534):
                with self.subTest(position=position):
                    for cache in caches:
                        cache.fill(0)
                        for index in (0, position - 4, position - 1):
                            cache[:, index] = rng.normal(0, .1, cache[:, index].shape)
                    cache_prefix = [hashlib.sha256(cache[:, :position]).digest() for cache in caches]

                    def restore_seed():
                        for cache in caches:
                            cache[:, position:] = np.nan
                        for region, initial in zip(histories, initial_histories):
                            region[:] = initial

                    def run(phase, tokens, start, expected_status=0):
                        view(f"{phase}_request_position", np.int32)[:] = start
                        view(f"{phase}_token_ids", np.int32)[:] = tokens
                        native = getattr(lib, exports["entries"][phase])
                        native.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                        native.restype = ctypes.c_int
                        self.assertEqual(native(arena, len(arena)), expected_status)
                        return view(f"{phase}_logits").copy()

                    def state():
                        return [hashlib.sha256(cache[:, position:]).digest() for cache in caches] + [
                            region.tobytes() for region in histories]

                    ids = [5, 11, 3, 14]
                    restore_seed()
                    prefill = run("prefill", ids[:2], position)
                    expected = np.concatenate((prefill, run("append", ids[2:3], position + 2),
                                               run("append", ids[3:], position + 3)))
                    expected_state = state()
                    self.assertTrue(np.isfinite(expected).all())
                    self.assertGreater(float(np.max(np.abs(expected))), .01)

                    restore_seed()
                    single = np.concatenate([run("append", [token], position + i) for i, token in enumerate(ids)])
                    np.testing.assert_array_equal(single.view("u4"), expected.view("u4"))
                    np.testing.assert_array_equal(run("append", [5], capacity, -1).view("u4"),
                                                  expected[-1:].view("u4"))
                    self.assertEqual(state(), expected_state)
                    restore_seed()
                    lib.omp_set_num_threads(1)
                    serial = np.concatenate([run("append", [token], position + i) for i, token in enumerate(ids)])
                    lib.omp_set_num_threads(2)
                    np.testing.assert_array_equal(serial.view("u4"), expected.view("u4"))
                    self.assertEqual(state(), expected_state)
                    for cache, prior in zip(caches, cache_prefix):
                        self.assertEqual(hashlib.sha256(cache[:, :position]).digest(), prior)

    def test_circular_sliding_preserves_logits_and_visible_state_over_wraps(self):
        rng = np.random.default_rng(1674)
        config = {**CONFIG, "sliding_window_size": 9}
        graph = resident_text_loop(config, 2, 25)
        specs = first_block_weights(graph)
        weights = {
            name: pack_quant(rng.integers(-3, 4, shape, dtype=np.int8), "q8_0")
            if dtype == "Q8_0" else rng.normal(.025, .18, shape).astype("f4")
            for name, (shape, dtype) in specs.items()
        }
        with TemporaryDirectory() as temp:
            runners = {}
            for circular in (False, True):
                folder = Path(temp) / ("ring" if circular else "linear")
                folder.mkdir()
                graph = resident_text_loop(config, 2, 25, circular_sliding=circular)
                _, arena, view, library = compile_checked_weight_graph(folder, graph, weights, specs)
                bindings = load_exports(folder, library)
                for layer in range(config["num_hidden_layers"]):
                    view(f"router_bias_{layer}")[:] = [-.02, .04, .08, .01]
                view("expert_slots", np.int32)[:] = np.arange(config["n_routed_experts"])
                for slot in range(48):
                    for kind in ("k", "v"):
                        view(f"cache_{kind}_{slot}").fill(np.nan)
                functions = {phase: getattr(library, name) for phase, name in bindings["entries"].items()}
                for function in functions.values():
                    function.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                    function.restype = ctypes.c_int
                runners[circular] = arena, view, functions, bindings["properties"]["circular_sliding_slots"]

            linear, ring = runners[False], runners[True]
            self.assertEqual(ring[3]["0"], 10)
            self.assertNotIn("5", ring[3])
            ids = rng.integers(config["vocab_size"], size=25, dtype=np.int32)
            position = 0
            for length in (2, 2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 1, 2, 1, 1):
                phase = "prefill" if length == 2 else "append"
                outputs = []
                for arena, view, functions, _ in (linear, ring):
                    view(f"{phase}_request_position", np.int32)[:] = position
                    view(f"{phase}_token_ids", np.int32)[:] = ids[position:position + length]
                    self.assertEqual(functions[phase](arena, len(arena)), 0)
                    outputs.append(view(f"{phase}_logits").copy())
                self.assertTrue(np.isfinite(outputs[0]).all())
                np.testing.assert_array_equal(outputs[0].view("u4"), outputs[1].view("u4"))
                position += length
                for slot in range(48):
                    bounded = ring[3].get(str(slot))
                    for kind in ("k", "v"):
                        name = f"cache_{kind}_{slot}"
                        first = max(0, position - config["sliding_window_size"]) if bounded else 0
                        logical = np.arange(first, position)
                        physical = logical % bounded if bounded else logical
                        expected, actual = linear[1](name)[:, logical], ring[1](name)[:, physical]
                        np.testing.assert_array_equal(expected.view("u4"), actual.view("u4"), err_msg=name)
                    for kind in ("k", "v", "attn_post_conv", "ffn_post_conv"):
                        name = f"history_{kind}_{slot}"
                        np.testing.assert_array_equal(linear[1](name).view("u4"), ring[1](name).view("u4"))

            self.assertEqual(position, 25)
            arena, view, functions, _ = ring
            before = view("cache_k_0").tobytes()
            view("append_request_position", np.int32)[:] = position
            self.assertEqual(functions["append"](arena, len(arena)), -1)
            self.assertEqual(view("cache_k_0").tobytes(), before)

    def test_128_row_prefill_matches_two_64_row_calls_and_decode(self):
        rng = np.random.default_rng(1644)
        context = 144
        ids = rng.integers(CONFIG["vocab_size"], size=129, dtype=np.int32)
        graph = resident_text_loop(CONFIG, 128, context, last_prefill_logit=True, circular_sliding=True)
        specs = first_block_weights(graph)
        weights = {
            name: pack_quant(rng.integers(-3, 4, shape, dtype=np.int8), "q8_0")
            if dtype == "Q8_0" else rng.normal(.01, .2, shape).astype("f4")
            for name, (shape, dtype) in specs.items()
        }
        with self.assertRaisesRegex(ValueError, "fixed token rows"):
            resident_text_loop(CONFIG, 129, context)
        results = []
        states = []
        with TemporaryDirectory() as temp:
            for chunk in (64, 128):
                folder = Path(temp) / str(chunk)
                folder.mkdir()
                graph = resident_text_loop(CONFIG, chunk, context, last_prefill_logit=True, circular_sliding=True)
                _, arena, view, library = compile_checked_weight_graph(
                    folder, graph, weights, specs, extra_exports=("ck_set_num_threads",),
                )
                library.ck_set_num_threads(2)
                bindings = load_exports(folder, library)
                rings = bindings["properties"]["circular_sliding_slots"]
                self.assertEqual(rings["0"], CONFIG["sliding_window_size"] + chunk - 1)
                for layer in range(CONFIG["num_hidden_layers"]):
                    view(f"router_bias_{layer}")[:] = [-.03, .07, .09, .01]
                view("expert_slots", np.int32)[:] = np.arange(CONFIG["n_routed_experts"])
                for phase, position, count in ([("prefill", pos, chunk) for pos in range(0, 128, chunk)]
                                               + [("append", 128, 1)]):
                    call = getattr(library, bindings["entries"][phase])
                    call.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                    call.restype = ctypes.c_int
                    view(f"{phase}_request_position", np.int32)[:] = position
                    view(f"{phase}_token_ids", np.int32)[:] = ids[position:position + count]
                    self.assertEqual(call(arena, len(arena)), 0)
                    if position + count >= 128:
                        results.append(view(f"{phase}_logits").copy())
                state = {}
                for slot in range(48):
                    ring = rings.get(str(slot))
                    for kind in ("cache_k", "cache_v"):
                        name = f"{kind}_{slot}"
                        logical = np.arange(len(ids) - CONFIG["sliding_window_size"] if ring else 0, len(ids))
                        physical = logical % ring if ring else logical
                        state[name] = view(name)[:, physical].tobytes()
                    for kind in ("history_k", "history_v", "history_attn_post_conv", "history_ffn_post_conv"):
                        name = f"{kind}_{slot}"
                        state[name] = view(name).tobytes()
                states.append(state)
        for baseline, candidate in zip(results[:2], results[2:]):
            self.assertTrue(np.isfinite(baseline).all())
            self.assertGreater(float(np.abs(baseline).max()), 0.01)
            np.testing.assert_array_equal(baseline.view("u4"), candidate.view("u4"))
        self.assertEqual(states[0], states[1])

    def test_oracle_comparison_rejects_equal_argmax_with_different_logits(self):
        native = np.array([0.0, 2.0, -1.0], dtype="<f4")
        self.assertEqual(compare_oracle_row(native, native.copy(), 32767, "prefill")["status"], "PASS")
        oracle = native.copy()
        oracle[-1] = -.75
        row = compare_oracle_row(native, oracle, 32768, "decode")
        self.assertEqual(row["native_argmax"], row["oracle_argmax"])
        self.assertEqual(row["status"], "FAIL")
        self.assertEqual(row["first_different_index"], 2)


if __name__ == "__main__":
    unittest.main()
