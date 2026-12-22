#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

if __package__:
    from .v8_diagnostic_import import load_module
else:
    from v8_diagnostic_import import load_module


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "version" / "v8" / "scripts"
PROFILE = ROOT / "version" / "v8" / "parity_profiles" / "qwen3vl_llamacpp_q8_v1.json"
COHERE_PROFILE = ROOT / "version" / "v8" / "parity_profiles" / "cohere_compass_pytorch_bf16_v1.json"


import sys
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

frontend = load_module("xray_vision_parity_v8_test", SCRIPTS / "xray_vision_parity_v8.py")
llama = load_module("xray_qwen3vl_llamacpp_v8_test", SCRIPTS / "xray_qwen3vl_llamacpp_v8.py")
capture = load_module("activation_parity_qwen3vl_mmproj_v8_test_interface", SCRIPTS / "activation_parity_qwen3vl_mmproj_v8.py")
xray = load_module("xray_numerical_parity_v8_test_interface", SCRIPTS / "xray_numerical_parity_v8.py")
torch_compare = load_module(
    "compare_qwen3vl_bf16_vision_hidden_v8_test_interface",
    SCRIPTS / "compare_qwen3vl_bf16_vision_hidden_v8.py",
)
torch_adapter = load_module(
    "xray_qwen3vl_bf16_v8_test_interface",
    SCRIPTS / "xray_qwen3vl_bf16_v8.py",
)


class XRayVisionInterfaceTests(unittest.TestCase):
    def test_capture_image_uses_rectangular_geometry_and_source_config(self) -> None:
        config = {
            "image_height": 256,
            "image_width": 512,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.25, 0.25, 0.25],
            "image_resize_algorithm": "bicubic",
            "image_resize_padding": "center_ceil",
        }
        image = ROOT / "version" / "v8" / "test_assets" / "v8_ocr_table.ppm"
        report, interleaved, planar = capture._prepare_capture_image(config, image, "gradient")
        self.assertEqual(report["source_image_size"], [512, 256])
        self.assertEqual(len(interleaved), 512 * 256 * 3)
        self.assertEqual(len(planar), len(interleaved))
        with mock.patch.object(capture.npv8, "_load_image_file", wraps=capture.npv8._load_image_file) as loader:
            capture._prepare_capture_image(config, image, "gradient")
            loader.assert_called_once_with(image.resolve(), 256, 512, config)

    def test_vision_make_target_separates_oracle_and_worker_counts(self):
        import subprocess

        for strict in (0, 1):
            output = subprocess.check_output(
                ["make", "--no-print-directory", "xray-vision-parity", "BACKEND=llamacpp",
                 "GGUF=projector.gguf", "PYTHON=echo", "CK_NUM_THREADS=4",
                 f"REQUIRE_EXACT_REPLAY={strict}"],
                cwd=ROOT, text=True,
                env={k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MAKELEVEL", "MFLAGS")},
            )
            tokens = output.split()
            self.assertEqual(tokens[tokens.index("--threads") + 1], "1")
            self.assertEqual(tokens[tokens.index("--ck-threads") + 1], "4")
            self.assertEqual("--require-exact-replay" in tokens, bool(strict))

    def test_frontend_dispatches_llamacpp_without_owning_backend_arguments(self) -> None:
        with mock.patch.object(frontend.llamacpp_adapter, "main", return_value=7) as adapter:
            result = frontend.dispatch(["--backend", "llamacpp", "--gguf", "model.gguf"])
        self.assertEqual(result, 7)
        adapter.assert_called_once_with(["--gguf", "model.gguf"])

    def test_frontend_dispatches_pytorch_without_owning_backend_arguments(self) -> None:
        with mock.patch.object(frontend.pytorch_adapter, "main", return_value=0) as adapter:
            result = frontend.dispatch(["--backend", "pytorch", "--checkpoint", "model"])
        self.assertEqual(result, 0)
        adapter.assert_called_once_with(["--checkpoint", "model"])

    def test_frontend_dispatches_cohere_compass_pytorch(self) -> None:
        with mock.patch.object(frontend.cohere_pytorch_adapter, "main", return_value=0) as adapter:
            result = frontend.dispatch(
                ["--model", "cohere_compass", "--backend", "pytorch", "--checkpoint", "model"]
            )
        self.assertEqual(result, 0)
        adapter.assert_called_once_with(["--checkpoint", "model"])

    def test_llama_profile_is_schema_valid(self) -> None:
        profile = xray.load_json(PROFILE)
        xray.validate(profile, xray.PROFILE_SCHEMA, "llama profile")
        self.assertEqual(profile["backend"], "llamacpp")

    def test_attention_captures_declare_token_head_channel_order(self) -> None:
        mappings = xray.load_json(PROFILE)["backend_mappings"]
        for name in (
            "q.pre_rope", "k.pre_rope", "v.output", "q.post_rope",
            "k.post_rope", "attention.output",
        ):
            with self.subTest(name=name):
                mapping = mappings[f"vision.layer.{{layer}}.{name}"]
                self.assertEqual(mapping["logical_layout"], "token_major")
                self.assertEqual(mapping["axis_names"], ["token", "head", "channel"])

    def test_cohere_compass_profile_is_schema_valid(self) -> None:
        profile = xray.load_json(COHERE_PROFILE)
        xray.validate(profile, xray.PROFILE_SCHEMA, "Cohere Compass profile")
        self.assertEqual(profile["backend"], "pytorch")
        self.assertEqual(profile["observed_storage"]["default"], "bf16")
        self.assertIn(
            "vision.layer.16.output->vision.layer.24.output",
            profile["interval_expansions"],
        )
        self.assertIn(
            "vision.layer.24.output->vision.layer.26.output",
            profile["interval_expansions"],
        )

    def test_pytorch_capture_uses_isolated_oracle_runtime(self) -> None:
        args = argparse.Namespace(
            oracle_python="/opt/oracle/bin/python",
            oracle_pythonpath=[Path("/opt/transformers/src"), Path("/opt/oracle/deps")],
            capture_script=Path("capture.py"),
            checkpoint=Path("checkpoint"),
            runtime_dir=Path("runtime"),
            weights_bump=Path("weights.bump"),
            image=Path("image.jpg"),
            threads=16,
            attn_implementation="sdpa",
            architecture="cohere_compass",
            model_so_name="libencoder_v8.so",
        )
        command = torch_adapter._capture_command(args, [], Path("round"))
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/existing"}, clear=False):
            environment = torch_adapter._capture_environment(args)

        self.assertEqual(command[0], "/opt/oracle/bin/python")
        self.assertEqual(
            environment["PYTHONPATH"],
            os.pathsep.join(["/opt/transformers/src", "/opt/oracle/deps", "/existing"]),
        )
        self.assertEqual(environment["OMP_NUM_THREADS"], "16")

    def test_layer_input_selector_resolves_to_its_declared_producer(self) -> None:
        self.assertEqual(
            torch_compare._ck_semantic_selector("layer_input@0"),
            ("vision_position_embeddings", None),
        )
        self.assertEqual(
            torch_compare._ck_semantic_selector("layer_input@9"),
            ("layer_out", 8),
        )
        self.assertEqual(torch_compare._ck_semantic_selector("q_proj@3"), ("q_proj", 3))

    def test_legacy_results_are_reordered_by_semantic_circuit_position(self) -> None:
        profile = xray.load_json(PROFILE)
        report = {
            "results": [
                {"layer": 0, "op": "kcur_rope", "status": "FAIL", "max_abs_diff": 0.2},
                {"layer": 0, "op": "q_proj", "status": "FAIL", "max_abs_diff": 0.1},
                {"layer": 0, "op": "ln1", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": -1, "op": "patch_bias", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": -1, "op": "inp_pos_emb", "status": "PASS", "max_abs_diff": 0.0},
            ]
        }
        result = llama.normalize_capture_report(report, profile, layer=0)
        self.assertEqual(result["last_passing_checkpoint"], "vision.layer.0.norm1.output")
        self.assertEqual(result["first_divergence"]["checkpoint_id"], "vision.layer.0.q.pre_rope")
        self.assertEqual(
            result["first_divergence"]["classification"],
            "OBSERVED_DIVERGENCE",
        )
        self.assertEqual(result["first_divergence"]["attribution_status"], "unattributed")
        self.assertEqual(result["first_divergence"]["fix_owner"], "exact_input_control")
        self.assertEqual(result["next_plan"]["status"], "first_observed_comparable_divergence")

    def test_profile_matches_names_emitted_by_capture_reader(self) -> None:
        from parity_test_v8 import _normalize_layer_and_op

        profile = xray.load_json(PROFILE)
        for layer in (0, 3):
            rows = []
            for _, mapping in llama._active_checkpoints(profile, layer):
                index, op = _normalize_layer_and_op(
                    mapping.get("result_layer", layer), mapping["capture_tensor"]
                )
                rows.append({"layer": index, "op": op, "status": "PASS", "max_abs_diff": 0.0})
            result = llama.normalize_capture_report({"results": rows}, profile, layer=layer)
            self.assertEqual(result["status"], "pass", result["first_incomplete_capture"])
            self.assertEqual(len(result["comparisons"]), len(rows))
            rows[:] = [row for row in rows if row["op"] != "down_proj"]
            missing = llama.normalize_capture_report({"results": rows}, profile, layer=layer)
            self.assertEqual(missing["status"], "incomplete")

    def test_nonzero_passing_checkpoint_prevents_false_downstream_blame(self) -> None:
        profile = xray.load_json(PROFILE)
        report = {
            "results": [
                {"layer": -1, "op": "patch_bias", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": -1, "op": "inp_pos_emb", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": 0, "op": "ln1", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": 0, "op": "q_proj", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": 0, "op": "k_proj", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": 0, "op": "v_proj", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": 0, "op": "qcur_rope", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": 0, "op": "kcur_rope", "status": "PASS", "max_abs_diff": 0.0},
                {"layer": 0, "op": "kqv_out", "status": "PASS", "max_abs_diff": 1e-6},
                {"layer": 0, "op": "attn_out", "status": "FAIL", "max_abs_diff": 5e-4},
            ]
        }
        result = llama.normalize_capture_report(report, profile, layer=0, execution_mode="production")
        self.assertEqual(result["execution_mode"], "production")
        self.assertEqual(
            result["first_non_exact_checkpoint"]["checkpoint_id"],
            "vision.layer.0.attention.output",
        )
        self.assertEqual(
            result["first_divergence"]["classification"],
            "DOWNSTREAM_OR_PROPAGATED_DIVERGENCE",
        )
        failing_comparison = next(
            row for row in result["comparisons"] if row["status"] == "fail"
        )
        self.assertEqual(
            failing_comparison["classification"],
            "DOWNSTREAM_OR_PROPAGATED_DIVERGENCE",
        )
        self.assertEqual(result["first_divergence"]["fix_owner"], "exact_input_control")

    def test_unequal_capture_extents_are_not_numerical_divergence(self) -> None:
        profile = xray.load_json(PROFILE)
        rows = [
            {"layer": int(mapping.get("result_layer", 0)),
             "op": str(mapping["result_tensor"]), "status": "PASS", "max_abs_diff": 0.0}
            for _, mapping in llama._active_checkpoints(profile, 0)
        ]
        attention = next(row for row in rows if row["op"] == "kqv_out")
        attention.update({
            "status": "ERROR", "size_mismatch": True,
            "test_shape": [1152], "ref_shape": [2654208],
        })
        result = llama.normalize_capture_report({"results": rows}, profile, layer=0)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["first_divergence"])
        self.assertEqual(result["first_incomplete_capture"]["classification"], "INCOMPLETE_CAPTURE")
        self.assertEqual(result["first_incomplete_capture"]["capture_extents"], {
            "subject": [1152], "oracle": [2654208],
        })
        self.assertEqual(result["coverage_status"], "incomplete")
        self.assertEqual(result["next_plan"]["status"], "incomplete_capture")

    def test_incomplete_then_aligned_failure_preserves_both_without_origin_claim(self) -> None:
        profile = xray.load_json(PROFILE)
        rows = [
            {"layer": int(mapping.get("result_layer", 0)),
             "op": str(mapping["result_tensor"]), "status": "PASS", "max_abs_diff": 0.0}
            for _, mapping in llama._active_checkpoints(profile, 0)
        ]
        next(row for row in rows if row["op"] == "kqv_out").update({
            "status": "ERROR", "size_mismatch": True,
            "test_shape": [1152], "ref_shape": [2654208],
        })
        next(row for row in rows if row["op"] == "attn_out").update({
            "status": "FAIL", "max_abs_diff": 0.5,
        })
        result = llama.normalize_capture_report({"results": rows}, profile, layer=0)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["coverage_status"], "incomplete")
        self.assertEqual(result["first_incomplete_capture"]["classification"], "INCOMPLETE_CAPTURE")
        self.assertEqual(result["first_divergence"]["classification"], "OBSERVED_DIVERGENCE")
        self.assertEqual(result["first_divergence"]["metrics"]["max_abs"], 0.5)
        self.assertEqual(
            result["first_divergence"]["attribution_status"], "observed_after_incomplete_capture"
        )
        self.assertEqual(result["next_plan"]["status"], "first_observed_comparable_divergence")

    def test_missing_capture_then_aligned_failure_is_not_a_kernel_attribution(self) -> None:
        profile = xray.load_json(PROFILE)
        rows = [
            {"layer": int(mapping.get("result_layer", 0)),
             "op": str(mapping["result_tensor"]), "status": "PASS", "max_abs_diff": 0.0}
            for _, mapping in llama._active_checkpoints(profile, 0)
        ]
        next(row for row in rows if row["op"] == "q_proj").update({
            "status": "MISSING", "max_abs_diff": 1.7976931348623157e308,
        })
        next(row for row in rows if row["op"] == "k_proj").update({
            "status": "FAIL", "max_abs_diff": 0.5,
        })
        result = llama.normalize_capture_report({"results": rows}, profile, layer=0)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["coverage_status"], "incomplete")
        self.assertEqual(result["first_incomplete_capture"]["classification"], "MISSING_CHECKPOINT")
        self.assertIsNone(result["first_incomplete_capture"]["metrics"])
        self.assertEqual(result["first_divergence"]["classification"], "OBSERVED_DIVERGENCE")
        self.assertEqual(result["first_divergence"]["metrics"]["max_abs"], 0.5)
        self.assertEqual(result["next_plan"]["status"], "first_observed_comparable_divergence")

    def test_absent_required_checkpoint_is_incomplete_without_numerical_verdict(self) -> None:
        profile = xray.load_json(PROFILE)
        result = llama.normalize_capture_report({"results": []}, profile, layer=0)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["coverage_status"], "incomplete")
        self.assertIsNone(result["first_divergence"])
        self.assertEqual(result["first_incomplete_capture"]["classification"], "MISSING_CHECKPOINT")

    def test_incomplete_xray_report_is_non_passing_at_cli_boundary(self) -> None:
        with mock.patch.object(llama, "run", return_value={"status": "incomplete", "final_report": {}}):
            self.assertNotEqual(llama.main(["--gguf", "model.gguf"]), 0)

    def test_later_incomplete_capture_does_not_erase_prior_numerical_failure(self) -> None:
        profile = xray.load_json(PROFILE)
        rows = [
            {"layer": int(mapping.get("result_layer", 0)),
             "op": str(mapping["result_tensor"]), "status": "PASS", "max_abs_diff": 0.0}
            for _, mapping in llama._active_checkpoints(profile, 0)
        ]
        next(row for row in rows if row["op"] == "q_proj").update({
            "status": "FAIL", "max_abs_diff": 0.5,
        })
        next(row for row in rows if row["op"] == "kqv_out").update({
            "status": "ERROR", "size_mismatch": True,
            "test_shape": [1152], "ref_shape": [2654208],
        })
        result = llama.normalize_capture_report({"results": rows}, profile, layer=0)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["coverage_status"], "incomplete")
        self.assertEqual(
            result["first_divergence"]["classification"], "OBSERVED_DIVERGENCE"
        )
        self.assertEqual(result["first_divergence"]["attribution_status"], "unattributed")
        self.assertEqual(result["next_plan"]["status"], "first_observed_comparable_divergence")

    def test_capture_mode_controls_strict_parity_flag(self) -> None:
        profile = xray.load_json(PROFILE)
        base = {
            "gguf": Path("model.gguf"),
            "output_dir": Path("out"),
            "threads": 1,
            "ck_threads": 20,
            "layer": 0,
            "image": None,
            "image_mode": "gradient",
            "image_min_tokens": None,
            "image_max_tokens": 1024,
        }
        strict = llama._capture_args(
            argparse.Namespace(**base, execution_mode="strict"), profile, Path("report.json")
        )
        production = llama._capture_args(
            argparse.Namespace(**base, execution_mode="production"), profile, Path("report.json")
        )
        self.assertIn("--strict-parity", strict)
        self.assertNotIn("--strict-parity", production)
        self.assertEqual(strict[strict.index("--llama-flash-attn") + 1], "disabled")
        self.assertEqual(production[production.index("--llama-flash-attn") + 1], "enabled")
        self.assertEqual(strict[strict.index("--ck-dump-layer") + 1], "0")
        self.assertEqual(strict[strict.index("--threads") + 1], "1")
        self.assertEqual(strict[strict.index("--ck-threads") + 1], "20")

    def test_exact_llama_oracle_rejects_multiple_threads(self) -> None:
        args = argparse.Namespace(threads=20, allow_nondeterministic_oracle=False)
        with self.assertRaisesRegex(RuntimeError, "requires --threads 1"):
            llama._validate_oracle_execution(args)

    def test_nondeterministic_llama_oracle_requires_explicit_opt_in(self) -> None:
        args = argparse.Namespace(threads=20, allow_nondeterministic_oracle=True)
        result = llama._validate_oracle_execution(args)
        self.assertFalse(result["deterministic"])
        self.assertTrue(result["nondeterministic_opt_in"])

    def test_ck_capture_is_bounded_to_global_and_requested_layer(self) -> None:
        observed: dict[str, str | None] = {}

        def capture_environment(**_kwargs) -> None:
            observed["layer_filter"] = os.environ.get("CK_PARITY_LAYER_FILTER")

        with tempfile.TemporaryDirectory(prefix="cke_xray_layer_filter_") as td:
            with mock.patch.object(
                llama.capture_adapter.npv8,
                "_run_generated_encoder",
                side_effect=capture_environment,
            ):
                llama.capture_adapter._run_generated_encoder_with_dump(
                    model_so=Path("model.so"),
                    weights_bump=Path("weights.bump"),
                    manifest_map=Path("weights.map"),
                    layout_path=Path("layout.json"),
                    planar_image=[],
                    dump_dir=Path(td),
                    strict_parity=False,
                    strict_dump_layer=None,
                    dump_layer=26,
                    ck_stop_op=None,
                    dump_names="ln1,layer_out",
                )

        self.assertEqual(observed["layer_filter"], "-1,26")
        self.assertNotIn("CK_PARITY_LAYER_FILTER", os.environ)

    def test_capture_adapter_is_documented_as_internal_to_xray(self) -> None:
        source = (SCRIPTS / "activation_parity_qwen3vl_mmproj_v8.py").read_text(encoding="utf-8")
        self.assertIn("must invoke ``xray_vision_parity_v8.py --backend", source)
        self.assertIn("Do not add model-family branches here", source)


class QkvReplayTests(unittest.TestCase):
    def test_inherited_drift_and_corrupted_projection_are_distinct(self):
        import numpy as np

        from parity_test_v8 import compare_qkv_replay

        def project(x, output):
            output[:] = np.concatenate([x, x * 2, x * 3], axis=1)

        taps = {}
        for side, value in (("ck", 1), ("llama", 2)):
            x = np.array([[0], [value]], dtype=np.float32)
            taps[side] = dict(ln1=x, q_proj=x.copy(), k_proj=x * 2, v_proj=x * 3)
        report = compare_qkv_replay(taps, 2, 1, project)
        self.assertEqual(report["changed_rows_between_inputs"], 1)
        for side in report["same_input"].values():
            self.assertTrue(all(metric["different_elements"] == 0 for metric in side.values()))
        taps["llama"]["k_proj"][0] += 1
        result = compare_qkv_replay(taps, 2, 1, project)
        self.assertEqual(result["same_input"]["llama"]["k_proj"]["different_elements"], 1)
        with self.assertRaisesRegex(ValueError, "Nonfinite ck replay"):
            compare_qkv_replay(taps, 2, 1, lambda x, output: None)
        taps["ck"]["ln1"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid ck ln1"):
            compare_qkv_replay(taps, 2, 1, project)

    def test_replay_uses_manifest_windows_and_closes_private_mapping(self):
        import ctypes as ct
        from types import SimpleNamespace

        import numpy as np
        from xray_operation_bundle_v8 import sha256

        # Probe both boundary bytes of the Q8 storage and consume the bias as
        # FP32 through the same pointer interface as the native kernel.
        calls = []

        @ct.CFUNCTYPE(None, *([ct.c_void_p] * 4 + [ct.c_int] * 3))
        def kernel(x, weight, bias, out, m, n, k):
            calls.append((m, n, k, ct.string_at(weight, 1), ct.string_at(weight + 3263, 1)))
            ct.memmove(out, bias, 96 * 4)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = root / "libckernel_engine.so"
            engine.write_bytes(b"test")
            report = {"binary_provenance": {"engine": {"sha256": sha256(engine)}}}
            cfg = dict(vision_num_patches=1, embed_dim=32, q_dim=32, k_dim=32, v_dim=32)
            (root / "config.json").write_text(json.dumps(cfg))
            entries = [
                dict(name="v.blk.0.attn_qkv.weight", shape=[96, 32], dtype="q8_0", size=3264, file_offset=128),
                dict(name="v.blk.0.attn_qkv.bias", shape=[96], dtype="fp32", size=384, file_offset=3392),
            ]
            (root / "weights_manifest.json").write_text(json.dumps({"entries": entries}))
            bias = np.arange(96, dtype=np.float32)
            (root / "weights.bump").write_bytes(bytes(128) + b"A" + bytes(3262) + b"B" + bias.tobytes())
            taps = [SimpleNamespace(op_name=name, layer_id=0, data=values)
                    for name, values in zip(("ln1", "q_proj", "k_proj", "v_proj"),
                                            (bias[:32], *np.split(bias, 3)))]
            with mock.patch.object(llama.capture_adapter, "BUILD_DIR", root), \
                    mock.patch("parity_test_v8.read_dump_file", return_value=taps), \
                    mock.patch.object(ct, "CDLL", return_value=SimpleNamespace(gemm_nt_q8_0_q8_0_contract=kernel)):
                result = llama.replay_qkv(root, 0, report)
                self.assertEqual(calls, [(1, 96, 32, b"A", b"B")] * 2)
                self.assertEqual(result["same_input"]["ck"]["v_proj"]["different_elements"], 0)
                engine.write_bytes(b"changed")
                with self.assertRaisesRegex(RuntimeError, "Engine changed"):
                    llama.replay_qkv(root, 0, report)

    def test_shared_replay_separates_signed_zero_and_largest_error(self):
        import numpy as np
        from parity_test_v8 import compare_row_replay

        # A residual add outside the vision path. The first changed bit and
        # largest absolute error are deliberately in different scan windows.
        a = np.zeros((300, 3), dtype=np.float32)
        b = a.copy()
        b[0, 1] = -0.0
        b[287, 2] = 2
        taps = {side: dict(x=x, residual=a, y=x.copy())
                for side, x in (("subject", a), ("oracle", b))}

        def add(values, out):
            out[:] = values["x"] + values["residual"]

        def check():
            return compare_row_replay(taps, 300, {"x": 3, "residual": 3}, {"y": 3}, add)

        report = check()
        self.assertFalse(report["same_input_exact"])
        self.assertEqual(report["input_differences"]["x"]["changed_rows"], 2)
        self.assertEqual(report["output_difference"]["changed_rows"], 1)
        self.assertEqual(report["input_differences"]["x"]["first"], [0, 1])
        self.assertEqual(report["input_differences"]["x"]["peak"], [287, 2])
        self.assertEqual(report["same_input"]["oracle"]["y"]["max_abs"], 0)
        taps["oracle"]["y"][0, 1] = 0
        self.assertTrue(check()["same_input_exact"])
        taps["oracle"]["y"] = b.T
        with self.assertRaisesRegex(ValueError, "Invalid oracle y"):
            check()

    def test_replay_distinguishes_inherited_drift_from_hidden_capture_error(self):
        import numpy as np
        from parity_test_v8 import compare_row_replay

        def project(values, out):
            out[:, 0] = values["x"][:, 0] * 2
            out[:, 1] = 0

        # One inherited row, one corrupt capture with unchanged input, and
        # one corrupt capture where the input also changed.
        taps = {
            "ck": dict(x=[1, 1, 1], q=[2, 2, 2], k=[0, 0, 0]),
            "oracle": dict(x=[2, 1, 2], q=[4, 9, 8], k=[0, 0, 0]),
        }
        arrays = {s: {k: np.array(v, np.float32) for k, v in t.items()} for s, t in taps.items()}
        report = compare_row_replay(arrays, 3, {"x": 1}, {"q": 1, "k": 1}, project)
        self.assertFalse(report["same_input_exact"])
        self.assertEqual(report["changed_rows_between_inputs"], 2)
        q = report["captured_output_differences"]["q"]
        self.assertEqual(q["changed_rows"], 3)
        self.assertEqual(q["changed_with_identical_inputs"], 1)
        self.assertEqual(q["changed_with_exact_replays_and_different_inputs"], 1)
        self.assertEqual(q["peak"], [1, 0])
        self.assertEqual(report["captured_output_differences"]["k"]["changed_rows"], 0)

    def test_strict_replay_does_not_override_failed_graph(self):
        args = ["--gguf", "unused.gguf", "--require-exact-replay"]
        for status, exact, expected in (("pass", True, 0), ("pass", False, 1),
                                        ("fail", True, 1), ("fail", False, 1)):
            report = dict(status=status, qkv_replay=dict(
                same_input_exact=exact, changed_rows_between_inputs=1, rows=2, same_input={},
                input_edges={name: {"status": "pass"} for name in llama.VISION_INPUT_PROBES}))
            with mock.patch.object(llama, "run", return_value=report) as run:
                self.assertEqual(llama.main(args), expected)
                self.assertTrue(run.call_args.args[0].replay_qkv)
        for edge in ({}, {"status": "fail"}, {"status": "incomplete"}):
            replay = dict(same_input_exact=True, changed_rows_between_inputs=0, rows=2,
                          same_input={}, input_edges={name: {"status": "pass"} for name in llama.VISION_INPUT_PROBES})
            replay["input_edges"]["patch_bias_input"] = edge
            with mock.patch.object(llama, "run", return_value=dict(status="pass", qkv_replay=replay)):
                self.assertEqual(llama.main(args), 1)
        with mock.patch.object(llama, "run", return_value={"status": "pass"}):
            self.assertEqual(llama.main(args), 1)

    def test_qkv_input_edge_tracks_the_read_separately_from_replay(self):
        import numpy as np
        from codegen_core_v8 import emit_op

        def argument(name, expr, **extra):
            return dict(name=name, expr=expr, **extra)

        write = argument("output", "(float*)(model->bump + A_X)", buffer_ref="x")
        read = argument("A", "(const float*)(model->bump + A_X)", buffer_ref="x")
        src = dict(idx=8, layer=0, op="layernorm", function="layernorm_fp32_exact_parallel_dispatch",
                   args=[write, argument("tokens", "2"), argument("d_model", "32")])
        dst = dict(idx=9, layer=0, op="qkv_packed_proj", function="gemm_nt_q8_0_q8_0_contract",
                   args=[read, argument("B", "weights"), argument("bias", "bias"),
                         argument("C", "out"), argument("M", "2"), argument("N", "96"),
                         argument("K", "32")])
        emitted = emit_op(dst, dump=True, dump_mode="vision_qwen3vl")
        self.assertLess(emitted.index('"qkv_input"'), emitted.index("gemm_nt_q8_0_q8_0_contract("))
        self.assertIn('ck_dump_tensor(' + read["expr"] + ', 0, "qkv_input"', emitted)
        self.assertNotIn('"qkv_input"', emit_op(dst, dump=False, dump_mode="vision_qwen3vl"))
        slot = dict(name="x", define="A_X", abs_offset=512, size=256, dtype="fp32")
        written = np.arange(64, dtype=np.float32)
        taps = dict(ln1=written.copy(), qkv_input=written.copy())

        def check():
            return llama.vision_input_edge("qkv_input", 0, taps, 2, 32, [src, dst], [slot])

        self.assertEqual(check()["status"], "pass")
        taps["qkv_input"][35] = -7
        failure = check()
        self.assertEqual(failure["status"], "fail")
        self.assertEqual(failure["first"], [1, 3])
        self.assertEqual((failure["consumer_id"], failure["slot"]), (9, "A"))
        self.assertEqual((failure["written"], failure["read"]), (35, -7))
        taps["qkv_input"] = written.copy()
        taps["qkv_input"][0] = -0.0
        self.assertEqual(check()["first"], [0, 0])
        taps["qkv_input"] = written.copy()
        with mock.patch.dict(read, expr=read["expr"] + " + 1"):
            self.assertEqual(check()["status"], "fail")
        with mock.patch.dict(slot, dtype="bf16"):
            self.assertEqual(check()["status"], "fail")
        with mock.patch.dict(dst, resolved_physical_execution={"function": "wrong"}):
            self.assertEqual(check()["status"], "fail")
        del taps["qkv_input"]
        self.assertEqual(check()["status"], "incomplete")

    def test_in_place_bias_overwrite_is_local_to_the_affected_read(self):
        import numpy as np
        from codegen_core_v8 import emit_op

        pointer = "(float*)(model->bump + A_X)"
        slot = dict(name="x", define="A_X", abs_offset=0, size=32, dtype="fp32")

        def op(i, kind, function, field, **dims):
            args = [dict(name=field, expr=pointer, buffer_ref="x")]
            args.extend(dict(name=k, expr=str(v)) for k, v in dims.items())
            return dict(idx=i, layer=-1, op=kind, function=function, args=args)

        grid = dict(grid_h=1, grid_w=2, embed_dim=4)
        ops = [op(3, "add_stream", "add_stream_reorder_2d", "main_inout", **grid),
               op(4, "patch_bias_add", "rowwise_bias_add", "x", rows=2, dim=4),
               op(5, "position_embeddings", "position_embeddings_add_tiled_2d_align_corners_ggml", "x", **grid)]
        before = np.arange(8, dtype=np.float32)
        after = before + 1
        taps = dict(patch_sum=before, patch_bias_input=before.copy(),
                    patch_bias=after, position_input=after.copy())

        def check(name):
            return llama.vision_input_edge(name, -1, taps, 2, 4, ops, [slot])

        for name, consumer in zip(("patch_bias_input", "position_input"), ops[1:]):
            code = emit_op(consumer, dump=True, dump_mode="vision_qwen3vl")
            self.assertLess(code.index(f'"{name}"'), code.index(consumer["function"] + "("))
            self.assertEqual(check(name)["status"], "pass")
        taps["position_input"][6] = -1
        self.assertEqual(check("patch_bias_input")["status"], "pass")
        failure = check("position_input")
        self.assertEqual(failure["status"], "fail")
        self.assertEqual((failure["consumer_id"], failure["first"]), (5, [1, 2]))
        ops.insert(2, dict(op="unobserved", layer=-1))
        self.assertEqual(check("position_input")["status"], "incomplete")

    def test_reject_invalid_packed_weight_windows(self):
        entries = [
            dict(name="v.blk.1.attn_qkv.weight", shape=[96, 32], dtype="q8_0", size=3264, file_offset=128),
            dict(name="v.blk.1.attn_qkv.bias", shape=[96], dtype="fp32", size=384, file_offset=3392),
        ]
        self.assertEqual(llama._qkv_offsets(entries, 1, 32, 3776), [128, 3392])
        for bad in (entries * 2, entries[:1], [entries[0], dict(entries[1], file_offset=128)],
                    [dict(entries[0], dtype="fp32"), entries[1]], [dict(entries[0], size=32), entries[1]]):
            with self.subTest(entries=bad), self.assertRaises(ValueError):
                llama._qkv_offsets(bad, 1, 32, 3776)
        with self.assertRaises(ValueError):
            llama._qkv_offsets(entries, 1, 32, 3775)


if __name__ == "__main__":
    unittest.main(verbosity=2)
