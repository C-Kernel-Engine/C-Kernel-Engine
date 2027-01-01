#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import ctypes
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build"
V8_BUILD_PATH = ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"
V8_CODEGEN_PATH = ROOT / "version" / "v8" / "scripts" / "codegen_v8.py"


def _load_module(name: str, path: Path):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build_ir_v8 = _load_module("build_ir_v8_codegen_bridge_tests", V8_BUILD_PATH)
codegen_v8 = _load_module("codegen_v8_codegen_bridge_tests", V8_CODEGEN_PATH)


def _entry(name: str, dtype: str, shape: list[int], offset: int) -> dict:
    nbytes_per = {"fp32": 4, "fp16": 2, "q8_0": 1, "q5_0": 1, "q6_k": 1, "q4_k": 1}.get(dtype, 4)
    size = 1
    for dim in shape:
        size *= int(dim)
    return {
        "name": name,
        "dtype": dtype,
        "offset": offset,
        "shape": shape,
        "nbytes": size * nbytes_per,
    }


def _make_qwen3_decoder_manifest() -> dict:
    offset = 0
    entries = []

    def add(name: str, dtype: str, shape: list[int]) -> None:
        nonlocal offset
        item = _entry(name, dtype, shape, offset)
        entries.append(item)
        offset += int(item["nbytes"])

    add("token_emb", "q8_0", [64, 256])
    add("layer.0.ln1_gamma", "fp32", [256])
    add("layer.0.ln2_gamma", "fp32", [256])
    add("layer.0.q_norm", "fp32", [64])
    add("layer.0.k_norm", "fp32", [64])
    add("layer.0.wq", "q4_k", [256, 256])
    add("layer.0.wk", "q4_k", [256, 256])
    add("layer.0.wv", "q6_k", [256, 256])
    add("layer.0.wo", "q4_k", [256, 256])
    add("layer.0.w1", "q4_k", [256, 256])
    add("layer.0.w2", "q6_k", [256, 256])
    add("layer.0.w3", "q4_k", [256, 256])
    add("final_ln_weight", "fp32", [256])

    return {
        "config": {
            "model": "qwen3",
            "arch": "qwen3",
            "num_layers": 1,
            "embed_dim": 256,
            "num_heads": 4,
            "num_kv_heads": 4,
            "head_dim": 64,
            "intermediate_size": 256,
            "context_length": 32,
            "max_seq_len": 32,
            "vocab_size": 64,
        },
        "quant_summary": {
            "token_emb": "q8_0",
            "layer.0": {
                "wq": "q4_k",
                "wk": "q4_k",
                "wv": "q6_k",
                "wo": "q4_k",
                "w1": "q4_k",
                "w2": "q6_k",
                "w3": "q4_k",
            },
            "final_ln_weight": "fp32",
        },
        "entries": entries,
        "template": build_ir_v8._load_builtin_template_doc("qwen3"),
    }


def _make_qwen2_decoder_manifest() -> dict:
    offset = 0
    entries = []

    def add(name: str, dtype: str, shape: list[int]) -> None:
        nonlocal offset
        item = _entry(name, dtype, shape, offset)
        entries.append(item)
        offset += int(item["nbytes"])

    add("token_emb", "q8_0", [64, 256])
    add("layer.0.ln1_gamma", "fp32", [256])
    add("layer.0.ln2_gamma", "fp32", [256])
    add("layer.0.wq", "q5_0", [256, 256])
    add("layer.0.bq", "fp32", [256])
    add("layer.0.wk", "q5_0", [256, 256])
    add("layer.0.bk", "fp32", [256])
    add("layer.0.wv", "q8_0", [256, 256])
    add("layer.0.bv", "fp32", [256])
    add("layer.0.wo", "q5_0", [256, 256])
    add("layer.0.w1", "q5_0", [256, 256])
    add("layer.0.w2", "q6_k", [256, 256])
    add("final_ln_weight", "fp32", [256])

    return {
        "config": {
            "model": "qwen2",
            "arch": "qwen2",
            "num_layers": 1,
            "embed_dim": 256,
            "num_heads": 4,
            "num_kv_heads": 4,
            "head_dim": 64,
            "intermediate_size": 256,
            "context_length": 32,
            "max_seq_len": 32,
            "vocab_size": 64,
        },
        "quant_summary": {
            "token_emb": "q8_0",
            "layer.0": {
                "wq": "q5_0",
                "wk": "q5_0",
                "wv": "q8_0",
                "wo": "q5_0",
                "w1": "q5_0",
                "w2": "q6_k",
            },
            "final_ln_weight": "fp32",
        },
        "entries": entries,
        "template": build_ir_v8._load_builtin_template_doc("qwen2"),
    }


def _make_qwen3vl_decoder_manifest() -> dict:
    offset = 0
    entries = []

    def add(name: str, dtype: str, shape: list[int]) -> None:
        nonlocal offset
        item = _entry(name, dtype, shape, offset)
        entries.append(item)
        offset += int(item["nbytes"])

    add("token_emb", "q8_0", [64, 256])
    add("output.weight", "q8_0", [64, 256])
    add("layer.0.ln1_gamma", "fp32", [256])
    add("layer.0.ln2_gamma", "fp32", [256])
    add("layer.0.q_norm", "fp32", [64])
    add("layer.0.k_norm", "fp32", [64])
    add("layer.0.wq", "q4_k", [256, 256])
    add("layer.0.wk", "q4_k", [256, 256])
    add("layer.0.wv", "q6_k", [256, 256])
    add("layer.0.wo", "q4_k", [256, 256])
    add("layer.0.w1", "q4_k", [256, 256])
    add("layer.0.w2", "q6_k", [256, 256])
    add("layer.0.w3", "q4_k", [256, 256])
    add("final_ln_weight", "fp32", [256])

    return {
        "config": {
            "model": "qwen3vl",
            "arch": "qwen3vl",
            "num_layers": 1,
            "embed_dim": 256,
            "num_heads": 4,
            "num_kv_heads": 4,
            "head_dim": 64,
            "intermediate_size": 256,
            "context_length": 32,
            "max_seq_len": 32,
            "vocab_size": 64,
            "tie_word_embeddings": False,
            "mrope_sections": [1, 1, 0, 0],
            "mrope_n_dims": 2,
            "num_deepstack_layers": 1,  # This fixture contains one decoder layer.
            "rope_layout": "multi_section_1d",
        },
        "quant_summary": {
            "token_emb": "q8_0",
            "lm_head": "q8_0",
            "layer.0": {
                "wq": "q4_k",
                "wk": "q4_k",
                "wv": "q6_k",
                "wo": "q4_k",
                "w1": "q4_k",
                "w2": "q6_k",
                "w3": "q4_k",
            },
            "final_ln_weight": "fp32",
        },
        "entries": entries,
        "template": build_ir_v8._load_builtin_template_doc("qwen3vl"),
    }


class V8CodegenBridgeTests(unittest.TestCase):
    def test_generated_visual_position_policy_is_exported_from_the_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for policy, expected in (("linear", 2), ("mrope_2d", 1)):
                with self.subTest(policy=policy):
                    code = codegen_v8._emit_visual_prefix_contract({
                        "embed_dim": 4,
                        "num_deepstack_layers": 2,
                        "multimodal_bridge_contract": {"position_policy": policy},
                    })
                    source = work / f"{policy}.c"
                    library = work / f"{policy}.so"
                    source.write_text('#include "ck_model_abi_v8.h"\n#define CK_EXPORT\n' + code)
                    subprocess.run(["cc", "-shared", "-fPIC", "-I", str(ROOT / "include"),
                                    str(source), "-o", str(library)], check=True, capture_output=True)
                    native = ctypes.CDLL(str(library))
                    self.assertEqual(native.ck_model_get_visual_prefix_width(), 12)
                    self.assertEqual(native.ck_model_get_visual_position_policy(), expected)
        with self.assertRaisesRegex(ValueError, "invalid visual position policy"):
            codegen_v8._emit_visual_prefix_contract({
                "embed_dim": 4, "multimodal_bridge_contract": {"position_policy": None},
            })

    def test_explicit_batched_prefill_contract_overrides_safe_decode_default(self) -> None:
        decode = {"config": {"prefill_policy": "sequential_decode"}}
        prefill = {"config": {"prefill_policy": "batched"}}

        self.assertTrue(codegen_v8._uses_generated_batched_prefill(decode, prefill))

    def test_sequential_decode_policy_omits_unused_batched_prefill(self) -> None:
        manifest = _make_qwen3_decoder_manifest()
        manifest["config"]["prefill_policy"] = "sequential_decode"

        with tempfile.TemporaryDirectory(prefix="v8_codegen_sequential_prefill_") as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "weights_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            paths = {}
            for mode in ("prefill", "decode"):
                paths[mode] = {
                    "ir1": tmp / f"ir1_{mode}.json",
                    "layout": tmp / f"layout_{mode}.json",
                    "lowered": tmp / f"lowered_{mode}.json",
                    "call": tmp / f"call_{mode}.json",
                }
                rc = build_ir_v8.main(
                    [
                        "--manifest", str(manifest_path),
                        "--mode", mode,
                        "--output", str(paths[mode]["ir1"]),
                        "--layout-output", str(paths[mode]["layout"]),
                        "--lowered-output", str(paths[mode]["lowered"]),
                        "--call-output", str(paths[mode]["call"]),
                    ]
                )
                self.assertEqual(rc, 0, msg=f"build_ir_v8 failed for mode={mode}")

            c_path = tmp / "decoder_sequential.c"
            result = subprocess.run(
                [
                    sys.executable,
                    str(V8_CODEGEN_PATH),
                    "--ir", str(paths["decode"]["call"]),
                    "--prefill", str(paths["prefill"]["call"]),
                    "--prefill-layout", str(paths["prefill"]["layout"]),
                    "--layout", str(paths["decode"]["layout"]),
                    "--output", str(c_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            text = c_path.read_text(encoding="utf-8")
            decode_layout = json.loads(paths["decode"]["layout"].read_text(encoding="utf-8"))
            decode_total = int(decode_layout["memory"]["arena"]["total_size"])
            self.assertNotIn("#define CK_HAS_PREFILL 1", text)
            self.assertIn(f"#define BUMP_TOTAL_SIZE {decode_total}ULL", text)

    def test_sequential_multimodal_decoder_exports_mixed_prefix_api(self) -> None:
        manifest = _make_qwen3vl_decoder_manifest()
        manifest["config"]["prefill_policy"] = "sequential_decode"

        with tempfile.TemporaryDirectory(prefix="v8_codegen_sequential_multimodal_") as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "weights_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            paths = {}
            for mode in ("prefill", "decode"):
                paths[mode] = {
                    name: tmp / f"{name}_{mode}.json"
                    for name in ("ir1", "layout", "lowered", "call")
                }
                with redirect_stdout(io.StringIO()):
                    rc = build_ir_v8.main([
                        "--manifest", str(manifest_path),
                        "--mode", mode,
                        "--output", str(paths[mode]["ir1"]),
                        "--layout-output", str(paths[mode]["layout"]),
                        "--lowered-output", str(paths[mode]["lowered"]),
                        "--call-output", str(paths[mode]["call"]),
                    ])
                self.assertEqual(rc, 0, msg=f"build_ir_v8 failed for {mode}")

            c_path = tmp / "decoder_sequential_multimodal.c"
            generated = subprocess.run([
                sys.executable, str(V8_CODEGEN_PATH),
                "--ir", str(paths["decode"]["call"]),
                "--prefill", str(paths["prefill"]["call"]),
                "--prefill-layout", str(paths["prefill"]["layout"]),
                "--layout", str(paths["decode"]["layout"]),
                "--output", str(c_path),
            ], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(generated.returncode, 0, msg=generated.stderr)
            code = c_path.read_text(encoding="utf-8")
            self.assertNotIn("#define CK_HAS_PREFILL 1", code)
            self.assertIn("CK_EXPORT int ck_model_forward_segments_grid_ex", code)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed_grid_ex", code)
            self.assertIn("CK_MODEL_CAP_MIXED_EMBEDDING_PREFILL", code)
            self.assertIn("static void ck_decode_embedded(CKModel *model)", code)
            self.assertIn("static int ck_bridge_forward_staged", code)
            compiled = subprocess.run([
                "cc", "-fsyntax-only", "-fopenmp", "-Iinclude", "-Iversion/v8/src",
                str(c_path),
            ], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, msg=compiled.stderr)

            engine = subprocess.run([
                "make", "build/libckernel_engine.so",
                "AVX_FLAGS=-mavx2 -mfma -mf16c -mssse3",
            ], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(engine.returncode, 0, msg=engine.stderr)
            so_path = tmp / "decoder_sequential_multimodal.so"
            linked = subprocess.run([
                "cc", "-shared", "-fPIC", "-O2", "-fopenmp",
                "-Iinclude", "-Iversion/v8/src", str(c_path),
                "version/v8/src/ckernel_model_load_v8.c",
                "version/v8/src/ck_parallel_decode_v8.c",
                "version/v8/src/ck_parallel_prefill_v8.c",
                "-Lbuild", "-lckernel_engine", f"-Wl,-rpath,{BUILD_DIR}",
                "-o", str(so_path), "-lm", "-lpthread",
            ], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(linked.returncode, 0, msg=linked.stderr)
            runtime = ctypes.CDLL(str(so_path))
            class RuntimeDescriptor(ctypes.Structure):
                _fields_ = [
                    ("struct_size", ctypes.c_uint32),
                    ("abi_version", ctypes.c_uint32),
                    ("capabilities", ctypes.c_uint64),
                    ("artifact_role", ctypes.c_uint32),
                    ("reserved0", ctypes.c_uint32),
                    ("context_length", ctypes.c_int32),
                    ("vocab_size", ctypes.c_int32),
                    ("encoder_memory_tokens", ctypes.c_int32),
                    ("encoder_memory_dim", ctypes.c_int32),
                    ("primary_input_tokens", ctypes.c_int32),
                    ("primary_input_dim", ctypes.c_int32),
                    ("reserved", ctypes.c_uint64 * 8),
                ]

            runtime.ck_model_get_capabilities.restype = ctypes.c_uint64
            capabilities = runtime.ck_model_get_capabilities()
            self.assertNotEqual(capabilities & (1 << 6), 0)
            runtime.ck_model_get_runtime_descriptor.argtypes = [
                ctypes.POINTER(RuntimeDescriptor), ctypes.c_size_t,
            ]
            runtime.ck_model_get_runtime_descriptor.restype = ctypes.c_int
            descriptor = RuntimeDescriptor()
            self.assertEqual(runtime.ck_model_get_runtime_descriptor(
                ctypes.byref(descriptor), ctypes.sizeof(descriptor)
            ), 0)
            self.assertEqual(descriptor.abi_version, 1)
            self.assertEqual(descriptor.capabilities, capabilities)
            runtime.ck_model_forward_mixed.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
            ]
            runtime.ck_model_forward_mixed.restype = ctypes.c_int
            self.assertEqual(runtime.ck_model_forward_mixed(None, 0, None, 0, None), -1)

            decode_only_path = tmp / "decoder_without_prefill.c"
            decode_only = subprocess.run([
                sys.executable, str(V8_CODEGEN_PATH),
                "--ir", str(paths["decode"]["call"]),
                "--layout", str(paths["decode"]["layout"]),
                "--output", str(decode_only_path),
            ], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(decode_only.returncode, 0, msg=decode_only.stderr)
            decode_only_code = decode_only_path.read_text(encoding="utf-8")
            self.assertNotIn("CK_EXPORT int ck_model_forward_mixed(", decode_only_code)
            self.assertNotIn("CK_MODEL_CAP_MIXED_EMBEDDING_PREFILL", decode_only_code)

            malformed_ir = json.loads(paths["decode"]["call"].read_text(encoding="utf-8"))
            malformed_ir["config"]["multimodal_bridge_contract"] = "invalid"
            malformed_path = tmp / "malformed_call.json"
            malformed_path.write_text(json.dumps(malformed_ir), encoding="utf-8")
            malformed = subprocess.run([
                sys.executable, str(V8_CODEGEN_PATH),
                "--ir", str(malformed_path),
                "--prefill", str(paths["prefill"]["call"]),
                "--prefill-layout", str(paths["prefill"]["layout"]),
                "--layout", str(paths["decode"]["layout"]),
                "--output", str(tmp / "malformed.c"),
            ], cwd=str(ROOT), capture_output=True, text=True)
            self.assertNotEqual(malformed.returncode, 0)
            self.assertIn("invalid bridge contract", malformed.stderr)

    def test_named_activation_api_uses_aligned_arena_base(self) -> None:
        layout = {
            "memory": {
                "arena": {"activations_base": 1024},
                "weights": {"base_offset": 4, "size": 1016},
                "activations": {
                    "buffers": [
                        {"name": "vision_output", "offset": 64, "size": 256}
                    ]
                },
            },
            "config": {},
        }
        generated = codegen_v8._inject_activation_lookup_api("", layout)
        self.assertIn("*offset_out = (size_t)1088", generated)
        self.assertNotIn("*offset_out = (size_t)1084", generated)

    def test_multimodal_codegen_consumes_exact_resolved_text_mrope_provider(self) -> None:
        operation = {
            "op": "rope_qk",
            "function": "mrope_qk_text_imrope",
            "resolved_contract": {
                "function": "mrope_qk_text_imrope",
                "kernel_id": "mrope_qk_text_imrope",
                "semantics": {"operator_family": "text_mrope"},
            },
        }
        ir = {"operations": [dict(operation), dict(operation)]}
        self.assertEqual(
            codegen_v8._resolved_text_mrope_function(ir),
            "mrope_qk_text_imrope",
        )

    def test_multimodal_codegen_rejects_inconsistent_text_mrope_provider(self) -> None:
        ir = {
            "operations": [{
                "op": "rope_qk",
                "function": "mrope_qk_text",
                "resolved_contract": {
                    "function": "mrope_qk_text_imrope",
                    "kernel_id": "mrope_qk_text_imrope",
                    "semantics": {"operator_family": "text_mrope"},
                },
            }]
        }
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            codegen_v8._resolved_text_mrope_function(ir)

    def test_builtin_qwen3vl_template_uses_interleaved_text_mrope(self) -> None:
        doc = build_ir_v8._load_builtin_template_doc("qwen3vl")
        self.assertIsNotNone(doc)
        self.assertEqual(doc["contract"]["attention_contract"]["rope_layout"], "multi_section_1d")
        self.assertEqual(doc["kernels"]["rope_qk"], "mrope_qk_text_imrope")

    def test_bf16_unified_bridge_codegen_uses_resolved_deepstack_storage_provider(self) -> None:
        manifest = _make_qwen3vl_decoder_manifest()
        manifest["config"]["decode_kv_cache_dtype"] = "bf16"
        hydrated = build_ir_v8._hydrate_manifest_template(manifest)
        config = hydrated["config"]
        helper = codegen_v8.codegen_prefill_v8._emit_multimodal_prefill_bridge_helpers(
            config,
            "mrope_qk_text_imrope_bf16_pytorch_storage",
        )
        self.assertIn(
            "ck_residual_add_token_major_bf16_storage(dst_row, src, dst_row, 1, 256);",
            helper,
        )
        self.assertNotIn("dst_row[i] += src[i]", helper)
        self.assertIn("g_multimodal_prefill_span_count", helper)

    def test_qwen3vl_bf16_amx_projection_is_prefill_only(self) -> None:
        manifest = _make_qwen3vl_decoder_manifest()
        manifest["config"]["decoder_prefill_projection_storage_boundary"] = "bf16"
        projection_names = {
            "layer.0.wq", "layer.0.wk", "layer.0.wv", "layer.0.wo",
            "layer.0.w1", "layer.0.w2", "layer.0.w3",
        }
        for entry in manifest["entries"]:
            if entry["name"] in projection_names:
                entry["dtype"] = "bf16"
        for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            manifest["quant_summary"]["layer.0"][name] = "bf16"

        prefill = build_ir_v8.build_ir1_direct(
            manifest,
            ROOT / "tests" / "qwen3vl_manifest.synthetic.json",
            mode="prefill",
        )
        prefill_projections = [
            op for op in prefill
            if op["op"] in {"q_proj", "k_proj", "v_proj", "out_proj", "mlp_gate_up", "mlp_down"}
        ]
        self.assertTrue(prefill_projections)
        for operation in prefill_projections:
            with self.subTest(phase="prefill", op=operation["op"]):
                self.assertEqual(
                    operation["kernel"],
                    "gemm_nt_bf16_prefill_shape_safe_bf16_storage",
                )
                self.assertEqual(
                    operation["resolved_contract"]["contract_id"],
                    "bf16_weight_bf16_input_shape_safe_prefill_bf16_output",
                )

        decode = build_ir_v8.build_ir1_direct(
            manifest,
            ROOT / "tests" / "qwen3vl_manifest.synthetic.json",
            mode="decode",
        )
        decode_projections = [
            op for op in decode
            if op["op"] in {"q_proj", "k_proj", "v_proj", "out_proj", "mlp_gate_up", "mlp_down"}
        ]
        self.assertTrue(decode_projections)
        # Decode has one activation row. It must retain the generic BF16 GEMV
        # accuracy path while prefill alone uses the shape-safe BF16 GEMM.
        self.assertTrue(all(op["kernel"] == "gemv_bf16" for op in decode_projections))

    def test_qwen2_decode_uses_contracted_q8_kernels(self) -> None:
        manifest = _make_qwen2_decoder_manifest()

        ir1_ops = build_ir_v8.build_ir1_direct(
            manifest,
            ROOT / "tests" / "qwen2_manifest.synthetic.json",
            mode="decode",
        )

        by_op = {}
        for ir_op in ir1_ops:
            by_op.setdefault(ir_op["op"], []).append(ir_op)

        ops = [op["op"] for op in ir1_ops]
        self.assertIn("quantize_input_0", ops)
        self.assertIn("quantize_input_1", ops)
        self.assertIn("quantize_mlp_down_input", ops)
        self.assertEqual(by_op["q_proj"][0]["kernel"], "gemv_q5_0_q8_0")
        self.assertEqual(by_op["k_proj"][0]["kernel"], "gemv_q5_0_q8_0")
        self.assertEqual(by_op["out_proj"][0]["kernel"], "gemv_q5_0_q8_0")
        self.assertEqual(by_op["mlp_gate_up"][0]["kernel"], "gemv_q5_0_q8_0")
        self.assertEqual(by_op["mlp_down"][0]["kernel"], "gemv_q6_k_q8_k")

    def test_dense_split_slots_survive_prefill_and_decode_provider_changes(self):
        # Synthetic storage tuple exercises GEMM and GEMV with the same circuit.
        for name in ("qwen2", "qwen3", "llama", "ministral3", "phi3"):
            manifest = _make_qwen2_decoder_manifest()
            manifest["config"].update(model=name, arch=name)
            manifest["template"] = build_ir_v8._load_builtin_template_doc(name)
            for phase, kernel in (("prefill", "gemm_nt_q5_0_q8_0"), ("decode", "gemv_q5_0_q8_0")):
                with self.subTest(circuit=name, phase=phase):
                    ops = build_ir_v8.build_ir1_direct(
                        manifest, ROOT / "tests" / f"{name}_manifest.synthetic.json", mode=phase,
                    )
                    by_op = {row["op"]: row for row in ops}
                    self.assertEqual(by_op["out_proj"]["kernel"], kernel)
                    for axis in ("q", "k", "v"):
                        row = by_op[axis + "_proj"]
                        self.assertEqual(row["graph_slots"]["outputs"], {"y": axis + "_scratch"})
                        self.assertEqual(row["interface_validation"]["status"], "validated")

    def test_qwen3vl_decode_uses_resolved_mrope_and_attention_contracts(self) -> None:
        manifest = _make_qwen3vl_decoder_manifest()

        ir1_ops = build_ir_v8.build_ir1_direct(
            manifest,
            ROOT / "tests" / "qwen3vl_manifest.synthetic.json",
            mode="decode",
        )

        by_op = {}
        for ir_op in ir1_ops:
            by_op.setdefault(ir_op["op"], []).append(ir_op)

        self.assertEqual(by_op["rope_qk"][0]["kernel"], "mrope_qk_text_imrope")
        self.assertEqual(by_op["attn"][0]["kernel"], "attention_forward_decode_head_major_gqa_flash_f16cache_contract")
        self.assertTrue(by_op["rmsnorm"])
        self.assertTrue(by_op["qk_norm"])
        self.assertEqual(
            {op["kernel"] for op in by_op["rmsnorm"]},
            {"rmsnorm_forward_llama_production"},
        )
        self.assertEqual(
            {op["kernel"] for op in by_op["qk_norm"]},
            {"qk_norm_forward_llama_production"},
        )
        self.assertEqual(
            by_op["q_proj"][0]["resolved_execution"]["implementation"]["threading"]["runtime"],
            "ck_threadpool",
        )
        self.assertEqual(
            by_op["mlp_down"][0]["resolved_execution"]["kernel_id"],
            "gemv_q6_k_q8_k",
        )
        self.assertEqual(
            by_op["q_proj"][0]["resolved_execution"]["reference"]["function"],
            "gemv_q4_k_q8_k_repacked_parallel_dispatch",
        )
        self.assertEqual(
            by_op["q_proj"][0]["resolved_execution"]["implementation"]["weight_storage"],
            {"format": "q4_k", "block_elements": 256, "block_bytes": 144},
        )
        self.assertEqual(
            by_op["mlp_down"][0]["resolved_execution"]["implementation"]["weight_storage"],
            {"format": "q6_k", "block_elements": 256, "block_bytes": 210},
        )
        self.assertEqual(
            by_op["mlp_down"][0]["resolved_execution"]["numerical_contract"],
            "q6_k_x_q8_k_fp32_block_order",
        )

        with tempfile.TemporaryDirectory(prefix="v8_qwen3vl_text_mrope_") as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "weights_manifest.json"
            ir1_path = tmp / "ir1_decode.json"
            layout_path = tmp / "layout_decode.json"
            lowered_path = tmp / "lowered_decode.json"
            call_path = tmp / "call_decode.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            rc = build_ir_v8.main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--mode",
                    "decode",
                    "--output",
                    str(ir1_path),
                    "--layout-output",
                    str(layout_path),
                    "--lowered-output",
                    str(lowered_path),
                    "--call-output",
                    str(call_path),
                ]
            )
            self.assertEqual(rc, 0)

            call_doc = json.loads(call_path.read_text(encoding="utf-8"))
            layout_doc = json.loads(layout_path.read_text(encoding="utf-8"))
            rope_call = next(op for op in call_doc["operations"] if op["op"] == "rope_qk")
            attn_call = next(op for op in call_doc["operations"] if op["op"] == "attn")
            q_proj_call = next(op for op in call_doc["operations"] if op["op"] == "q_proj")
            rmsnorm_calls = [op for op in call_doc["operations"] if op["op"] == "rmsnorm"]
            qk_norm_calls = [op for op in call_doc["operations"] if op["op"] == "qk_norm"]
            quantize_input_call = next(op for op in call_doc["operations"] if op["op"] == "quantize_input_0")
            mlp_down_call = next(op for op in call_doc["operations"] if op["op"] == "mlp_down")
            kv_store_call = next(op for op in call_doc["operations"] if op["op"] == "kv_cache_store")
            kv_buf = next(buf for buf in layout_doc["memory"]["activations"]["buffers"] if buf["name"] == "kv_cache")
            self.assertEqual(rope_call["function"], "mrope_qk_text_imrope")
            self.assertTrue(rmsnorm_calls)
            self.assertTrue(qk_norm_calls)
            self.assertEqual(
                {op["function"] for op in rmsnorm_calls},
                {"rmsnorm_forward_llama_production"},
            )
            for call in rmsnorm_calls:
                gamma = next(arg for arg in call["args"] if arg["name"] == "gamma")
                self.assertNotEqual(gamma["expr"], "NULL")
                self.assertTrue(gamma.get("weight_ref"))
            self.assertEqual(
                {op["function"] for op in qk_norm_calls},
                {"qk_norm_forward_llama_production"},
            )
            self.assertEqual(attn_call["function"], "attention_forward_decode_head_major_gqa_flash_f16cache_contract")
            self.assertEqual(
                attn_call["args"][-1]["expr"],
                "CK_ATTN_REDUCTION_F16_ONLINE_FP32_MERGE",
            )
            self.assertEqual(kv_store_call["function"], "kv_cache_store_f16")
            self.assertEqual(kv_buf["dtype"], "fp16")
            self.assertEqual(q_proj_call["resolved_execution"]["kernel_id"], "gemv_q4_k_q8_k")
            self.assertEqual(
                quantize_input_call["resolved_codegen_capability"]["output_storage"],
                {
                    "format": "q8_k",
                    "block_elements": 256,
                    "block_bytes": 292,
                    "block_elements_symbol": "QK_K",
                    "c_block_type": "block_q8_K",
                },
            )
            self.assertEqual(
                q_proj_call["resolved_execution"]["implementation"]["threading"]["reduction_order_effect"],
                "none",
            )
            self.assertEqual(mlp_down_call["resolved_execution"]["kernel_id"], "gemv_q6_k_q8_k")
            self.assertEqual(
                q_proj_call["resolved_execution"]["production"]["function"],
                "gemv_q4_k_q8_k_repacked_parallel_dispatch",
            )
            self.assertEqual(
                q_proj_call["resolved_execution"]["production"]["threaded_function"],
                "gemv_q4_k_q8_k_repacked_parallel_dispatch",
            )
            self.assertEqual(
                q_proj_call["resolved_execution"]["implementation"]["diagnostic_providers"],
                {"fp32_activation": "gemv_q4_k"},
            )
            self.assertEqual(
                mlp_down_call["resolved_execution"]["implementation"]["diagnostic_providers"],
                {"fp32_activation": "gemv_q6_k"},
            )
            arg_map = {arg["name"]: arg["expr"] for arg in rope_call["args"]}
            self.assertEqual(arg_map["pos_offset"], "model->rope_pos")
            self.assertEqual(arg_map["section_0"], "1")
            self.assertEqual(arg_map["section_1"], "1")
            self.assertEqual(arg_map["section_2"], "0")
            self.assertEqual(arg_map["section_3"], "0")
            self.assertEqual(arg_map["n_dims"], "2")

    def test_qwen3vl_decoder_codegen_emits_deepstack_bridge_api(self) -> None:
        manifest = _make_qwen3vl_decoder_manifest()

        with tempfile.TemporaryDirectory(prefix="v8_codegen_qwen3vl_deepstack_bridge_") as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "weights_manifest.json"
            prefill_ir1 = tmp / "ir1_prefill.json"
            prefill_layout = tmp / "layout_prefill.json"
            prefill_lowered = tmp / "lowered_prefill.json"
            prefill_call = tmp / "call_prefill.json"
            decode_ir1 = tmp / "ir1_decode.json"
            decode_layout = tmp / "layout_decode.json"
            decode_lowered = tmp / "lowered_decode.json"
            decode_call = tmp / "call_decode.json"
            c_path = tmp / "decoder_v8_qwen3vl_bridge.c"
            prefill_only_c_path = tmp / "decoder_v8_qwen3vl_prefill_only.c"

            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            for mode, ir1_path, layout_path, lowered_path, call_path in (
                ("prefill", prefill_ir1, prefill_layout, prefill_lowered, prefill_call),
                ("decode", decode_ir1, decode_layout, decode_lowered, decode_call),
            ):
                rc = build_ir_v8.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--mode",
                        mode,
                        "--output",
                        str(ir1_path),
                        "--layout-output",
                        str(layout_path),
                        "--lowered-output",
                        str(lowered_path),
                        "--call-output",
                        str(call_path),
                    ]
                )
                self.assertEqual(rc, 0, msg=f"build_ir_v8 failed for mode={mode}")

            result = subprocess.run(
                [
                    sys.executable,
                    str(V8_CODEGEN_PATH),
                    "--ir",
                    str(decode_call),
                    "--prefill",
                    str(prefill_call),
                    "--prefill-layout",
                    str(prefill_layout),
                    "--layout",
                    str(decode_layout),
                    "--output",
                    str(c_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            # The bridge runner also builds a prefill-only shared object. Call
            # IR must not leak the range function's local prefill_start_pos
            # variable into the generated fallback decode function.
            result = subprocess.run(
                [
                    sys.executable,
                    str(V8_CODEGEN_PATH),
                    "--ir",
                    str(prefill_call),
                    "--layout",
                    str(prefill_layout),
                    "--output",
                    str(prefill_only_c_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            result = subprocess.run(
                [
                    "cc",
                    "-fsyntax-only",
                    "-fopenmp",
                    "-Iinclude",
                    "-Iversion/v8/src",
                    str(prefill_only_c_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            prefill_doc = json.loads(prefill_call.read_text(encoding="utf-8"))
            prefill_ops = list(prefill_doc.get("operations") or [])
            cache_copy_idx = next(
                i
                for i, op in enumerate(prefill_ops)
                if op.get("op") == "kv_cache_store_batch_f16"
                and op.get("function") == "kv_cache_store_batch_f16"
            )
            append_attn_idx = next(
                i
                for i, op in enumerate(prefill_ops)
                if op.get("function")
                == "attention_forward_causal_head_major_gqa_prefill_append_f16cache_auto_workspace"
            )
            self.assertLess(cache_copy_idx, append_attn_idx)
            cache_args = prefill_ops[cache_copy_idx].get("args", [])
            cache_arg_by_name = {arg.get("name"): arg for arg in cache_args}
            self.assertEqual(cache_arg_by_name["k"].get("buffer_ref"), "k_scratch")
            self.assertEqual(cache_arg_by_name["v"].get("buffer_ref"), "v_scratch")
            self.assertEqual(cache_arg_by_name["start_pos"].get("source"), "runtime:prefill_start_pos")
            self.assertEqual(cache_arg_by_name["start_pos"].get("expr"), "model->pos")
            self.assertEqual(cache_arg_by_name["max_seq_len"].get("source"), "dim:max_seq_len")
            append_args = prefill_ops[append_attn_idx].get("args", [])
            append_arg_by_name = {arg.get("name"): arg for arg in append_args}
            self.assertEqual(
                append_arg_by_name["token_workspace"].get("source"),
                "scratch:token_workspace",
            )
            self.assertEqual(
                append_arg_by_name["token_workspace_bytes"].get("source"),
                "scratch_size:token_workspace",
            )
            self.assertEqual(
                append_arg_by_name["gqa_workspace"].get("source"),
                "scratch:gqa_workspace",
            )
            self.assertEqual(
                append_arg_by_name["gqa_workspace_bytes"].get("source"),
                "scratch_size:gqa_workspace",
            )
            self.assertTrue(
                any(
                    arg.get("name") == "past_tokens"
                    and arg.get("source") == "runtime:prefill_start_pos"
                    and arg.get("expr") == "model->pos"
                    for arg in append_args
                )
            )

            text = c_path.read_text(encoding="utf-8")
            self.assertIn("CK_EXPORT int ck_model_write_embeddings_ex", text)
            self.assertIn("CK_EXPORT int ck_model_forward_segments_grid_ex", text)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed_ex", text)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed_grid_ex", text)
            self.assertIn("if (prefix_grid_x > 0 && prefix_grid_y > 0 && prefix_grid_x * prefix_grid_y != prefix_tokens) return -10;", text)
            self.assertIn("ck_multimodal_prefill_bridge_prepare", text)
            self.assertIn("ck_multimodal_prefill_mrope_qk", text)
            self.assertIn("mrope_qk_imrope_positions", text)
            self.assertIn("ck_multimodal_prefill_deepstack_add(CKModel *model, int layer, int num_tokens)", text)
            self.assertIn("ck_multimodal_prefill_deepstack_add(model, 0, num_tokens);", text)
            self.assertIn("else if (debug_mlp_down_fp32 && ck_debug_mlp_down_fp32_input != NULL) {", text)
            self.assertIn("gemm_nt_q6_k(\n            ck_debug_mlp_down_fp32_input,", text)
            self.assertIn("gemm_nt_q6_k_q8_k(\n            (const void*)(model->bump + A_MAIN_STREAM_Q8),", text)
            self.assertIn('const char *bridge_fp32_env = getenv("CK_V8_MULTIMODAL_PREFILL_FP32");', text)
            self.assertIn("int bridge_force_fp32 = bridge_fp32_env ? (atoi(bridge_fp32_env) != 0) : 0;", text)
            self.assertIn("if (ck_multimodal_prefill_bridge_is_active() && bridge_force_fp32) {", text)
            self.assertIn("debug_outproj_fp32 = 1;", text)
            self.assertIn("debug_mlp_down_fp32 = 1;", text)
            self.assertIn("g_multimodal_prefill_total_tokens = total_tokens;", text)
            self.assertIn("g_multimodal_prefill_prefix_start = prefix_start;", text)
            self.assertIn("g_multimodal_prefill_prefix_tokens = prefix_tokens;", text)
            self.assertIn("int rc = ck_embed_tokens_at(g_model, tokens_after, tokens_after_count, 0);", text)
            self.assertIn("ck_prefill_from_embedded_range(g_model, tokens_before_count, 0);", text)
            self.assertIn("ck_prefill_from_embedded_range(g_model, prefix_tokens, tokens_before_count);", text)
            self.assertIn("ck_prefill_from_embedded_range(g_model, tokens_after_count, tokens_before_count + prefix_tokens);", text)
            self.assertIn("kv_cache_store_batch_f16(", text)
            self.assertIn(
                "int debug_outproj_fp32 = debug_outproj_env ? (atoi(debug_outproj_env) != 0) : 0;",
                text,
            )
            self.assertIn(
                "int debug_mlp_down_fp32 = debug_mlp_down_env ? (atoi(debug_mlp_down_env) != 0) : 0;",
                text,
            )
            self.assertIn("return ck_model_forward_mixed_ex(prefix_embeddings, prefix_tokens, (256), tokens, token_count, output);", text)
            self.assertNotIn("static int g_bridge_deepstack_active;", text)
            self.assertNotIn("static void ck_decode_embedded(CKModel *model)", text)
            self.assertNotIn("static int ck_bridge_forward_staged", text)

    def test_qwen3vl_decoder_codegen_without_prefill_layout_keeps_prefill_bridge_api(self) -> None:
        manifest = _make_qwen3vl_decoder_manifest()

        with tempfile.TemporaryDirectory(prefix="v8_codegen_qwen3vl_decode_bridge_") as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "weights_manifest.json"
            prefill_ir1 = tmp / "ir1_prefill.json"
            prefill_layout = tmp / "layout_prefill.json"
            prefill_lowered = tmp / "lowered_prefill.json"
            prefill_call = tmp / "call_prefill.json"
            decode_ir1 = tmp / "ir1_decode.json"
            decode_layout = tmp / "layout_decode.json"
            decode_lowered = tmp / "lowered_decode.json"
            decode_call = tmp / "call_decode.json"
            c_path = tmp / "decoder_v8_qwen3vl_decode_bridge.c"

            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            for mode, ir1_path, layout_path, lowered_path, call_path in (
                ("prefill", prefill_ir1, prefill_layout, prefill_lowered, prefill_call),
                ("decode", decode_ir1, decode_layout, decode_lowered, decode_call),
            ):
                rc = build_ir_v8.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--mode",
                        mode,
                        "--output",
                        str(ir1_path),
                        "--layout-output",
                        str(layout_path),
                        "--lowered-output",
                        str(lowered_path),
                        "--call-output",
                        str(call_path),
                    ]
                )
                self.assertEqual(rc, 0, msg=f"build_ir_v8 failed for mode={mode}")

            result = subprocess.run(
                [
                    sys.executable,
                    str(V8_CODEGEN_PATH),
                    "--ir",
                    str(decode_call),
                    "--prefill",
                    str(prefill_call),
                    "--layout",
                    str(decode_layout),
                    "--output",
                    str(c_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            text = c_path.read_text(encoding="utf-8")
            import hashlib
            entries = json.loads(c_path.with_suffix(".entries.json").read_text())
            self.assertEqual(entries["generated_c_sha256"], hashlib.sha256(text.encode()).hexdigest())
            self.assertEqual(entries["embedded_decode_entry"]["input_contract"]["shape"], [1, 256])
            self.assertTrue(entries["embedded_decode_entry"]["after_operations"])

            self.assertIn("static void ck_prefill_from_embedded", text)
            self.assertIn("CK_EXPORT int ck_model_forward_segments_grid_ex", text)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed_grid_ex", text)
            self.assertIn("ck_multimodal_prefill_bridge_prepare", text)
            self.assertIn("ck_multimodal_prefill_bridge_next_text_pos", text)
            self.assertIn("ck_multimodal_prefill_mrope_qk", text)
            self.assertIn("mrope_qk_imrope_positions", text)
            self.assertIn("ck_multimodal_prefill_deepstack_add(model, 0, num_tokens);", text)
            self.assertIn("static void ck_decode_embedded(CKModel *model)", text)
            self.assertIn("static int ck_bridge_forward_staged", text)
            self.assertIn("g_bridge_deepstack_slices", text)
            self.assertIn("ck_bridge_forward_staged(g_model, total_tokens);", text)

            make_result = subprocess.run(
                [
                    "make",
                    "build/libckernel_engine.so",
                    "AVX_FLAGS=-mavx2 -mfma -mf16c -mssse3",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(make_result.returncode, 0, msg=make_result.stderr)

            so_path = tmp / "decoder_v8_qwen3vl_decode_bridge.so"
            compile_result = subprocess.run(
                [
                    "cc",
                    "-shared",
                    "-fPIC",
                    "-O3",
                    "-fopenmp",
                    "-Iinclude",
                    "-Iversion/v8/src",
                    str(c_path),
                    "version/v8/src/ckernel_model_load_v8.c",
                    "version/v8/src/ck_parallel_decode_v8.c",
                    "version/v8/src/ck_parallel_prefill_v8.c",
                    "-Lbuild",
                    "-lckernel_engine",
                    f"-Wl,-rpath,{BUILD_DIR}",
                    "-o",
                    str(so_path),
                    "-lm",
                    "-lpthread",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(compile_result.returncode, 0, msg=compile_result.stderr)


    def test_qwen3vl_decoder_codegen_emits_deepstack_bridge_api_with_parity_dump(self) -> None:
        manifest = _make_qwen3vl_decoder_manifest()

        with tempfile.TemporaryDirectory(prefix="v8_codegen_qwen3vl_deepstack_bridge_dump_") as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "weights_manifest.json"
            prefill_ir1 = tmp / "ir1_prefill.json"
            prefill_layout = tmp / "layout_prefill.json"
            prefill_lowered = tmp / "lowered_prefill.json"
            prefill_call = tmp / "call_prefill.json"
            decode_ir1 = tmp / "ir1_decode.json"
            decode_layout = tmp / "layout_decode.json"
            decode_lowered = tmp / "lowered_decode.json"
            decode_call = tmp / "call_decode.json"
            c_path = tmp / "decoder_v8_qwen3vl_bridge_dump.c"

            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            for mode, ir1_path, layout_path, lowered_path, call_path in (
                ("prefill", prefill_ir1, prefill_layout, prefill_lowered, prefill_call),
                ("decode", decode_ir1, decode_layout, decode_lowered, decode_call),
            ):
                rc = build_ir_v8.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--mode",
                        mode,
                        "--output",
                        str(ir1_path),
                        "--layout-output",
                        str(layout_path),
                        "--lowered-output",
                        str(lowered_path),
                        "--call-output",
                        str(call_path),
                    ]
                )
                self.assertEqual(rc, 0, msg=f"build_ir_v8 failed for mode={mode}")

            result = subprocess.run(
                [
                    sys.executable,
                    str(V8_CODEGEN_PATH),
                    "--ir",
                    str(decode_call),
                    "--prefill",
                    str(prefill_call),
                    "--prefill-layout",
                    str(prefill_layout),
                    "--layout",
                    str(decode_layout),
                    "--parity-dump",
                    "--output",
                    str(c_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            text = c_path.read_text(encoding="utf-8")
            self.assertIn("#ifdef CK_PARITY_DUMP", text)
            self.assertIn("ck_multimodal_prefill_deepstack_add(model, 0, num_tokens);", text)
            self.assertNotIn("g_bridge_deepstack_slices + 0", text)

    def test_decoder_codegen_with_prefill_emits_multimodal_bridge_api(self) -> None:
        manifest = _make_qwen3_decoder_manifest()

        with tempfile.TemporaryDirectory(prefix="v8_codegen_bridge_") as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "weights_manifest.json"
            prefill_ir1 = tmp / "ir1_prefill.json"
            prefill_layout = tmp / "layout_prefill.json"
            prefill_lowered = tmp / "lowered_prefill.json"
            prefill_call = tmp / "call_prefill.json"
            decode_ir1 = tmp / "ir1_decode.json"
            decode_layout = tmp / "layout_decode.json"
            decode_lowered = tmp / "lowered_decode.json"
            decode_call = tmp / "call_decode.json"
            c_path = tmp / "decoder_v8_bridge.c"

            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            for mode, ir1_path, layout_path, lowered_path, call_path in (
                ("prefill", prefill_ir1, prefill_layout, prefill_lowered, prefill_call),
                ("decode", decode_ir1, decode_layout, decode_lowered, decode_call),
            ):
                rc = build_ir_v8.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--mode",
                        mode,
                        "--output",
                        str(ir1_path),
                        "--layout-output",
                        str(layout_path),
                        "--lowered-output",
                        str(lowered_path),
                        "--call-output",
                        str(call_path),
                    ]
                )
                self.assertEqual(rc, 0, msg=f"build_ir_v8 failed for mode={mode}")

            result = subprocess.run(
                [
                    sys.executable,
                    str(V8_CODEGEN_PATH),
                    "--ir",
                    str(decode_call),
                    "--prefill",
                    str(prefill_call),
                    "--prefill-layout",
                    str(prefill_layout),
                    "--layout",
                    str(decode_layout),
                    "--output",
                    str(c_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(c_path.exists())

            text = c_path.read_text(encoding="utf-8")
            self.assertIn("#define CK_HAS_PREFILL 1", text)
            self.assertIn("static void ck_prefill_from_embedded", text)
            self.assertIn("CK_EXPORT int ck_model_write_embeddings", text)
            self.assertIn("CK_EXPORT int ck_model_write_embeddings_ex", text)
            self.assertIn("CK_EXPORT int ck_model_embed_tokens_at", text)
            self.assertIn("CK_EXPORT int ck_model_forward_from_embeddings", text)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed", text)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed_ex", text)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed_grid_ex", text)
            self.assertIn("CK_EXPORT intptr_t ck_model_get_named_activation_runtime_offset", text)
            self.assertIn("CK_EXPORT intptr_t ck_model_get_named_activation_nbytes", text)
            self.assertIn("CK_EXPORT uintptr_t ck_model_get_named_activation_ptr", text)
            self.assertIn("rope_precompute_cache(", text)
            self.assertNotIn("/* No pre-weights init ops */", text)
            self.assertIn("logits (last-only)", text)
            self.assertNotIn("logits (last-only exact GEMM contract)", text)
            self.assertNotIn("copy_last_logits (prefill fixup)", text)
            self.assertNotIn("static void ck_decode_embedded", text)
            self.assertNotIn("static int ck_bridge_forward_staged", text)

    def test_prefill_codegen_emits_multimodal_bridge_api(self) -> None:
        manifest = _make_qwen3vl_decoder_manifest()

        with tempfile.TemporaryDirectory(prefix="v8_codegen_prefill_bridge_") as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "weights_manifest.json"
            prefill_ir1 = tmp / "ir1_prefill.json"
            prefill_layout = tmp / "layout_prefill.json"
            prefill_lowered = tmp / "lowered_prefill.json"
            prefill_call = tmp / "call_prefill.json"
            c_path = tmp / "decoder_v8_prefill_bridge.c"

            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            rc = build_ir_v8.main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--mode",
                    "prefill",
                    "--output",
                    str(prefill_ir1),
                    "--layout-output",
                    str(prefill_layout),
                    "--lowered-output",
                    str(prefill_lowered),
                    "--call-output",
                    str(prefill_call),
                ]
            )
            self.assertEqual(rc, 0)

            result = subprocess.run(
                [
                    sys.executable,
                    str(V8_CODEGEN_PATH),
                    "--ir",
                    str(prefill_call),
                    "--layout",
                    str(prefill_layout),
                    "--output",
                    str(c_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            text = c_path.read_text(encoding="utf-8")
            self.assertIn("static void ck_prefill_from_embedded", text)
            self.assertIn("CK_EXPORT int ck_model_write_embeddings", text)
            self.assertIn("CK_EXPORT int ck_model_write_embeddings_ex", text)
            self.assertIn("CK_EXPORT int ck_model_embed_tokens_at", text)
            self.assertIn("CK_EXPORT int ck_model_forward_from_embeddings", text)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed", text)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed_ex", text)
            self.assertIn("CK_EXPORT int ck_model_forward_mixed_grid_ex", text)
            self.assertIn("if (prefix_grid_x > 0 && prefix_grid_y > 0 && prefix_grid_x * prefix_grid_y != prefix_tokens) return -10;", text)
            self.assertIn("kv_cache_store_batch_f16(", text)
            self.assertNotIn("static void kv_cache_batch_copy(", text)
            self.assertNotIn("vocab_size * sizeof(float)", text)
            self.assertIn("transpose_v_to_head_major layer=0", text)
            self.assertIn("float *buf = (float*)(model->bump + A_V_SCRATCH);", text)
            self.assertIn("ck_multimodal_prefill_bridge_prepare", text)
            self.assertIn("ck_multimodal_prefill_bridge_next_text_pos", text)
            self.assertIn("model->rope_pos = ck_multimodal_prefill_bridge_is_active() ? ck_multimodal_prefill_bridge_next_text_pos() : prefill_rope_start_pos + num_tokens;", text)
            self.assertIn("ck_prefill_from_embedded_range(g_model, prefix_tokens, tokens_before_count);", text)
            self.assertIn("ck_decode(g_model, tokens[i]);", text)

    def test_decoder_parity_dump_emits_decode_attention_kqv_dump(self) -> None:
        manifest = _make_qwen3_decoder_manifest()

        with tempfile.TemporaryDirectory(prefix="v8_codegen_bridge_dump_") as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "weights_manifest.json"
            prefill_ir1 = tmp / "ir1_prefill.json"
            prefill_layout = tmp / "layout_prefill.json"
            prefill_lowered = tmp / "lowered_prefill.json"
            prefill_call = tmp / "call_prefill.json"
            decode_ir1 = tmp / "ir1_decode.json"
            decode_layout = tmp / "layout_decode.json"
            decode_lowered = tmp / "lowered_decode.json"
            decode_call = tmp / "call_decode.json"
            c_path = tmp / "decoder_v8_bridge_dump.c"

            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            for mode, ir1_path, layout_path, lowered_path, call_path in (
                ("prefill", prefill_ir1, prefill_layout, prefill_lowered, prefill_call),
                ("decode", decode_ir1, decode_layout, decode_lowered, decode_call),
            ):
                rc = build_ir_v8.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--mode",
                        mode,
                        "--output",
                        str(ir1_path),
                        "--layout-output",
                        str(layout_path),
                        "--lowered-output",
                        str(lowered_path),
                        "--call-output",
                        str(call_path),
                    ]
                )
                self.assertEqual(rc, 0, msg=f"build_ir_v8 failed for mode={mode}")

            result = subprocess.run(
                [
                    sys.executable,
                    str(V8_CODEGEN_PATH),
                    "--ir",
                    str(decode_call),
                    "--prefill",
                    str(prefill_call),
                    "--prefill-layout",
                    str(prefill_layout),
                    "--layout",
                    str(decode_layout),
                    "--output",
                    str(c_path),
                    "--parity-dump",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            text = c_path.read_text(encoding="utf-8")
            self.assertIn('ck_dump_tensor((float*)(model->bump + A_ATTN_SCRATCH), 0, "kqv_out", NUM_HEADS * HEAD_DIM);', text)


class EmbeddedEntryContractTests(unittest.TestCase):
    def fixture(self):
        from embedded_entry_contract_v8 import plan_embedded_decode_entry
        x = "(float*)model->bump"
        def arg(name, expr, source, buffer=None):
            result = dict(name=name, expr=expr, source=source)
            if buffer:
                result["buffer_ref"] = buffer
            return result
        embedding = dict(idx=0, op="dense_embedding_lookup", section="header", layer=-1,
                         args=[arg("output", x, "output:output", "embedded_input")])
        add = dict(op="residual_add", function="ck_residual_add_token_major_parallel_dispatch",
                   section="body", layer=0,
                   call_abi=dict(owner="kernel_map", kernel_id="ck_residual_add_token_major"),
                   args=[arg("a", x, "activation:a", "embedded_input"),
                         arg("b", "ones", "activation:b", "ones"),
                         arg("out", x, "output:out", "embedded_input"),
                         arg("tokens", "1", "dim:seq_len"),
                         arg("aligned_embed_dim", "4", "dim:embed_dim")])
        ops = [embedding] + [dict(add, idx=i) for i in range(1,4)]
        ops.append(dict(idx=4, op="fixture_scale", function="double_row", section="body", layer=0,
                        args=[arg("out", x, "output:out", "embedded_input")]))
        config = dict(embed_dim=4, num_deepstack_layers=1,
                      multimodal_bridge_contract=dict(prefix_policy="test"))
        return ops, config, plan_embedded_decode_entry(ops, config)

    def test_boundaries_are_not_residual_counts(self):
        import copy
        from embedded_entry_contract_v8 import layer_output_boundaries, validate_embedded_decode_entry
        ops, config, plan = self.fixture()
        self.assertEqual(layer_output_boundaries(ops), {0: 4})
        self.assertEqual(set(plan["after_operations"]), {"4"})
        bad = copy.deepcopy(plan)
        bad["after_operations"]["2"] = bad["after_operations"].pop("4")
        with self.assertRaises(ValueError):
            validate_embedded_decode_entry(bad, ops, config)
        with self.assertRaises(ValueError):
            layer_output_boundaries([dict(section="body", layer=0),
                                     dict(section="body", layer=1),
                                     dict(section="body", layer=0)])
        bad_provider = copy.deepcopy(ops)
        for operation in bad_provider:
            if operation.get("op") == "residual_add":
                operation["function"] = "undeclared_residual"
        from embedded_entry_contract_v8 import plan_embedded_decode_entry
        with self.assertRaises(ValueError):
            plan_embedded_decode_entry(bad_provider, config)
        bad = copy.deepcopy(ops)
        bad[-1]["args"][0]["buffer_ref"] = "unused"
        with self.assertRaises(ValueError):
            from embedded_entry_contract_v8 import plan_embedded_decode_entry
            plan_embedded_decode_entry(bad, config)

    def test_raw_embeddings_scale_once_like_token_and_legacy_entries(self):
        from codegen_core_v8 import emit_decode_function
        from embedded_entry_contract_v8 import plan_embedded_decode_entry
        ops, config, plan = self.fixture()
        self.assertEqual(plan["input_contract"]["embedding_values"], "raw_before_model_scaling")
        with self.assertRaisesRegex(ValueError, "available layer boundaries"):
            plan_embedded_decode_entry(ops, dict(config, num_deepstack_layers=2))
        ops[0]["function"] = "copy_embedding"
        engine = ROOT / "build/libckernel_engine.so"
        if not engine.is_file():
            self.skipTest("native engine asset required")
        prefix = r"""
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <math.h>
#define EMBED_DIM 4
#define A_EMBEDDED_INPUT 0
#define A_LOGITS 0
typedef struct { uint8_t *bump, *activations; int pos, rope_pos, bridge_has_explicit_positions; } CKModel;
static float ones[4] = {1,1,1,1};
static int g_bridge_deepstack_active = 0;
static float g_bridge_deepstack_slices[4] = {10,10,10,10};
void ck_residual_add_token_major_parallel_dispatch(const float*,const float*,float*,int,int);
static void copy_embedding(float *out) { for(int i=0;i<4;i++) out[i] = i+1; }
static void double_row(float *out) { for(int i=0;i<4;i++) out[i] *= 2; }
static void ck_debug_export_hidden(CKModel *m,int l,const char *n,const float *x,size_t c) {}
static void ck_debug_import_checkpoint(CKModel *m,int l,const char *n,float *x,size_t c) {}
"""
        for scaling in (False, True):
            with self.subTest(scaling=scaling), tempfile.TemporaryDirectory() as tmp:
                normal = emit_decode_function(ops, 0, "MEM", config=config,
                    store_token=False, scale_embeddings_sqrt_dim=scaling)
                embedded = emit_decode_function(ops, 0, "MEM", config=config,
                    function_name="ck_decode_embedded", store_token=False,
                    entry_contract=plan, scale_embeddings_sqrt_dim=scaling)
                self.assertEqual(embedded.count("const float emb_scale"), int(scaling))
                # The former extractor removed the lookup, retaining subsequent
                # scaling. Reproduce that bounded behavior only in this oracle.
                lookup_start = normal.index("    copy_embedding(")
                lookup_end = normal.index(");", lookup_start) + 2
                legacy = (normal[:lookup_start] + normal[lookup_end:]).replace(
                    "ck_decode(", "legacy_decode(", 1)
                factor = 2 if scaling else 1
                suffix = r"""
int main(void) {
    float token_data[4] = {0}, imported[4] = {1,2,3,4}, old[4] = {1,2,3,4};
    CKModel a = {(uint8_t*)token_data,(uint8_t*)token_data,0,0,0};
    CKModel b = {(uint8_t*)imported,(uint8_t*)imported,0,0,0};
    CKModel c = {(uint8_t*)old,(uint8_t*)old,0,0,0};
    ck_decode(&a, 0); ck_decode_embedded(&b); legacy_decode(&c, 0);
    for(int i=0;i<4;i++) {
        float expected = ((i+1)*FACTOR+3)*2;
        if(token_data[i] != expected || imported[i] != expected || old[i] != expected) return 1;
    }
    return 0;
}
""".replace("FACTOR", str(factor))
                path = Path(tmp)
                (path / "host.c").write_text(prefix + normal + embedded + legacy + suffix)
                built = subprocess.run(["cc", "-std=c11", str(path / "host.c"), str(engine),
                    "-Wl,-rpath," + str(engine.parent), "-lm", "-o", str(path / "host")],
                    text=True, capture_output=True)
                self.assertEqual(built.returncode, 0, built.stderr)
                run = subprocess.run([str(path / "host")], text=True, capture_output=True)
                self.assertEqual(run.returncode, 0, run.stderr)

    def test_generated_nontransformer_entry_executes_connection(self):
        from codegen_core_v8 import emit_decode_function
        ops, config, plan = self.fixture()
        emitted = emit_decode_function(ops, 0, "MEM", config=config,
                                       function_name="ck_decode_embedded", store_token=False,
                                       entry_contract=plan)
        self.assertNotIn("embedding_lookup", emitted)
        self.assertNotIn("int32_t token", emitted)
        # Exercise the real residual provider. Three sums followed by scaling
        # distinguish the declared layer boundary from the former second-sum rule.
        prefix = r"""
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
typedef struct { uint8_t *bump, *activations; int pos, rope_pos, bridge_has_explicit_positions; } CKModel;
static float ones[4] = {1,1,1,1};
static int g_bridge_deepstack_active = 1;
static float g_bridge_deepstack_slices[4] = {10,10,10,10};
void ck_residual_add_token_major_parallel_dispatch(const float*,const float*,float*,int,int);
static void double_row(float *out) { for(int i=0;i<4;i++) out[i] *= 2; }
static void ck_debug_export_hidden(CKModel *m,int l,const char *n,const float *x,size_t c) {}
static void ck_debug_import_checkpoint(CKModel *m,int l,const char *n,float *x,size_t c) {}
"""
        suffix = r"""
int main(void) {
    float data[4] = {1,2,3,4}; CKModel model = {(uint8_t*)data, (uint8_t*)data, 0,0,0};
    ck_decode_embedded(&model);
    for(int i=0;i<4;i++) if(data[i] != (i+1+3)*2+10) return 1;
    if(model.pos != 1 || model.rope_pos != 1) return 2;
    g_bridge_deepstack_active = 0;
    ck_decode_embedded(&model);
    for(int i=0;i<4;i++) if(data[i] != (((i+1+3)*2+10)+3)*2) return 3;
    return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix="embedded-entry-native-") as tmp:
            path = Path(tmp)
            (path / "host.c").write_text(prefix + emitted + suffix)
            engine = ROOT / "build/libckernel_engine.so"
            if not engine.exists():
                self.skipTest("native engine asset required")
            built = subprocess.run(["cc", "-std=c11", str(path / "host.c"), str(engine),
                                    "-Wl,-rpath," + str(engine.parent), "-o", str(path / "host")],
                                   text=True, capture_output=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(path / "host")], text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
