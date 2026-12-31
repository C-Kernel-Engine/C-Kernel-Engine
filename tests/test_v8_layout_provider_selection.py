import importlib.util
import ctypes
import copy
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "version" / "v8" / "scripts" / "resolve_layout_chain_v8.py"
SPEC = importlib.util.spec_from_file_location("resolve_layout_chain_v8", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
resolver = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = resolver
SPEC.loader.exec_module(resolver)

BUILD_IR_SCRIPT = ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"
sys.path.insert(0, str(BUILD_IR_SCRIPT.parent))
from codegen_core_v8 import emit_op as emit_core_op
BUILD_IR_SPEC = importlib.util.spec_from_file_location("build_ir_v8_layout_test", BUILD_IR_SCRIPT)
assert BUILD_IR_SPEC is not None and BUILD_IR_SPEC.loader is not None
build_ir = importlib.util.module_from_spec(BUILD_IR_SPEC)
BUILD_IR_SPEC.loader.exec_module(build_ir)

CODEGEN_SCRIPT = ROOT / "version" / "v8" / "scripts" / "codegen_prefill_v8.py"
CODEGEN_SPEC = importlib.util.spec_from_file_location("codegen_prefill_v8_layout_test", CODEGEN_SCRIPT)
assert CODEGEN_SPEC is not None and CODEGEN_SPEC.loader is not None
codegen = importlib.util.module_from_spec(CODEGEN_SPEC)
CODEGEN_SPEC.loader.exec_module(codegen)

CODEGEN_CORE_SCRIPT = ROOT / "version" / "v8" / "scripts" / "codegen_core_v8.py"
CODEGEN_CORE_SPEC = importlib.util.spec_from_file_location(
    "codegen_core_v8_layout_test", CODEGEN_CORE_SCRIPT
)
assert CODEGEN_CORE_SPEC is not None and CODEGEN_CORE_SPEC.loader is not None
codegen_core = importlib.util.module_from_spec(CODEGEN_CORE_SPEC)
CODEGEN_CORE_SPEC.loader.exec_module(codegen_core)


def provider(provider_id, role, layout, priority, placement="local"):
    field = "outputs" if role == "producer" else "inputs"
    port = "y" if role == "producer" else "x"
    return {
        "id": provider_id,
        "selection": {"priority": priority},
        field: [{"name": port, "layout": layout, "placement": placement}],
    }


class LayoutProviderSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="cke-layout-provider-")
        cls._lib_path = Path(cls._tmp.name) / "liblayout.so"
        subprocess.run(
            [
                "gcc", "-std=c11", "-O2", "-shared", "-fPIC",
                str(ROOT / "src" / "kernels" / "layout_kernels.c"),
                "-o", str(cls._lib_path),
            ],
            check=True,
        )
        cls._lib = ctypes.CDLL(str(cls._lib_path))
        signature = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        cls._lib.ck_layout_token_to_head_f32.argtypes = signature
        cls._lib.ck_layout_head_to_token_f32.argtypes = signature

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_layout_providers_are_bit_exact_in_both_directions(self):
        tokens, heads, dim = 7, 3, 5
        source = array("f", (float(index) / 7.0 for index in range(tokens * heads * dim)))
        head = array("f", [0.0]) * len(source)
        restored = array("f", [0.0]) * len(source)
        src_ptr = (ctypes.c_float * len(source)).from_buffer(source)
        head_ptr = (ctypes.c_float * len(head)).from_buffer(head)
        restored_ptr = (ctypes.c_float * len(restored)).from_buffer(restored)
        self._lib.ck_layout_token_to_head_f32(
            src_ptr, head_ptr, tokens, heads, dim
        )
        self._lib.ck_layout_head_to_token_f32(
            head_ptr, restored_ptr, heads, tokens, dim
        )
        self.assertEqual(source.tobytes(), restored.tobytes())

    def test_prefill_transpose_temporary_covers_wide_q_at_context_boundary(self):
        # Qwen3-0.6B has a 1024-wide hidden stream but a 2048-wide Q view.
        # The generated layout bridge writes the full Q view to A_LAYER_OUTPUT.
        config = {
            "model": "qwen3", "embed_dim": 1024, "num_heads": 16,
            "num_kv_heads": 8, "head_dim": 128,
            "intermediate_size": 3072, "context_length": 1024,
            "vocab_size": 151936, "num_layers": 1,
        }
        for tokens in (1, 880, 1024):
            with self.subTest(tokens=tokens):
                specs = build_ir.build_activation_specs(dict(config), "prefill", tokens)
                manifest = {"config": dict(config), "entries": [], "template": {}}
                with contextlib.redirect_stdout(io.StringIO()):
                    layout = build_ir.generate_memory_layout(
                        [], manifest, {}, "prefill", tokens,
                    )
                buffers = {
                    item["name"]: item
                    for item in layout["memory"]["activations"]["buffers"]
                }
                expected = tokens * 16 * 128 * 4
                self.assertGreater(expected, tokens * config["embed_dim"] * 4)
                self.assertEqual(specs["layer_output"]["size"], expected)
                self.assertEqual(buffers["layer_output"]["size"], expected)
                self.assertGreaterEqual(buffers["layer_output"]["size"],
                                        buffers["q_scratch"]["size"])
                self.assertGreaterEqual(buffers["layer_output"]["size"],
                                        buffers["attn_scratch"]["size"])

    def test_emitted_prefill_layout_bridges_execute_resolved_geometry(self):
        tokens, heads, layer_dim, global_dim = 4, 3, 5, 9
        elements = tokens * heads * layer_dim
        guard = 8
        q_offset = guard
        attn_offset = q_offset + elements + guard
        scratch_offset = attn_offset + elements + guard
        total = scratch_offset + elements + guard
        ops = [
            {
                "op": "transpose_qkv_to_head_major",
                "function": "transpose_inplace",
                "layer": 7,
                "args": [],
            },
            {
                "op": "q_norm",
                "function": "q_norm_forward",
                "layer": 7,
                "args": [
                    {"name": "num_heads", "expr": str(heads)},
                    {"name": "num_tokens", "expr": str(tokens)},
                    {"name": "head_dim", "expr": str(layer_dim)},
                ],
            },
            {
                "op": "transpose_attn_out_to_token_major",
                "function": "transpose_inplace",
                "layer": 7,
                "args": [],
            },
        ]
        codegen._annotate_kv_transpose_roles(ops)
        to_head = codegen.emit_prefill_op(
            ops[0], 1, {"num_heads": heads, "head_dim": global_dim}
        )
        to_token = codegen.emit_prefill_op(
            ops[2], 2, {"num_heads": heads, "head_dim": global_dim}
        )

        with tempfile.TemporaryDirectory(prefix="cke-generated-layout-") as td:
            root = Path(td)
            source_path = root / "generated_layout.c"
            library_path = root / "libgenerated_layout.so"
            source_path.write_text(
                f"""
#include <stddef.h>
#include <string.h>

typedef struct {{ unsigned char *bump; }} CKModel;
void ck_layout_token_to_head_f32(const float *, float *, int, int, int);
void ck_layout_head_to_token_f32(const float *, float *, int, int, int);

#define A_Q_SCRATCH ((size_t){q_offset} * sizeof(float))
#define A_ATTN_SCRATCH ((size_t){attn_offset} * sizeof(float))
#define A_LAYER_OUTPUT ((size_t){scratch_offset} * sizeof(float))

int run_generated_layout(float *arena, int num_tokens) {{
    CKModel storage = {{ (unsigned char *)arena }};
    CKModel *model = &storage;
{to_head}
    memcpy(
        model->bump + A_ATTN_SCRATCH,
        model->bump + A_Q_SCRATCH,
        (size_t){elements} * sizeof(float));
{to_token}
    return 0;
}}
""",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "gcc", "-std=c11", "-O2", "-shared", "-fPIC",
                    str(source_path),
                    str(ROOT / "src" / "kernels" / "layout_kernels.c"),
                    "-o", str(library_path),
                ],
                check=True,
            )
            library = ctypes.CDLL(str(library_path))
            library.run_generated_layout.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int
            ]
            library.run_generated_layout.restype = ctypes.c_int

            sentinel = 0xA5A5A5A5
            arena_bits = (ctypes.c_uint32 * total)(*[sentinel] * total)
            arena_floats = ctypes.cast(
                arena_bits, ctypes.POINTER(ctypes.c_float)
            )
            values = [
                float(1000 * token + 100 * head + channel) + 0.25
                for token in range(tokens)
                for head in range(heads)
                for channel in range(layer_dim)
            ]
            for index, value in enumerate(values):
                arena_floats[q_offset + index] = value

            self.assertEqual(library.run_generated_layout(arena_floats, tokens), 0)

            expected_head = [0.0] * elements
            for token in range(tokens):
                for head in range(heads):
                    for channel in range(layer_dim):
                        source_index = (token * heads + head) * layer_dim + channel
                        target_index = (head * tokens + token) * layer_dim + channel
                        expected_head[target_index] = values[source_index]
            self.assertEqual(
                [arena_floats[q_offset + index] for index in range(elements)],
                expected_head,
            )
            self.assertEqual(
                [arena_floats[attn_offset + index] for index in range(elements)],
                values,
            )
            for start, stop in (
                (0, q_offset),
                (q_offset + elements, attn_offset),
                (attn_offset + elements, scratch_offset),
                (scratch_offset + elements, total),
            ):
                self.assertTrue(
                    all(arena_bits[index] == sentinel for index in range(start, stop))
                )

    def test_checked_in_layout_converters_match_physical_schema(self):
        schema = json.loads(
            (ROOT / "version" / "v8" / "schemas" / "kernel_physical_layout.schema.json").read_text()
        )
        validator = Draft202012Validator(schema)
        maps = ROOT / "version" / "v8" / "kernel_maps"
        checked = 0
        for path in maps.glob("*.json"):
            document = json.loads(path.read_text())
            if not isinstance(document.get("layout_conversion"), dict):
                continue
            checked += 1
            conversion = document["layout_conversion"]
            for key in ("from_layout", "to_layout"):
                errors = list(validator.iter_errors({"layout": conversion[key]}))
                self.assertEqual(errors, [], path.name)
            self.assertGreater(conversion.get("cost_rank", 0), 0)
        self.assertEqual(checked, 2)

    def test_call_ir_preserves_selected_physical_provider(self):
        lowered = {
            "config": {},
            "operations": [{
                "idx": 7,
                "kernel": "layout_convert_token_to_head_f32",
                "function": "transpose_inplace",
                "op": "transpose_qkv_to_head_major",
                "layer": 0,
                "section": "body",
            }],
        }
        call_ir = build_ir.generate_ir_lower_3(lowered, "prefill")
        operation = call_ir["operations"][0]
        self.assertEqual(operation["kernel"], "layout_convert_token_to_head_f32")
        self.assertEqual(operation["function"], "ck_layout_token_to_head_f32")
        wrong = dict(lowered["operations"][0], kernel="layout_convert_head_to_token_f32")
        with self.assertRaisesRegex(RuntimeError, "cannot implement"):
            build_ir.generate_ir_lower_3({"config": {}, "operations": [wrong]}, "prefill")
        wrong = dict(lowered["operations"][0], function="unrelated_function")
        with self.assertRaisesRegex(RuntimeError, "LoweredIR carries"):
            build_ir.generate_ir_lower_3({"config": {}, "operations": [wrong]}, "prefill")
        self.assertEqual(
            operation["resolved_physical_execution"]["layout_conversion"]["to_layout"],
            "head_major_contiguous",
        )

    def test_kv_layout_bridge_uses_resolved_multitoken_geometry(self):
        tokens, heads, dim = 4, 2, 3
        elements = tokens * heads * dim
        lowered = {
            "config": {},
            "operations": [{
                "idx": 0,
                "kernel": "layout_convert_token_to_head_f32",
                "function": "transpose_inplace",
                "op": "transpose_kv_to_head_major",
                "layer": 0,
                "section": "body",
                "params": {"_m": tokens, "num_kv_heads": heads, "head_dim": dim},
            }],
        }
        call = build_ir.generate_ir_lower_3(lowered, "prefill")["operations"][0]
        self.assertEqual(call["layout_bridge"], {
            "num_tokens": tokens, "num_kv_heads": heads, "head_dim": dim,
        })
        with self.assertRaisesRegex(ValueError, "unresolved geometry"):
            emit_core_op({"op": "transpose_kv_to_head_major", "layer": 0})

        guard = 8
        k_offset = guard
        v_offset = k_offset + elements + guard
        scratch_offset = v_offset + elements + guard
        total = scratch_offset + elements + guard
        k_op = dict(call, _is_k=True)
        v_op = dict(call, _is_k=False)
        with tempfile.TemporaryDirectory(prefix="cke-kv-layout-") as td:
            source = Path(td) / "layout.c"
            library_path = Path(td) / "layout.so"
            source.write_text(f"""
#include <stddef.h>
#include <string.h>
typedef struct {{ unsigned char *bump; }} CKModel;
#define A_K_SCRATCH ((size_t){k_offset} * sizeof(float))
#define A_V_SCRATCH ((size_t){v_offset} * sizeof(float))
#define A_LAYER_OUTPUT ((size_t){scratch_offset} * sizeof(float))
static void ck_debug_export_hidden(CKModel *model, int layer, const char *name,
                                   const float *data, size_t count) {{
    (void)model; (void)layer; (void)name; (void)data; (void)count;
}}
void run(float *arena) {{
    CKModel storage = {{ (unsigned char *)arena }};
    CKModel *model = &storage;
{emit_core_op(k_op)}
{emit_core_op(v_op)}
}}
""", encoding="utf-8")
            subprocess.run(["cc", "-std=c11", "-O2", "-shared", "-fPIC", str(source),
                            "-o", str(library_path)], check=True)
            library = ctypes.CDLL(str(library_path))
            library.run.argtypes = [ctypes.POINTER(ctypes.c_float)]
            sentinel = 0xA5A5A5A5
            bits = (ctypes.c_uint32 * total)(*[sentinel] * total)
            floats = ctypes.cast(bits, ctypes.POINTER(ctypes.c_float))
            for index in range(elements):
                floats[k_offset + index] = float(index + 1)
                floats[v_offset + index] = float(100 + index)
            library.run(floats)
            expected = [
                float(1 + (token * heads + head) * dim + channel)
                for head in range(heads) for token in range(tokens) for channel in range(dim)
            ]
            self.assertEqual([floats[k_offset + i] for i in range(elements)], expected)
            self.assertEqual([floats[v_offset + i] for i in range(elements)], [x + 99 for x in expected])
            for start, stop in ((0, k_offset), (k_offset + elements, v_offset),
                                (v_offset + elements, scratch_offset),
                                (scratch_offset + elements, total)):
                self.assertTrue(all(bits[i] == sentinel for i in range(start, stop)))

    def test_attention_output_selects_direct_token_major_provider(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        managed, converter, execution = build_ir._resolve_layout_edge(
            registry,
            producer_kernel="attention_forward_causal_head_major_gqa_flash_strided",
            producer_port="out",
            consumer_kernel="gemm_nt_q8_0_q8_0",
            consumer_port="A",
        )
        self.assertTrue(managed)
        self.assertIsNone(converter)
        self.assertEqual(
            execution["provider_id"],
            "attention_forward_causal_head_major_gqa_flash_strided_token_output",
        )
        self.assertEqual(execution["output_layout"], "token_major_contiguous")
        self.assertEqual(
            execution["mixed_visual_chunk_function"],
            "attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4_token_output",
        )

    def test_bf16_vision_attention_selects_direct_token_major_provider(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        managed, converter, execution = build_ir._resolve_layout_edge(
            registry,
            producer_kernel="attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage",
            producer_port="out",
            consumer_kernel="gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage",
            consumer_port="A",
        )
        self.assertTrue(managed)
        self.assertIsNone(converter)
        self.assertEqual(
            execution["provider_id"],
            "attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage_token_output",
        )
        self.assertEqual(execution["output_layout"], "token_major_contiguous")

    def test_gemma4_attention_selects_direct_token_major_providers(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        cases = (
            (
                "attention_forward_causal_head_major_gqa_flash_strided_gemma4",
                "attention_forward_causal_head_major_gqa_flash_strided_gemma4_token_output",
            ),
            (
                "attention_forward_causal_head_major_gqa_flash_strided_sliding_gemma4",
                "attention_forward_causal_head_major_gqa_flash_strided_sliding_gemma4_token_output",
            ),
        )
        for numerical, physical in cases:
            with self.subTest(numerical=numerical):
                managed, converter, execution = build_ir._resolve_layout_edge(
                    registry,
                    producer_kernel=numerical,
                    producer_port="out",
                    consumer_kernel="gemm_nt_q8_0_q8_0",
                    consumer_port="A",
                )
                self.assertTrue(managed)
                self.assertIsNone(converter)
                self.assertEqual(execution["provider_id"], physical)
                self.assertEqual(execution["output_layout"], "token_major_contiguous")

    def test_gemma3_regular_attention_accepts_local_head_major_conversion(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        for consumer_port in ("k", "v"):
            with self.subTest(consumer_port=consumer_port):
                managed, converter, execution = build_ir._resolve_layout_edge(
                    registry,
                    producer_kernel="gemm_nt_q5_1",
                    producer_port="C",
                    consumer_kernel=(
                        "attention_forward_causal_head_major_gqa_"
                        "llama_regular_strided_sliding"
                    ),
                    consumer_port=consumer_port,
                )
                self.assertTrue(managed)
                self.assertEqual(converter, "layout_convert_token_to_head_f32")
                self.assertEqual(execution["provider_id"], "gemm_nt_q5_1")
                self.assertEqual(execution["output_layout"], "token_major_contiguous")
                self.assertEqual(execution["consumer_layout"], "head_major_contiguous")

    def test_direct_layout_provider_explicitly_aliases_numerical_owner(self):
        provider_map = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" /
             "attention_forward_causal_head_major_gqa_flash_strided_token_output.json").read_text()
        )
        self.assertEqual(
            provider_map["physical_alias_of"],
            "attention_forward_causal_head_major_gqa_flash_strided",
        )
        self.assertNotIn("numerical_capabilities", provider_map)

    def test_physical_provider_with_different_abi_fails_closed(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        mutated = copy.deepcopy(registry)
        provider = next(
            item for item in mutated["kernels"]
            if item.get("id") == "attention_forward_causal_head_major_gqa_flash_strided_token_output"
        )
        provider["call_abi"]["params"][-1]["source"] = "dim:wrong_stride"
        with self.assertRaisesRegex(RuntimeError, "does not preserve the call ABI"):
            build_ir._resolve_layout_edge(
                mutated,
                producer_kernel="attention_forward_causal_head_major_gqa_flash_strided",
                producer_port="out",
                consumer_kernel="gemm_nt_q8_0_q8_0",
                consumer_port="A",
            )

    def test_physical_provider_requires_explicit_numerical_alias(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        mutated = copy.deepcopy(registry)
        provider = next(
            item for item in mutated["kernels"]
            if item.get("id") == "attention_forward_causal_head_major_gqa_flash_strided_token_output"
        )
        provider.pop("physical_alias_of")
        managed, converter, execution = build_ir._resolve_layout_edge(
            mutated,
            producer_kernel="attention_forward_causal_head_major_gqa_flash_strided",
            producer_port="out",
            consumer_kernel="gemm_nt_q8_0_q8_0",
            consumer_port="A",
        )
        self.assertFalse(managed)
        self.assertIsNone(converter)
        self.assertIsNone(execution)

    def test_sole_output_name_is_read_from_provider_metadata(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        kernel_id = "attention_forward_causal_head_major_gqa_prefill_append_f16cache_flash_auto_qtile64"
        self.assertEqual(
            build_ir._single_kernel_port_name(registry, kernel_id, "outputs"),
            "output",
        )

    def test_attention_input_roles_resolve_direct_and_cache_ports(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        direct = "attention_forward_causal_head_major_gqa_flash_strided_token_output"
        cached = "attention_forward_causal_head_major_gqa_prefill_append_f16cache_contract"
        self.assertEqual(build_ir._attention_input_port_name(registry, direct, "q"), "q")
        self.assertEqual(build_ir._attention_input_port_name(registry, direct, "k"), "k")
        self.assertEqual(build_ir._attention_input_port_name(registry, direct, "v"), "v")
        self.assertEqual(build_ir._attention_input_port_name(registry, cached, "q"), "q")
        self.assertEqual(build_ir._attention_input_port_name(registry, cached, "k"), "k_cache")
        self.assertEqual(build_ir._attention_input_port_name(registry, cached, "v"), "v_cache")

    def test_attention_input_role_ambiguity_fails_closed(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        mutated = copy.deepcopy(registry)
        provider = next(
            item for item in mutated["kernels"]
            if item.get("id") == "attention_forward_causal_head_major_gqa_flash_strided_token_output"
        )
        provider["inputs"].append({"name": "k_cache"})
        with self.assertRaisesRegex(RuntimeError, "exactly one K input port"):
            build_ir._attention_input_port_name(mutated, provider["id"], "k")

    def test_bf16_attention_provider_declares_cache_ports(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        provider = (
            "attention_forward_causal_head_major_gqa_prefill_full_"
            "bf16cache_pytorch_contract"
        )
        for role, port in (("q", "q"), ("k", "k_cache"), ("v", "v_cache")):
            self.assertEqual(build_ir._attention_input_port_name(registry, provider, role), port)

    def test_legacy_attention_provider_keeps_semantic_port_names(self):
        provider = "legacy_attention_without_physical_ports"
        registry = {"kernels": [{"id": provider}]}
        self.assertEqual(
            build_ir._attention_input_port_name(registry, provider, "q"), "q"
        )
        self.assertEqual(
            build_ir._attention_input_port_name(registry, provider, "k"), "k"
        )
        self.assertEqual(
            build_ir._attention_input_port_name(registry, provider, "v"), "v"
        )

    def test_unknown_physical_variant_fails_closed(self):
        registry = json.loads(
            (ROOT / "version" / "v8" / "kernel_maps" / "KERNEL_REGISTRY.json").read_text()
        )
        mutated = copy.deepcopy(registry)
        provider = next(
            item for item in mutated["kernels"]
            if item.get("id") == "attention_forward_causal_head_major_gqa_flash_strided_token_output"
        )
        provider["physical_variants"]["unvalidated_function"] = "unsafe_symbol"
        with self.assertRaisesRegex(RuntimeError, "unknown physical variants"):
            build_ir._resolve_layout_edge(
                mutated,
                producer_kernel="attention_forward_causal_head_major_gqa_flash_strided",
                producer_port="out",
                consumer_kernel="gemm_nt_q8_0_q8_0",
                consumer_port="A",
            )

    def test_codegen_calls_resolved_physical_function(self):
        args = [
            {"name": name, "expr": expr}
            for name, expr in (
                ("q", "q"), ("k", "k"), ("v", "v"), ("output", "out"),
                ("num_heads", "4"), ("num_kv_heads", "2"),
                ("num_tokens", "num_tokens"), ("head_dim", "64"),
                ("aligned_head_dim", "64"), ("kv_stride_tokens", "max_seq_len"),
            )
        ]
        code = codegen.emit_prefill_op({
            "function": "attention_forward_causal_head_major_gqa_flash_strided",
            "op": "attn",
            "layer": 0,
            "args": args,
            "resolved_physical_execution": {
                "function": "attention_forward_causal_head_major_gqa_flash_strided_token_output",
                "mixed_visual_chunk_function": "attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4_token_output",
            },
        }, 1, {})
        self.assertIn("attention_forward_causal_head_major_gqa_flash_strided_token_output(", code)
        self.assertIn(
            "attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4_token_output(",
            code,
        )
        self.assertNotIn("\n    attention_forward_causal_head_major_gqa_flash_strided(", code)

    def test_decode_codegen_calls_resolved_physical_function(self):
        code = codegen_core.emit_op({
            "idx": 8,
            "function": "attention_reference",
            "op": "attn",
            "layer": 0,
            "section": "body",
            "args": [{"name": "input", "expr": "input"}],
            "resolved_physical_execution": {"function": "attention_direct_layout"},
        })
        self.assertIn("attention_direct_layout(", code)
        self.assertNotIn("\n    attention_reference(", code)

    def test_direct_compatible_chain_beats_higher_priority_converted_chain(self):
        routes = resolver.rank_layout_routes(
            [
                provider("token_fast", "producer", "token_major_contiguous", 500),
                provider("head_direct", "producer", "head_major_contiguous", 100),
            ],
            producer_port="y",
            consumers=[provider("attention", "consumer", "head_major_contiguous", 100)],
            consumer_port="x",
            converters=[{
                "id": "token_to_head",
                "from_layout": "token_major_contiguous",
                "to_layout": "head_major_contiguous",
                "cost_rank": 10,
            }],
        )
        self.assertEqual(routes[0].producer.provider_id, "head_direct")
        self.assertIsNone(routes[0].converter_id)

    def test_priority_ranks_equally_compatible_direct_providers(self):
        routes = resolver.rank_layout_routes(
            [
                provider("baseline", "producer", "head_major_contiguous", 100),
                provider("measured", "producer", "head_major_contiguous", 200),
            ],
            producer_port="y",
            consumers=[provider("attention", "consumer", "head_major_contiguous", 100)],
            consumer_port="x",
        )
        self.assertEqual(routes[0].producer.provider_id, "measured")

    def test_distributed_placement_requires_explicit_transport_converter(self):
        with self.assertRaisesRegex(RuntimeError, "no compatible physical provider chain"):
            resolver.rank_layout_routes(
                [provider("local_q", "producer", "head_major_contiguous", 100, "local")],
                producer_port="y",
                consumers=[provider("remote_attn", "consumer", "head_major_contiguous", 100, "sharded")],
                consumer_port="x",
            )

        routes = resolver.rank_layout_routes(
            [provider("local_q", "producer", "head_major_contiguous", 100, "local")],
            producer_port="y",
            consumers=[provider("remote_attn", "consumer", "head_major_contiguous", 100, "sharded")],
            consumer_port="x",
            converters=[{
                "id": "head_all_to_all",
                "from_layout": "head_major_contiguous",
                "to_layout": "head_major_contiguous",
                "from_placement": "local",
                "to_placement": "sharded",
                "cost_rank": 50,
            }],
        )
        self.assertEqual(routes[0].converter_id, "head_all_to_all")

    def test_missing_layout_fails_closed(self):
        missing = provider("bad", "producer", "head_major_contiguous", 100)
        del missing["outputs"][0]["layout"]
        with self.assertRaisesRegex(RuntimeError, "has no physical layout"):
            resolver.rank_layout_routes(
                [missing],
                producer_port="y",
                consumers=[provider("attention", "consumer", "head_major_contiguous", 100)],
                consumer_port="x",
            )

    def test_equal_rank_chains_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, "ambiguous equal-rank"):
            resolver.rank_layout_routes(
                [
                    provider("a", "producer", "head_major_contiguous", 100),
                    provider("b", "producer", "head_major_contiguous", 100),
                ],
                producer_port="y",
                consumers=[provider("attention", "consumer", "head_major_contiguous", 100)],
                consumer_port="x",
            )


if __name__ == "__main__":
    unittest.main()
