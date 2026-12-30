import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "version" / "v8" / "scripts" / "audit_kernel_allocations_v8.py"
SPEC = importlib.util.spec_from_file_location("audit_kernel_allocations_v8", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class TestKernelAllocationAudit(unittest.TestCase):
    def test_legacy_onednn_wrapper_keeps_shared_allocation_debt(self):
        rows = AUDIT.build_report()["mapped_allocating_providers"]
        shared = [row for row in rows if row["function"] ==
                  "gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage_impl"]
        self.assertEqual({row["id"] for row in shared}, {
            "gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage",
        })

    def test_scanner_ignores_comments_and_literals(self):
        source = '''
        void clean(void) {
            // malloc(4);
            const char *text = "free(ptr)";
        }
        void debt(void) {
            void *ptr = malloc(16);
            free(ptr);
        }
        '''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.c"
            path.write_text(source, encoding="utf-8")
            calls = AUDIT.scan_source(path)
        self.assertEqual(
            [(call["function"], call["allocator"]) for call in calls],
            [("debt", "malloc"), ("debt", "free")],
        )

    def test_checked_in_debt_does_not_regress(self):
        report = AUDIT.build_report()
        baseline = json.loads(AUDIT.BASELINE.read_text(encoding="utf-8"))
        AUDIT.validate_ratchet(report, baseline)
        self.assertEqual(report["counts"]["production_allocation_calls"], 51)
        self.assertEqual(report["counts"]["mapped_allocating_providers"], 12)
        self.assertEqual(
            report["counts"]["mapped_allocating_without_scratch_contract"], 12
        )
        self.assertEqual(
            [warning["code"] for warning in report["warnings"]],
            ["production_allocator_debt", "mapped_allocator_without_scratch"],
        )
        self.assertEqual(report["counts"]["reviewed_allocating_functions"], 21)
        self.assertEqual(report["counts"]["unreviewed_allocating_functions"], 0)
        self.assertEqual(report["ownership_validation_failures"], [])
        self.assertEqual(len(report["provenance"]["source_revision"]), 40)
        self.assertEqual(len(report["provenance"]["ownership_manifest_sha256"]), 64)
        self.assertEqual(len(report["provenance"]["allocation_baseline_sha256"]), 64)

    def test_diagnostic_allocation_bindings_are_pinned(self):
        report = AUDIT.build_report()
        baseline = json.loads(AUDIT.BASELINE.read_text())
        rows = report["mapped_allocating_providers"]
        diagnostics = [row for row in rows if row["selection_status"] == "diagnostic"]
        self.assertEqual(len(diagnostics), 10)
        self.assertEqual(len(rows) - len(diagnostics), 2)
        row = diagnostics[0]
        for key, value in (("function", "unreviewed"), ("id", "replacement"),
                           ("circuit_consumers", ["new_circuit"]), ("selection_status", "active")):
            with self.subTest(key=key):
                original = row[key]
                row[key] = value
                with self.assertRaisesRegex(RuntimeError, "diagnostic"):
                    AUDIT.validate_ratchet(report, baseline)
                row[key] = original

    def test_ownership_inventory_identifies_selected_and_transitive_debt(self):
        report = AUDIT.build_report()
        rows = {row["function"]: row for row in report["ownership_inventory"]}
        image = rows[
            "patch_projection_image_bf16_pytorch_onednn_conv3d_storage"
        ]
        helper = rows["patch_projection_bf16_pytorch_onednn_conv3d_storage"]
        self.assertEqual(image["priority"], "P0")
        self.assertEqual(image["provider_reachability"], "direct")
        self.assertIn("qwen3_vl_vision", image["circuit_consumers"])
        self.assertEqual(helper["provider_reachability"], "transitive")
        self.assertEqual(
            [provider["id"] for provider in helper["mapped_providers"]],
            ["patch_projection_image_bf16_pytorch_onednn_conv3d_storage"],
        )

    def test_external_library_risk_names_muse_projection_path(self):
        risks = {
            row["function"]: row
            for row in AUDIT.build_report()["external_library_allocation_risks"]
        }
        projection = risks[
            "gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage_workspace_impl"
        ]
        self.assertEqual(projection["priority"], "P0")
        self.assertGreater(projection["external_create_calls"], 0)
        self.assertEqual(projection["provider_reachability"], "direct")
        self.assertIn("muse_glimmer_text", projection["circuit_consumers"])
        self.assertIn("qwen4_exp", projection["circuit_consumers"])

    def test_missing_ownership_annotation_fails_closed(self):
        groups = {
            "src/kernels/example.c::allocating": {
                "classification": "production"
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "ownership.json"
            manifest.write_text(
                json.dumps({"functions": {}, "external_library_risks": []}),
                encoding="utf-8",
            )
            original = AUDIT.OWNERSHIP
            try:
                AUDIT.OWNERSHIP = manifest
                _, failures = AUDIT._load_ownership(groups, {})
            finally:
                AUDIT.OWNERSHIP = original
        self.assertIn("unreviewed allocating functions", failures[0])

    def test_external_library_create_inventory_is_complete(self):
        report = AUDIT.build_report()
        self.assertEqual(report["counts"]["external_library_allocation_risks"], 5)
        self.assertGreater(report["counts"]["external_library_create_calls"], 0)
        risks = {
            row["function"]: row
            for row in report["external_library_allocation_risks"]
        }
        patch = risks["patch_projection_bf16_pytorch_onednn_conv3d_storage"]
        self.assertGreater(patch["external_create_calls"], 0)
        self.assertEqual(patch["provider_reachability"], "transitive")
        self.assertIn("qwen3_vl_vision", patch["circuit_consumers"])

    def test_external_create_scanner_ignores_comments_and_literals(self):
        source = '''
        void init(void) {
            // dnnl_engine_create(&engine, 0, 0);
            const char *text = "dnnl_memory_create(...)";
            dnnl_primitive_create(&primitive, descriptor);
        }
        '''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.c"
            path.write_text(source, encoding="utf-8")
            calls = AUDIT.scan_external_creates(path)
        self.assertEqual(
            [(call["function"], call["api"]) for call in calls],
            [("init", "dnnl_primitive_create")],
        )

    def test_new_allocator_identity_fails_closed(self):
        report = {
            "call_site_identities": {"src/kernels/new.c::bad::malloc": 1},
            "counts": {
                "production_allocation_calls": 1,
                "mapped_allocating_providers": 0,
                "mapped_allocating_without_scratch_contract": 0,
            },
        }
        baseline = {
            "maximum_call_site_identities": {},
            "maximum_production_allocation_calls": 100,
            "maximum_mapped_allocating_providers": 100,
            "maximum_mapped_allocating_without_scratch_contract": 100,
        }
        with self.assertRaisesRegex(RuntimeError, "new kernel allocator call sites"):
            AUDIT.validate_ratchet(report, baseline)

    def test_new_external_library_create_identity_fails_closed(self):
        report = {
            "call_site_identities": {},
            "external_create_call_site_identities": {
                "src/kernels/new.c::compute::dnnl_memory_create": 1
            },
            "counts": {
                "production_allocation_calls": 0,
                "mapped_allocating_providers": 0,
                "mapped_allocating_without_scratch_contract": 0,
            },
        }
        baseline = {
            "maximum_call_site_identities": {},
            "maximum_external_create_call_site_identities": {},
            "maximum_production_allocation_calls": 0,
            "maximum_mapped_allocating_providers": 0,
            "maximum_mapped_allocating_without_scratch_contract": 0,
        }
        with self.assertRaisesRegex(
            RuntimeError, "new external-library create call sites"
        ):
            AUDIT.validate_ratchet(report, baseline)

    def test_recurrent_v8_provider_is_allocation_free_and_scratch_owned(self):
        kernel_map = json.loads(
            (
                ROOT
                / "version/v8/kernel_maps/recurrent_conv_state_update_backward.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            kernel_map["impl"]["function"],
            "recurrent_conv_state_update_backward_workspace",
        )
        self.assertEqual([entry["name"] for entry in kernel_map["scratch"]], ["d_conv_total"])
        sources = {
            param["name"]: param["source"]
            for param in kernel_map["call_abi"]["params"]
        }
        self.assertEqual(sources["d_conv_total"], "scratch:d_conv_total")
        allocating = {
            row["function"] for row in AUDIT.build_report()["mapped_allocating_providers"]
        }
        self.assertNotIn("recurrent_conv_state_update_backward_workspace", allocating)

    def test_attention_workspace_providers_are_planner_owned(self):
        expected = {
            "attention_forward_full_head_major_gqa_ggml_strided.json": {
                "score_rows", "v_columns", "probability_row"
            },
            "attention_forward_causal_head_major_gqa_prefill_append_bf16cache_pytorch_contract.json": {
                "token_workspace"
            },
            "mega_fused_attention_decode.json": {
                "q_output_workspace", "kv_workspace"
            },
        }
        allocating = {
            row["function"] for row in AUDIT.build_report()["mapped_allocating_providers"]
        }
        for filename, scratch_names in expected.items():
            kernel_map = json.loads(
                (ROOT / "version/v8/kernel_maps" / filename).read_text(encoding="utf-8")
            )
            self.assertEqual(
                {entry["name"] for entry in kernel_map["scratch"]}, scratch_names
            )
            function = kernel_map["impl"]["function"]
            self.assertTrue(function.endswith("_workspace"))
            self.assertNotIn(function, allocating)
            sources = {
                param["source"] for param in kernel_map["call_abi"]["params"]
            }
            for name in scratch_names:
                self.assertIn(f"scratch:{name}", sources)
                self.assertIn(f"scratch_size:{name}", sources)

    def test_deepseek_mla_workspace_providers_are_planner_owned(self):
        cases = {
            "deepseek_mla_attention_f32.json": (["H", "T"], 4 * 9 * 4),
            "deepseek_mla_attention_decode_f32.json": (["S"], 257 * 4),
        }
        allocating = {
            row["function"] for row in AUDIT.build_report()["mapped_allocating_providers"]
        }
        build_ir_path = ROOT / "version/v8/scripts/build_ir_v8.py"
        sys.path.insert(0, str(build_ir_path.parent))
        spec = importlib.util.spec_from_file_location(
            "build_ir_v8_mla_workspace_test", build_ir_path
        )
        assert spec is not None and spec.loader is not None
        build_ir = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_ir)

        for filename, (shape, expected_bytes) in cases.items():
            with self.subTest(filename=filename):
                kernel_map = json.loads(
                    (ROOT / "version/v8/kernel_maps" / filename).read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(kernel_map["scratch"][0]["shape"], shape)
                sources = {
                    param["name"]: param["source"]
                    for param in kernel_map["call_abi"]["params"]
                }
                self.assertEqual(sources["scores"], "scratch:scores")
                self.assertEqual(sources["scores_bytes"], "scratch_size:scores")
                self.assertNotIn(kernel_map["impl"]["function"], allocating)
                size = build_ir._kernel_scratch_size_bytes(
                    kernel_map["scratch"][0],
                    {"seq_len": 9, "num_heads": 4},
                    {"max_seq_len": 257},
                )
                self.assertEqual(size, expected_bytes)

    def test_recurrent_workspace_shape_resolves_exact_bytes(self):
        build_ir_path = ROOT / "version/v8/scripts/build_ir_v8.py"
        sys.path.insert(0, str(build_ir_path.parent))
        spec = importlib.util.spec_from_file_location("build_ir_v8_allocation_test", build_ir_path)
        assert spec is not None and spec.loader is not None
        build_ir = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_ir)
        scratch = {
            "dtype": "fp32",
            "shape": ["num_seqs", "conv_total_tokens", "ssm_conv_channels"],
            "size_resolution": "required",
        }
        size = build_ir._kernel_scratch_size_bytes(
            scratch,
            {"seq_len": 9},
            {"num_seqs": 2, "ssm_conv_history": 3, "ssm_conv_channels": 48},
        )
        self.assertEqual(size, 2 * (3 + 9) * 48 * 4)

    def test_selected_attention_and_amx_providers_are_workspace_owned(self):
        cases = {
            "attention_forward_causal_head_major_gqa_flash_strided_f16kv.json": (
                "attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace",
                "rounded_kv",
            ),
            "gemm_nt_bf16_amx_bf16_storage.json": (
                "gemm_nt_bf16_amx_bf16_storage_workspace",
                "activation_bf16",
            ),
        }
        allocating = {
            row["function"] for row in AUDIT.build_report()["mapped_allocating_providers"]
        }
        for filename, (function, scratch_name) in cases.items():
            with self.subTest(filename=filename):
                kernel_map = json.loads(
                    (ROOT / "version/v8/kernel_maps" / filename).read_text(encoding="utf-8")
                )
                self.assertEqual(kernel_map["impl"]["function"], function)
                scratch = {entry["name"]: entry for entry in kernel_map["scratch"]}
                self.assertEqual(scratch[scratch_name]["size_resolution"], "required")
                sources = {
                    param["name"]: param["source"]
                    for param in kernel_map["call_abi"]["params"]
                }
                self.assertEqual(sources[scratch_name if scratch_name == "rounded_kv" else "a_bf16"], f"scratch:{scratch_name}")
                self.assertNotIn(function, allocating)

    def test_segmented_f16_attention_maps_share_planner_owned_workspace(self):
        filenames = [
            "attention_forward_causal_head_major_gqa_prefill_append_f16cache_contract.json",
            "attention_forward_causal_head_major_gqa_prefill_append_f16cache_single_range.json",
            "attention_forward_causal_head_major_gqa_prefill_append_f16cache_flash_auto_qtile64.json",
        ]
        contract_function = (
            "attention_forward_causal_head_major_gqa_prefill_append_"
            "f16cache_contract_workspace"
        )
        auto_function = (
            "attention_forward_causal_head_major_gqa_prefill_append_"
            "f16cache_auto_workspace"
        )
        allocating = {
            row["function"] for row in AUDIT.build_report()["mapped_allocating_providers"]
        }
        for filename in filenames:
            with self.subTest(filename=filename):
                kernel_map = json.loads(
                    (ROOT / "version/v8/kernel_maps" / filename).read_text(
                        encoding="utf-8"
                    )
                )
                function = kernel_map["impl"]["function"]
                expected_function = (
                    auto_function if "qtile64" in filename else contract_function
                )
                self.assertEqual(function, expected_function)
                self.assertEqual(
                    kernel_map["scratch"][0],
                    {
                        "name": "token_workspace",
                        "dtype": "fp32",
                        "shape": [2, "H", "D"],
                        "size_resolution": "required",
                        "lifetime": "kernel_call",
                        "desc": kernel_map["scratch"][0]["desc"],
                    },
                )
                sources = {
                    param["name"]: param["source"]
                    for param in kernel_map["call_abi"]["params"]
                }
                self.assertEqual(sources["token_workspace"], "scratch:token_workspace")
                self.assertEqual(
                    sources["token_workspace_bytes"],
                    "scratch_size:token_workspace",
                )
                if function == auto_function:
                    self.assertEqual(kernel_map["scratch"][1]["name"], "gqa_workspace")
                    self.assertEqual(kernel_map["scratch"][1]["size_bytes"], 33554432)
                    self.assertEqual(sources["gqa_workspace"], "scratch:gqa_workspace")
                    self.assertEqual(
                        sources["gqa_workspace_bytes"],
                        "scratch_size:gqa_workspace",
                    )
                    self.assertEqual(
                        {name: sources[name] for name in (
                            "route_num_heads", "route_num_kv_heads",
                            "route_head_dim", "route_query_tokens",
                            "route_min_kv_tokens", "route_workers",
                            "route_query_tile_size",
                            "route_concurrent_query_tiles",
                        )},
                        {
                            "route_num_heads": "const:24",
                            "route_num_kv_heads": "const:4",
                            "route_head_dim": "const:256",
                            "route_query_tokens": "const:4096",
                            "route_min_kv_tokens": "const:8192",
                            "route_workers": "const:16",
                            "route_query_tile_size": "const:128",
                            "route_concurrent_query_tiles": "const:4",
                        },
                    )
                self.assertNotIn(function, allocating)

    def test_segmented_f16_attention_workspace_resolves_exact_bytes(self):
        build_ir_path = ROOT / "version/v8/scripts/build_ir_v8.py"
        sys.path.insert(0, str(build_ir_path.parent))
        spec = importlib.util.spec_from_file_location(
            "build_ir_v8_attention_workspace_test", build_ir_path
        )
        assert spec is not None and spec.loader is not None
        build_ir = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_ir)
        scratch = {
            "dtype": "fp32",
            "shape": [2, "H", "D"],
            "size_resolution": "required",
        }
        size = build_ir._kernel_scratch_size_bytes(
            scratch,
            {"num_heads": 16, "head_dim": 128},
            {},
        )
        self.assertEqual(size, 2 * 16 * 128 * 4)


if __name__ == "__main__":
    unittest.main()
