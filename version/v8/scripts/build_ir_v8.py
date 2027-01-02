#!/usr/bin/env python3
"""
build_ir_v8.py - Complete IR Pipeline: Circuit + Quant + Contracts → GraphIR → Lowering

PIPELINE (4 stages):
    1. GraphIR Generation: Circuit requirements + quant summary → resolved kernel IDs
    2. Fusion Pass: Combine consecutive kernels using registry-driven patterns
    3. Memory Layout: Plan activation buffers and weight offsets
    4. Output: IR1 JSON + Memory Layout JSON

Stage 1 - IR1 Generation (Direct mapping, no intermediate abstractions):
    1. Parse circuit sequence and required contracts (what math to run)
    2. Read quant summary from manifest (what dtypes for weights)
    3. Resolve contract-bearing ops, then map remaining circuit ops to kernel IDs
    4. Return: List of kernel function names

Stage 2 - Fusion Pass:
    1. Scan kernel registry for kernels with "fuses" field
    2. Match consecutive kernel sequences in IR1
    3. Replace matching sequences with fused kernels
    4. Return: Optimized kernel list + fusion statistics

Stage 3 - Memory Layout:
    1. Calculate activation buffer sizes (based on mode: decode vs prefill)
    2. Plan weight memory layout with explicit offsets
    3. Generate buffer allocation map
    4. Return: Complete memory layout with offsets

REQUIREMENTS:
    1. weights_manifest.json with template and quant_summary
    2. KERNEL_REGISTRY.json

USAGE:
    # Generate IR1 only
    python build_ir_v8.py --manifest=/path/to/weights_manifest.json \\
        --mode=decode --output=ir1_decode.json

    # Generate full pipeline (IR1 + Fusion + Layout)
    python build_ir_v8.py --manifest=/path/to/weights_manifest.json \\
        --mode=decode --output=ir1_decode.json --layout-output=layout_decode.json

OUTPUTS:
    - IR1 JSON: Simple kernel sequence (before fusion)
    - Layout JSON: Fused kernels + memory layout with explicit offsets

LOWERING CONTRACT:
    - The builder must stay model-family agnostic.
    - Circuits declare operations, graph structure, stitch points, and semantics.
    - The resolver selects contract-bearing providers before GraphIR construction.
    - The lowerer consumes resolved providers and may not reselect them.
    - Do not teach the lowerer model names such as MoE, DeepStack, SSM, etc.
    - If a model needs branching, routing, collect, or stitch behavior, that
      contract belongs in the template as explicit operations or graph edges.
"""

import argparse
import ast
import copy
import fnmatch
import hashlib
import importlib.util
import json
import re
import os
import subprocess
import sys
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from jsonschema import Draft202012Validator
from scripts.chat_contract import resolve_declared_chat_contract, resolve_tool_variant

# Preserve the builder import surface for existing CLI and library callers.
from version.v8.dsl_compiler.configuration import (
    BuildDiagnosticError,
    CYAN,
    GREEN,
    PROJECT_ROOT,
    RED,
    REPO_ROOT,
    RESET,
    SCRIPT_DIR,
    V8_ROOT,
    YELLOW,
    _ATTENTION_INPUT_PORT_ALIASES,
    _FORBIDDEN_TEMPLATE_FLAG_KEYS,
    _FORBIDDEN_TEMPLATE_KEY_NAMES,
    _apply_circuit_runtime_defaults,
    _attention_input_port_name,
    _c_string_literal,
    _circuit_op_weight_binding,
    _circuit_op_weight_keys,
    _coerce_bool,
    _collect_chat_marker_strings,
    _collect_forbidden_template_metadata,
    _config_value,
    _contract_selector_matches,
    _dtype_size_bytes,
    _entry_offset,
    _entry_size,
    _generate_chat_contract_c_api,
    _graph_ir_contract_metadata,
    _graph_ir_execution_metadata,
    _has_untied_lm_head_weight,
    _ignored_manifest_weights,
    _index_numerical_contract_plans,
    _is_text_mrope_operation,
    _is_vision_mrope_operation,
    _iter_graph_slot_sections,
    _iter_template_graph_slots,
    _kernel_map_by_id,
    _load_builtin_template_doc,
    _load_execution_contract_resolver,
    _load_kernel_execution_capabilities,
    _load_numerical_contract_resolver,
    _manifest_contract_config,
    _merge_template_defaults,
    _prefill_kv_owner_store_precedes_attention,
    _raise_on_forbidden_template_metadata,
    _recurrent_state_shape,
    _require_circuit_op_weights,
    _resolve_kv_cache_dtype,
    _resolve_layout_edge,
    _resolve_logits_weight_source,
    _resolve_manifest_execution_contracts,
    _resolve_manifest_numerical_contracts,
    _single_kernel_port_name,
    _template_activation_bindings,
    _template_block_def,
    _template_sequence,
    _validate_declared_activation_slots,
    _validate_resolved_kernels_are_emitted,
    _validate_segmented_prefill_contract,
    _validate_selected_provider_contract,
    _validated_circuit_weight_policy,
    _validated_kernel_codegen_capability,
)
from version.v8.dsl_compiler.dataflow import OP_DATAFLOW
from version.v8.dsl_compiler.initialization import (
    _generate_tokenizer_c_code,
    _resolve_tokenizer_contract,
    _resolve_tokenizer_type,
    generate_init_ir,
    generate_init_ops,
)
from version.v8.dsl_compiler.activations import (
    DataflowTracker,
    _align_up,
    _audio_activation_specs,
    _encoder_decoder_activation_specs,
    _layer_output_width_for_transpose,
    _logits_seq_for_layout,
    _materialize_compact_kv_layout,
    _resolve_activation_extent,
    _resolve_logits_layout,
    _resolve_prefill_extent,
    _sanitize_macro,
    _template_activation_buffer_specs,
    build_activation_specs,
)
from version.v8.dsl_compiler.kernel_maps import (
    ACTIVATION_QUANTIZATION_ANCHOR_OP_NAMES,
    PRE_NORM_OP_NAMES,
    PRE_NORM_Q8_DIRECT_CONSUMERS,
    RESIDUAL_SOURCE_BRANCH_STARTERS,
    TEMPLATE_OP_WEIGHTS,
    TEMPLATE_TO_KERNEL_OP,
    WEIGHT_PATTERNS,
    WEIGHT_TO_KERNEL_INPUT,
    _canonical_graph_slot_overrides,
    _copy_template_runtime_annotations,
    _dedupe_preserve_order,
    _resolve_config_layer_kind,
    _template_graph_slots,
)
from version.v8.dsl_compiler.circuits import (
    _apply_header_quant_aliases,
    _apply_layer_quant_aliases,
    _apply_layer_quant_entry_fallback,
    _apply_prefill_policy_override,
    _backfill_template_runtime_flags,
    _backfill_vision_contract_config,
    _bind_farskip_shared_width,
    _block_artifact_dirname,
    _block_config_overrides,
    _build_block_branch_plan,
    _collect_body_items_for_validation,
    _collect_body_ops_for_validation,
    _collect_template_ops,
    _component_config_for_block,
    _component_template_for_block,
    _config_layer_int,
    _hydrate_manifest_template,
    _kernel_port_size_bytes,
    _kernel_scratch_size_bytes,
    _lookup_template_output_slot,
    _materialize_template_config_params,
    _merge_external_config,
    _normalize_block_branches,
    _normalize_block_footer_items,
    _normalize_manifest_config,
    _normalize_rope_layout_value,
    _parse_template_value_ref,
    _require_phase_kernel_mapping,
    _required_kernel_call_arena_bytes,
    _required_kernel_call_scratch_bytes,
    _required_kernel_call_storage_bytes,
    _required_template_int_param,
    _resolve_body_items_for_layer,
    _resolve_body_ops_for_layer,
    _resolve_branch_collect_contract,
    _resolve_branch_layers,
    _resolve_branch_weight_ref_alias,
    _resolve_context_capacity,
    _resolve_declared_context,
    _resolve_decode_kv_cache_dtype,
    _resolve_patchify_kernel,
    _resolve_position_embeddings_kernel,
    _resolve_rope_qk_kernel,
    _resolve_template_quant_aliases,
    _single_block_template,
    _template_declares_logits,
    _template_int_param,
    _template_section_id_map,
    _template_str_param,
    _template_uses_kv_cache,
    _template_uses_persistent_cross_kv_cache,
    _template_uses_rope,
    _validate_lowered_activation_memory,
    _validate_planned_call_constant_spans,
    _validated_call_constants,
    _validated_runtime_scalar_bindings,
    apply_layer_attention_dims,
    build_block_manifest,
    build_block_manifests,
    build_stitch_plan,
    build_template_branch_plan,
    compute_matmul_dims,
    load_kernel_registry,
    load_manifest,
    resolve_stitch_contract_providers,
    should_insert_residual_save,
    write_block_manifests,
)
from version.v8.dsl_compiler.providers import (
    CIRCUIT_BOUND_PROVIDER_OPS,
    SAFE_QUANT_FALLBACKS,
    UNSAFE_QUANT_FALLBACKS,
    _HYPER_CONNECTION_WEIGHT_ROLES,
    _PROVIDER_LIFECYCLE_RANK,
    _apply_layer_scoped_recurrent_state_offsets,
    _attention_contract_is_causal,
    _bind_recurrent_norm_gate_io,
    _get_declared_dataflow_slot,
    _provider_selection_metadata,
    _rank_provider_matches,
    _recurrent_state_stride_bytes,
    _require_circuit_kernel_mapping,
    _resolve_logical_buffer_name,
    _resolve_planner_io_name,
    _resolve_rope_backward_qk_kernel,
    _validate_circuit_bound_provider,
    find_kernel,
    get_kernel_activation_quantization_contract,
    get_quantize_kernel_for_activation,
    kernel_needs_q8_activation,
    resolve_explicit_kernel_override,
    resolve_hyper_connection_provider,
    resolve_storage_aware_circuit_provider,
    resolve_swiglu_moe_provider,
    resolve_weighted_composite_provider,
    unsupported_template_lowering_reason,
    validate_kernel_availability,
    validate_quant_safety,
    validate_template_ops,
)
from version.v8.dsl_compiler.graph_ir import (
    _ATTENTION_PROJECTION_PORTS,
    _attach_semantic_checkpoints,
    _attention_projection_shape,
    _check_ir1_completeness,
    _validate_attention_projection_shapes,
    build_ir1_direct,
)
from version.v8.dsl_compiler.fusion import (
    apply_fusion_pass,
    insert_bias_add_ops,
)
from version.v8.dsl_compiler.ir_lower_1 import (
    _DECODE_ATTENTION_OPS,
    _declared_provider_output_ports,
    _kernel_output_is_null_bound,
    _require_resolved_decode_attention_kernel,
    generate_ir_lower_1,
)
from version.v8.dsl_compiler.memory_layout import (
    generate_memory_layout,
    generate_memory_layout_packed,
    write_manifest_map,
)
from version.v8.dsl_compiler.ir_lower_2 import (
    _CALL_ABI_SOURCE_KINDS,
    _validate_kernel_call_abi,
    _validate_kernel_weight_preparation,
    generate_ir_lower_2,
    load_kernel_bindings,
    load_kernel_call_abis,
    load_kernel_weight_preparations,
    validate_buffer_assignments,
    validate_sparse_attention_cache_dtypes,
    validate_weight_kernel_dtypes,
)
from version.v8.dsl_compiler.ir_lower_3 import (
    _c_scalar_expr,
    _is_bias_call_weight,
    _select_first_non_bias_call_weight,
    generate_init_ir_lower_3,
    generate_ir_lower_3,
)

# Existing scripts also import these tools through the builder.
from memory_planner_v8 import plan_memory, MemoryPlanner
from strict_json_v8 import load_unique_json
from validate_circuit_interfaces_v8 import CircuitInterfaceError, resolve_template_graph_slots, validate_graph_slots
from resolve_layout_chain_v8 import rank_layout_routes
from runtime_extent_contract_v8 import SIZE_MAX, normalize_runtime_extents
from template_operation_normalization_v8 import _extract_template_ops, _normalize_template_op_items, _template_item_is_active


def _cli_value(args: List[str], name: str) -> Optional[str]:
    for index, value in enumerate(args):
        if value == name and index + 1 < len(args):
            return args[index + 1]
        prefix = f"{name}="
        if value.startswith(prefix):
            return value[len(prefix):]
    return None


def _build_diagnostic_path(args: List[str]) -> Optional[Path]:
    explicit = _cli_value(args, "--diagnostic-output")
    if explicit:
        return Path(explicit)
    for name in (
        "--call-output",
        "--lowered-output",
        "--layout-output",
        "--output",
        "--init-output",
    ):
        output = _cli_value(args, name)
        if output:
            return Path(output).parent / "build_diagnostic.json"
    return None


def _manifest_diagnostic_identity(args: List[str]) -> Dict[str, Any]:
    manifest_name = _cli_value(args, "--manifest")
    identity: Dict[str, Any] = {"manifest_path": manifest_name}
    if not manifest_name:
        return identity
    try:
        manifest_bytes = Path(manifest_name).read_bytes()
        payload = json.loads(manifest_bytes)
    except (OSError, ValueError):
        return identity
    config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    template = payload.get("template") if isinstance(payload.get("template"), dict) else {}
    identity.update(
        {
            "model": payload.get("model") or config.get("model"),
            "model_name": payload.get("model_name") or config.get("model_name"),
            "source": payload.get("source"),
            "template": template.get("name"),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        }
    )
    return {key: value for key, value in identity.items() if value is not None}


def _source_revision() -> Optional[str]:
    for env_name in ("CK_SOURCE_COMMIT", "GITHUB_SHA"):
        value = str(os.environ.get(env_name, "") or "").strip()
        if value:
            return value
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        ).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _fallback_build_diagnostic(exc: Exception) -> Dict[str, Any]:
    message = str(exc)
    if isinstance(exc, (FileNotFoundError, json.JSONDecodeError)):
        code, stage = "CKE-V8-INVALID-BUILD-INPUT", "input_validation"
        category = "user_configuration"
        remediation = "Verify the manifest path and JSON content, then rerun the build."
    elif message.startswith("HARD CIRCUIT INTERFACE FAULT"):
        code, stage = "CKE-V8-CIRCUIT-INTERFACE", "circuit_validation"
        category = "implementation_defect"
        remediation = "Repair the declared circuit/provider interface; do not disable validation."
    elif message.startswith("HARD CIRCUIT DATAFLOW FAULT"):
        code, stage = "CKE-V8-CIRCUIT-DATAFLOW", "dataflow_planning"
        category = "implementation_defect"
        remediation = "Repair the circuit dataflow and physical storage binding; do not infer a port alias."
    elif message.startswith("HARD KERNEL"):
        code, stage = "CKE-V8-KERNEL-RESOLUTION", "provider_resolution"
        category = "implementation_defect"
        remediation = "Validate or add a provider for the exact operation and storage contract."
    else:
        code, stage = "CKE-V8-BUILD-ERROR", "build"
        category = "implementation_defect"
        remediation = "Inspect the diagnostic context and repair the failing build stage."
    return {
        "code": code,
        "stage": stage,
        "category": category,
        "summary": message.splitlines()[0] or type(exc).__name__,
        "detail": message,
        "remediation": remediation,
        "location": {},
        "expected": {},
        "observed": {},
        "candidates": [],
    }


def _write_build_diagnostic(args: List[str], exc: Exception, path: Path) -> None:
    diagnostic = (
        copy.deepcopy(exc.diagnostic)
        if isinstance(exc, BuildDiagnosticError)
        else _fallback_build_diagnostic(exc)
    )
    payload = {
        "schema": "cke.v8.build_diagnostic",
        "schema_version": 1,
        "status": "failed",
        "mode": _cli_value(args, "--mode") or "decode",
        "identity": _manifest_diagnostic_identity(args),
        "source_revision": _source_revision(),
        "failure": diagnostic,
        "pipeline": {
            "failed_stage": diagnostic["stage"],
            "later_stages": "not_generated",
        },
        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_cli(args: List[str]) -> int:
    diagnostic_path = _build_diagnostic_path(args)
    if diagnostic_path is not None:
        diagnostic_path.unlink(missing_ok=True)
    try:
        result = main(args)
        if result == 0:
            return 0
        exc = BuildDiagnosticError(
            f"v8 build returned nonzero status {result} without raising an exception",
            code="CKE-V8-BUILD-NONZERO",
            stage="build",
            summary="v8 build did not complete successfully",
            remediation=(
                "Inspect the preceding build output and diagnostic context; repair the "
                "failing stage rather than treating this run as successful."
            ),
            observed={"exit_status": result},
        )
        if diagnostic_path is not None:
            _write_build_diagnostic(args, exc, diagnostic_path)
        print(
            f"CKE build failed [{exc.diagnostic['code']}]: "
            f"{exc.diagnostic['summary']}",
            file=sys.stderr,
        )
        if diagnostic_path is not None:
            print(f"Diagnostic report: {diagnostic_path}", file=sys.stderr)
        return result
    except Exception as exc:
        if diagnostic_path is not None:
            _write_build_diagnostic(args, exc, diagnostic_path)
        diagnostic = (
            exc.diagnostic if isinstance(exc, BuildDiagnosticError)
            else _fallback_build_diagnostic(exc)
        )
        print(f"CKE build failed [{diagnostic['code']}]: {diagnostic['summary']}", file=sys.stderr)
        if diagnostic_path is not None:
            print(f"Diagnostic report: {diagnostic_path}", file=sys.stderr)
        if "--debug" in args:
            traceback.print_exc()
        return 2


def _pinned_native_chat(circuit, template_path):
    """A cached manifest cannot supply a different formatter from its circuit."""
    serving = circuit.get("serving") or {}
    digest = serving.get("publisher_template_sha256")
    if digest is None:
        return None
    text = serving.get("chat_template")
    if not isinstance(text, str) or not text or hashlib.sha256(text.encode()).hexdigest() != digest:
        raise ValueError("invalid circuit publisher Jinja digest")
    if template_path.read_bytes() != text.encode():
        raise ValueError("staged Jinja differs from the selected circuit")
    declarations = circuit["contract"]
    if digest not in declarations.get("chat_contract_by_template_sha256", {}):
        raise ValueError("missing circuit native formatter for selected Jinja")
    return resolve_declared_chat_contract(declarations, text)


def main(args: List[str]) -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Build IR1: Direct template + quant → kernel IDs"
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        help="Path to weights manifest JSON"
    )
    parser.add_argument(
        "--model",
        type=int,
        help="Use cached model by number (1, 2, ...)"
    )
    parser.add_argument(
        "--mode",
        choices=["decode", "prefill"],
        default="decode",
        help="Execution mode (default: decode)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output IR1 JSON file (just kernel list)"
    )
    parser.add_argument(
        "--block-manifests-dir",
        type=Path,
        help="Write one block-local weights_manifest.json per template sequence entry"
    )
    parser.add_argument(
        "--stitch-output",
        type=Path,
        help="Write the v8 stitch/orchestration plan for a multi-block template"
    )
    parser.add_argument(
        "--layout-output",
        type=Path,
        help="Output memory layout JSON file (after fusion)"
    )
    parser.add_argument(
        "--layout-input",
        type=Path,
        help="Use an existing memory layout JSON instead of generating a new one"
    )
    parser.add_argument(
        "--lowered-output",
        type=Path,
        help="Output lowered IR JSON file (kernel maps stitched with memory layout)"
    )
    parser.add_argument(
        "--manifest-map-output",
        type=Path,
        help="Output weights_manifest.map (uses runtime offsets from layout)"
    )
    parser.add_argument(
        "--call-output",
        type=Path,
        help="Output call-ready IR JSON file (IR Lower 3)"
    )
    parser.add_argument(
        "--context-len",
        type=int,
        default=None,
        help=(
            "Context length for buffer allocation. Defaults to the manifest's "
            "declared context_length. Requests above that value are allowed only "
            "for circuits declaring context_capacity_policy="
            "'recurrent_runtime_window', and never above their hard_context_limit."
        )
    )
    parser.add_argument(
        "--prefill-chunk-len",
        type=int,
        default=None,
        help=(
            "Maximum transient token rows allocated for one prefill call. "
            "Persistent KV/RoPE capacity remains --context-len."
        ),
    )
    parser.add_argument(
        "--logits-layout",
        choices=["auto", "last", "full"],
        default="auto",
        help="Logits buffer layout (auto=last; full reserves context_len x vocab and is for training)"
    )
    parser.add_argument("--thinking-mode", choices=("auto", "visible", "suppressed"), default="auto",
                        help="Select circuit prefixes for the generated single-turn formatter")
    parser.add_argument(
        "--prefill-policy-override",
        choices=["auto", "batched", "sequential_decode"],
        default="auto",
        help=(
            "Explicit generated-runtime prefill policy. auto preserves the model "
            "contract; non-auto values are recorded as CLI overrides."
        ),
    )
    parser.add_argument(
        "--no-fusion",
        action="store_true",
        help="Disable kernel fusion pass (use unfused ops)"
    )
    parser.add_argument(
        "--allow-quant-fallback",
        action="store_true",
        help="Allow unsafe quantization fallbacks (e.g., Q5_K → Q5_0). "
             "Not recommended - may cause accuracy issues or segfaults."
    )
    parser.add_argument(
        "--layout-mode",
        choices=["region", "packed"],
        default="region",
        help="Memory layout mode (region=weights+activations, packed=single arena)"
    )
    parser.add_argument(
        "--layer-limit",
        type=int,
        default=None,
        help="Limit to first N layers (for packed layout prototypes)"
    )
    parser.add_argument(
        "--init-output",
        type=Path,
        help="Output init IR JSON file (one-time initialization ops like rope_init)"
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Enable OpenMP parallelization annotations in lowered IR"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable per-kernel profiling instrumentation in generated code"
    )
    parser.add_argument(
        "--diagnostic-output",
        type=Path,
        help="Failure diagnostic JSON (default: build_diagnostic.json beside generated outputs)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print the full traceback after writing structured failure evidence",
    )
    parser.add_argument(
        "--prefer-q8-activation",
        action="store_true",
        help="Prefer Q8-activation matmul kernels (gemv/gemm *_q8_* variants) for speed"
    )

    parsed_args = parser.parse_args(args)

    # Load manifest
    if parsed_args.manifest:
        manifest_path = parsed_args.manifest
    elif parsed_args.model:
        # TODO: Find cached model
        raise BuildDiagnosticError(
            "--model is not implemented; provide --manifest",
            code="CKE-V8-INVALID-BUILD-INPUT",
            stage="input_validation",
            category="user_configuration",
            summary="the requested model input mode is not implemented",
            remediation="Generate or provide a weights manifest with --manifest.",
            observed={"model": str(parsed_args.model)},
        )
    else:
        raise BuildDiagnosticError(
            "must specify --manifest or --model",
            code="CKE-V8-INVALID-BUILD-INPUT",
            stage="input_validation",
            category="user_configuration",
            summary="no model build input was provided",
            remediation="Provide a weights manifest with --manifest.",
        )

    print(f"Loading manifest: {manifest_path}")
    manifest = load_manifest(manifest_path)
    _merge_external_config(manifest, manifest_path)
    _hydrate_manifest_template(manifest)
    _backfill_template_runtime_flags(manifest)
    manifest["config"] = _normalize_manifest_config(manifest.get("config", {}))
    resolved_context = _resolve_context_capacity(manifest, parsed_args.context_len)
    parsed_args.context_len = resolved_context["effective"]
    print(
        f"Context capacity: {resolved_context['effective']} "
        f"({resolved_context['source']}); "
        f"declared={resolved_context['declared']}, "
        f"policy={resolved_context['policy']}"
        + (
            f", hard_limit={resolved_context['hard_limit']}"
            if resolved_context["hard_limit"] is not None
            else ""
        )
    )
    _apply_prefill_policy_override(manifest, parsed_args.prefill_policy_override)
    if parsed_args.prefer_q8_activation:
        manifest.setdefault("config", {})["prefer_q8_activation"] = True
    if parsed_args.prefill_chunk_len is not None:
        if parsed_args.prefill_chunk_len <= 0:
            raise RuntimeError("--prefill-chunk-len must be positive")
        manifest.setdefault("config", {})["prefill_chunk_length"] = int(parsed_args.prefill_chunk_len)
        manifest["config"]["prefill_chunk_length_source"] = "cli_override"
    # "auto" preserves a circuit/runtime default when one exists.
    if parsed_args.logits_layout != "auto":
        manifest.setdefault("config", {})["logits_layout"] = parsed_args.logits_layout

    template = manifest.get("template", {})
    sequence = _template_sequence(template) if isinstance(template, dict) else []
    branch_plan = build_template_branch_plan(manifest) if isinstance(template, dict) else None
    wrote_split_artifacts = False

    if parsed_args.block_manifests_dir:
        written_blocks = write_block_manifests(manifest, parsed_args.block_manifests_dir)
        print(f"✓ Wrote {len(written_blocks)} block manifests to: {parsed_args.block_manifests_dir}")
        for item in written_blocks:
            print(f"  - {item['block_name']}: {item['manifest_path']}")
        wrote_split_artifacts = True

    if parsed_args.stitch_output:
        stitch_plan = build_stitch_plan(manifest)
        with open(parsed_args.stitch_output, "w", encoding="utf-8") as f:
            json.dump(stitch_plan, f, indent=2)
        print(f"✓ Wrote stitch plan to: {parsed_args.stitch_output}")
        wrote_split_artifacts = True

    standard_outputs_requested = any(
        (
            parsed_args.output,
            parsed_args.layout_output,
            parsed_args.layout_input,
            parsed_args.lowered_output,
            parsed_args.manifest_map_output,
            parsed_args.call_output,
            parsed_args.init_output,
        )
    )

    if wrote_split_artifacts and len(sequence) > 1 and not standard_outputs_requested:
        print("✓ Split-only v8 block artifacts generated; skipping flattened IR build")
        return 0

    # Build IR1
    registry = load_kernel_registry()
    ir1 = build_ir1_direct(manifest, manifest_path, mode=parsed_args.mode,
                           prefer_parallel=parsed_args.parallel,
                           allow_quant_fallback=parsed_args.allow_quant_fallback)

    # Insert bias_add ops BEFORE fusion pass so fused kernels can match
    # [quantize + gemv + bias_add] sequences
    ir1_with_bias = insert_bias_add_ops(ir1, registry, manifest, parsed_args.mode, manifest_path)

    # Fusion pass: combine kernels (fused attention, fused MLP, fused GEMV+bias)
    fused_ops, fusion_stats = apply_fusion_pass(ir1_with_bias, registry, parsed_args.mode, no_fusion=parsed_args.no_fusion)

    # IR Lower 1: Stitch kernel maps with fused ops
    # This creates buffer requirements (inputs/outputs/scratch) for each kernel
    ir_lower_1 = generate_ir_lower_1(fused_ops, registry, manifest, parsed_args.mode)

    # Optional: limit to first N layers (keep header ops)
    if parsed_args.layer_limit:
        limit = int(parsed_args.layer_limit)
        filtered = []
        for op in ir_lower_1:
            layer = op.get("layer", -1)
            section = op.get("section", "")
            if section == "header":
                filtered.append(op)
            elif section == "body" and layer >= 0 and layer < limit:
                filtered.append(op)
            elif section == "footer" and limit <= 0:
                filtered.append(op)
        ir_lower_1 = filtered

    # Memory Planner: Plan memory layout using IR Lower 1 buffer requirements
    context_len = parsed_args.context_len  # May be None, will use model default
    if parsed_args.layout_input:
        with open(parsed_args.layout_input, "r") as f:
            layout = json.load(f)
        if not layout.get("memory"):
            raise RuntimeError(f"Invalid layout (missing 'memory'): {parsed_args.layout_input}")
        # Keep layout offsets, but update mode for clarity in per-mode outputs
        layout["mode"] = parsed_args.mode
        if parsed_args.layout_mode:
            arena_mode = layout.get("memory", {}).get("arena", {}).get("mode")
            if arena_mode and arena_mode != parsed_args.layout_mode:
                print(f"Warning: layout_input mode '{arena_mode}' != requested '{parsed_args.layout_mode}'")
    else:
        if parsed_args.layout_mode == "packed":
            layout = generate_memory_layout_packed(
                ir_lower_1, manifest, registry, parsed_args.mode, context_len, parsed_args.layer_limit
            )
        else:
            layout = generate_memory_layout(ir_lower_1, manifest, registry, parsed_args.mode, context_len)

    # IR Lower 2: Add concrete memory offsets to IR Lower 1
    # This produces the final lowered IR with explicit pointer expressions
    lowered_ir = generate_ir_lower_2(ir_lower_1, layout, manifest, registry, parsed_args.mode)
    activation_memory_validation = _validate_lowered_activation_memory(
        lowered_ir, layout, registry, load_kernel_bindings()
    )
    layout.setdefault("validation", {})["activation_memory"] = activation_memory_validation
    lowered_ir.setdefault("validation", {})["activation_memory"] = copy.deepcopy(
        activation_memory_validation
    )

    # CRITICAL: Update context_length in lowered_ir to match layout
    # This ensures codegen uses the correct MAX_SEQ_LEN for KV cache strides
    # Use context_len from layout config if available, otherwise from context_len variable
    effective_context_len = context_len
    if layout and "config" in layout and "context_length" in layout["config"]:
        effective_context_len = layout["config"]["context_length"]
    elif layout and "config" in layout and "context_len" in layout["config"]:
        effective_context_len = layout["config"]["context_len"]

    if effective_context_len:
        if "config" not in lowered_ir:
            lowered_ir["config"] = {}
        lowered_ir["config"]["context_length"] = effective_context_len
        lowered_ir["config"]["context_len"] = effective_context_len

    lowered_call = None
    if parsed_args.call_output:
        lowered_call = generate_ir_lower_3(lowered_ir, parsed_args.mode)

        # NOTE: OpenMP parallel pass is SUPERSEDED by thread pool dispatch.
        #
        # parallel_pass.py annotates ops with #pragma omp parallel for, but
        # codegen_v7.py never reads these annotations. Actual parallelization
        # is handled by ck_parallel_decode.h / ck_parallel_prefill.h which use
        # persistent pthread thread pools via macro redirects:
        #   - Decode: gemv_q5_0_q8_0() → gemv_q5_0_q8_0_parallel_dispatch()
        #   - Prefill: gemm_nt_q5_0_q8_0() → gemm_nt_q5_0_q8_0_parallel_dispatch()
        #
        # Kept commented out for reference. The false-sharing and memory-bandwidth
        # analysis in parallel_pass.py remains useful for planning thread pool work
        # splitting strategies.
        #
        # if getattr(parsed_args, 'parallel', False) and lowered_call:
        #     try:
        #         from parallel_pass import run_parallel_pass
        #         lowered_call, parallel_stats = run_parallel_pass(
        #             lowered_call, parsed_args.mode
        #         )
        #         print(f"  [PARALLEL PASS] {parallel_stats['parallelized_ops']}/{parallel_stats['total_ops']} ops annotated")
        #         for strat, count in parallel_stats.get('strategies', {}).items():
        #             print(f"    - {strat}: {count} ops")
        #     except ImportError as e:
        #         print(f"  [PARALLEL PASS] Warning: parallel_pass.py not found ({e})")
        #     except Exception as e:
        #         print(f"  [PARALLEL PASS] Warning: parallelization failed: {e}")

    # Once we have the right memory and lowered graph then we can do codegen
    # codegen will read the lowered IR and memory layout to emit C code
    # it should just see memory and parse the memory layout - allocate bump
    # The code should then have a load weights and load then to the right bump offset.
    # Then read lowered graph and generate c code sequentially for prefill and decode with
    # right inputs and offset to weights read.
    # and then generate tokens. We have all this working in v5 and v7
    # is the first to have the full pipeline completely generated from template + quant summary
    # and no hardcoded logic for a specific family.

    # Output
    if parsed_args.output:
        output_data = {
            "format": "ir1-dataflow",
            "version": 3,
            "mode": parsed_args.mode,
            "ops": ir1,  # Now a list of {kernel, op, section, layer, weights, dataflow}
            "branch_plan": branch_plan,
        }
        with open(parsed_args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\n✓ Wrote IR1 to: {parsed_args.output}")

    if parsed_args.layout_output:
        with open(parsed_args.layout_output, 'w') as f:
            json.dump(layout, f, indent=2)
        print(f"✓ Wrote memory layout to: {parsed_args.layout_output}")
    if parsed_args.manifest_map_output:
        write_manifest_map(layout, manifest, parsed_args.manifest_map_output)
        print(f"✓ Wrote manifest map to: {parsed_args.manifest_map_output}")

    if parsed_args.lowered_output:
        with open(parsed_args.lowered_output, 'w') as f:
            json.dump(lowered_ir, f, indent=2)
        print(f"✓ Wrote lowered IR to: {parsed_args.lowered_output}")

    if parsed_args.call_output and lowered_call is not None:
        with open(parsed_args.call_output, 'w') as f:
            json.dump(lowered_call, f, indent=2)
        print(f"✓ Wrote call-ready IR to: {parsed_args.call_output}")

    # Generate and write init IR (rope_init, etc.)
    if parsed_args.init_output:
        config = manifest.get("config", {})
        # Init emits the native single-turn formatter. Share the publisher
        # template selection with the chat client, without mutating the manifest.
        circuit = manifest.get("template") or {}
        declarations = circuit.get("contract") or {}
        template = Path(manifest_path).parent / "chat_template.jinja"
        contract = _pinned_native_chat(circuit, template) or config.get("chat_contract")
        if not isinstance(contract, dict):
            contract = declarations.get("chat_contract")
        if isinstance(contract, dict):
            # Previously resolved manifests may carry a stale publisher protocol.
            # Rebind it only from the template actually staged for this build.
            pins = declarations.get("chat_contract_by_template_sha256") or {}
            if any(isinstance(pin, dict) and pin.get("tool_protocol") for pin in pins.values()):
                contract = dict(contract)
                contract.pop("tool_protocol", None)
            if pins and template.is_file():
                contract = resolve_declared_chat_contract(
                    dict(declarations, chat_contract=contract), template.read_bytes().decode("utf-8")
                )
                if contract and contract.get("tool_protocol"):
                    protocol, _variant = resolve_tool_variant(template.parent, contract)
                    contract = dict(contract, tool_protocol=protocol)
            if parsed_args.thinking_mode != "auto":
                contract = dict(contract, thinking_mode_default=parsed_args.thinking_mode)
            config = dict(config, chat_contract=contract)
        init_ir = generate_init_ir(manifest, config)
        with open(parsed_args.init_output, 'w') as f:
            json.dump(init_ir, f, indent=2)
        print(f"✓ Wrote init IR to: {parsed_args.init_output}")
        if init_ir["stats"]["has_rope_init"]:
            rope_theta = init_ir["config"].get("rope_theta", 10000.0)
            rotary_dim = init_ir["config"].get("rotary_dim", "head_dim")
            scaling_type = init_ir["config"].get("rope_scaling_type", "none")
            scaling_factor = init_ir["config"].get("rope_scaling_factor", 1.0)
            print(f"  - rope_init: theta={rope_theta}, rotary={rotary_dim}, scaling={scaling_type}/{scaling_factor}")

        # Also generate lowered init IR (init_call.json)
        init_call_path = parsed_args.init_output.parent / "init_call.json"
        init_call = generate_init_ir_lower_3(init_ir, layout)
        with open(init_call_path, 'w') as f:
            json.dump(init_call, f, indent=2)
        print(f"✓ Wrote init call IR to: {init_call_path}")

    if lowered_call is not None:
        # TODO(contract): extend this from structural checks (errors/missing args)
        # to semantic per-op contract validation at lowered_*_call.json generation time.
        # Example: verify rope/norm/logits/kv invariants before codegen.
        ir_errors = lowered_call.get("errors") if isinstance(lowered_call.get("errors"), list) else []
        call_ops = lowered_call.get("operations") if isinstance(lowered_call.get("operations"), list) else []
        op_errors = [op for op in call_ops if isinstance(op, dict) and isinstance(op.get("errors"), list) and op.get("errors")]
        missing_args = [op for op in call_ops if isinstance(op, dict) and "args" not in op]
        if ir_errors or op_errors or missing_args:
            print(
                f"ERROR: IR Lower 3 invalid: {len(ir_errors)} issues, "
                f"{len(op_errors)} ops with errors, {len(missing_args)} ops missing args"
            )
            return 2

    if not parsed_args.output and not parsed_args.layout_output and not parsed_args.lowered_output:
        print(f"\nIR1 (first 10 ops):")
        for i, op in enumerate(ir1[:10]):
            kernel = op["kernel"]
            weights = len(op.get("weights", {}))
            print(f"  {i:3d}: {kernel} ({weights} weights)")
        if len(ir1) > 10:
            print(f"  ... ({len(ir1) - 10} more)")

        print(f"\nFused ops (first 10):")
        for i, op in enumerate(fused_ops[:10]):
            kernel = op["kernel"]
            weights = len(op.get("weights", {}))
            print(f"  {i:3d}: {kernel} ({weights} weights)")
        if len(fused_ops) > 10:
            print(f"  ... ({len(fused_ops) - 10} more)")

    return 0


if __name__ == "__main__":
    sys.exit(run_cli(sys.argv[1:]))
