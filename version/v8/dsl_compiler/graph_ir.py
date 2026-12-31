"""GraphIR construction and completeness checks."""

import copy
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from jsonschema import Draft202012Validator
from validate_circuit_interfaces_v8 import CircuitInterfaceError, validate_graph_slots
from runtime_extent_contract_v8 import normalize_runtime_extents
from template_operation_normalization_v8 import _extract_template_ops, _normalize_template_op_items, _template_item_is_active

from .configuration import (
    BuildDiagnosticError,
    V8_ROOT,
    _circuit_op_weight_binding,
    _entry_offset,
    _entry_size,
    _graph_ir_contract_metadata,
    _graph_ir_execution_metadata,
    _index_numerical_contract_plans,
    _load_execution_contract_resolver,
    _load_kernel_execution_capabilities,
    _require_circuit_op_weights,
    _resolve_logits_weight_source,
    _resolve_manifest_execution_contracts,
    _resolve_manifest_numerical_contracts,
    _validate_resolved_kernels_are_emitted,
    _validate_selected_provider_contract,
)
from .activations import DataflowTracker
from .kernel_maps import (
    ACTIVATION_QUANTIZATION_ANCHOR_OP_NAMES,
    PRE_NORM_OP_NAMES,
    PRE_NORM_Q8_DIRECT_CONSUMERS,
    TEMPLATE_OP_WEIGHTS,
    TEMPLATE_TO_KERNEL_OP,
    provider_operations,
    WEIGHT_PATTERNS,
    _canonical_graph_slot_overrides,
    _copy_template_runtime_annotations,
    _dedupe_preserve_order,
    _template_graph_slots,
)
from .circuits import (
    _apply_header_quant_aliases,
    _apply_layer_quant_aliases,
    _apply_layer_quant_entry_fallback,
    _backfill_template_runtime_flags,
    _backfill_vision_contract_config,
    _build_block_branch_plan,
    _collect_body_items_for_validation,
    _collect_body_ops_for_validation,
    _hydrate_manifest_template,
    _materialize_template_config_params,
    _normalize_block_footer_items,
    _require_phase_kernel_mapping,
    _resolve_body_items_for_layer,
    _resolve_branch_weight_ref_alias,
    _resolve_patchify_kernel,
    _resolve_position_embeddings_kernel,
    _resolve_rope_qk_kernel,
    apply_layer_attention_dims,
    compute_matmul_dims,
    load_kernel_registry,
    should_insert_residual_save,
)
from .providers import (
    CIRCUIT_BOUND_PROVIDER_OPS,
    _attention_contract_is_causal,
    _require_circuit_kernel_mapping,
    _validate_circuit_bound_provider,
    find_kernel,
    get_kernel_activation_quantization_contract,
    get_quantize_kernel_for_activation,
    kernel_needs_q8_activation,
    resolve_storage_aware_circuit_provider,
    validate_resolved_expert_storage,
    resolve_swiglu_moe_provider,
    resolve_weighted_composite_provider,
    unsupported_template_lowering_reason,
    validate_kernel_availability,
    validate_quant_safety,
    validate_template_ops,
)


def _attach_semantic_checkpoints(
    template: Dict[str, Any],
    arranged_kernels: List[Dict[str, Any]],
    registry: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
) -> None:
    contract = template.get("semantic_checkpoints")
    if not isinstance(contract, dict):
        return
    schema_path = V8_ROOT / "schemas" / "semantic_checkpoint_contract.schema.json"
    with schema_path.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    errors = sorted(
        Draft202012Validator(schema).iter_errors(contract),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "<root>"
        raise RuntimeError(
            f"HARD CHECKPOINT ABI FAULT: semantic checkpoint contract is invalid at "
            f"{location}: {error.message}"
        )

    kernel_functions = {
        str(item.get("id", "")): str((item.get("impl") or {}).get("function", ""))
        for item in registry.get("kernels", [])
        if isinstance(item, dict)
    }
    selected_capabilities = {
        str(item.get("id", "")): item.get("numerical_capabilities", [])
        for item in registry.get("kernels", []) if isinstance(item, dict)
    }
    with (V8_ROOT / "contracts" / "numerical_execution.json").open(
            "r", encoding="utf-8") as handle:
        registered_contracts = set(json.load(handle).get("contracts", {}))
    inactive_template_ops: set[Tuple[str, str]] = set()
    sequence = template.get("sequence") if isinstance(template.get("sequence"), list) else []
    block_types = template.get("block_types") if isinstance(template.get("block_types"), dict) else {}
    for block_name in sequence:
        block_def = block_types.get(block_name)
        if not isinstance(block_def, dict):
            continue
        declared_footer = {
            str(item.get("id", "") or "").strip()
            for item in _normalize_template_op_items(
                block_def.get("footer", []), include_inactive=True, config=config
            )
        }
        active_footer = {
            str(item.get("id", "") or "").strip()
            for item in _normalize_block_footer_items(block_def, config or {})
        }
        inactive_template_ops.update(
            ("footer", op_id) for op_id in declared_footer - active_footer if op_id
        )
    active_exports = {
        name: declaration
        for name, declaration in contract["exports"].items()
        if _template_item_is_active(declaration, config)
        and (
            str(declaration.get("section", "")),
            str(declaration.get("template_op_id", "")),
        ) not in inactive_template_ops
    }
    matched: Dict[str, int] = {name: 0 for name in active_exports}
    seen_ids: set[str] = set()
    for arranged in arranged_kernels:
        section = str(arranged.get("section", ""))
        template_op_id = str(arranged.get("template_op_id", ""))
        op = str(arranged.get("op", ""))
        layer = int(arranged.get("layer", -1))
        for declaration_name, declaration in active_exports.items():
            if (
                declaration["section"] != section
                or declaration["template_op_id"] != template_op_id
                or declaration["op"] != op
            ):
                continue
            checkpoints = []
            for checkpoint in declaration["checkpoints"]:
                checkpoint_id = str(checkpoint["id"]).replace("{layer}", str(layer))
                if "{layer}" in checkpoint_id or (section == "body" and layer < 0):
                    raise RuntimeError(
                        f"HARD CHECKPOINT ABI FAULT: cannot resolve layer for {checkpoint['id']!r}"
                    )
                if checkpoint_id in seen_ids:
                    raise RuntimeError(
                        f"HARD CHECKPOINT ABI FAULT: duplicate semantic checkpoint {checkpoint_id!r}"
                    )
                seen_ids.add(checkpoint_id)
                item = copy.deepcopy(checkpoint)
                item["id"] = checkpoint_id
                item["phase"] = "prefill" if section in {"header", "body", "footer", "branch"} else section
                item["layer"] = layer
                item["kernel_id"] = str(arranged.get("kernel", ""))
                item["function"] = kernel_functions.get(item["kernel_id"], "")
                if not item["function"]:
                    raise RuntimeError(
                        f"HARD CHECKPOINT ABI FAULT: kernel {item['kernel_id']!r} for "
                        f"{checkpoint_id!r} has no exact public function"
                    )
                resolved = arranged.get("resolved_contract")
                if isinstance(resolved, dict):
                    item["resolved_contract_id"] = str(
                        resolved.get("resolved_contract_id") or resolved.get("contract_id"))
                else:
                    # A circuit may select multiple providers for one semantic
                    # operation. Attribute this checkpoint to the *selected*
                    # call site's map only when one validated capability matches
                    # its phase and implementation function. Ambiguity remains
                    # visible instead of guessing from the shared op name.
                    candidates = [cap for cap in selected_capabilities.get(
                        item["kernel_id"], []) if isinstance(cap, dict)
                        and cap.get("status") == "validated"
                        and cap.get("explicit_selector") is True
                        and item["phase"] in cap.get("phases", [])
                        and cap.get("function") == item["function"]
                        and cap.get("contract_id") in registered_contracts]
                    item["resolved_contract_id"] = (
                        str(candidates[0]["contract_id"]) if len(candidates) == 1
                        else "unresolved")
                checkpoints.append(item)
            arranged["semantic_checkpoints"] = checkpoints
            matched[declaration_name] += 1

    missing = sorted(name for name, count in matched.items() if count == 0)
    if missing:
        raise RuntimeError(
            "HARD CHECKPOINT ABI FAULT: checkpoint declarations did not bind to generated "
            f"operations: {missing}. Fix section/template_op_id/op; do not add exporter aliases."
        )


def _guard_unresolved_reduction(provider, contracts, shared_ops, mode):
    """Shared operations always require a plan, even under a different circuit alias."""
    mandatory = provider.get("op") in shared_ops or any(
        cap["contract_id"] == request["contract_id"]
        for cap in provider.get("capabilities", [])
        for rule in shared_ops.values()
        for request in rule.get("phases", {}).values()
    )
    if mode == "production":
        mandatory = mandatory or bool(provider.get("supported_reductions")) or any(
            contracts[cap["contract_id"]]["reduction"]["kind"] != "none"
            for cap in provider.get("capabilities", [])
        )
    if mandatory:
        raise RuntimeError(
            f"HARD CONTRACT FAULT: {provider['id']} requires an explicit numerical reduction plan"
        )


def build_ir1_direct(manifest: Dict, manifest_path: Path, mode: str = "decode",
                     prefer_parallel: bool = False,
                     allow_quant_fallback: bool = False) -> List[str]:
    """
    Direct mapping: Template + Quant Summary → Kernel IDs.

    This is the CORRECT approach - no intermediate abstractions!

    Algorithm:
        1. Validate template ops have kernel mappings
        2. Validate all required kernels exist in registry
        3. For each layer, map template ops → kernel IDs
        4. Return list of kernel IDs (IR1)

    Args:
        manifest: Weights manifest with template and quant_summary
        mode: Execution mode ("decode" or "prefill")
        prefer_parallel: If True, select _parallel_omp kernel variants for decode.
                         These have the same signature as serial kernels but use
                         OpenMP internally — the IR just swaps the function name.
        allow_quant_fallback: If True, allow unsafe quant fallbacks (not recommended)

    Returns:
        List of kernel IDs (C function names) in execution order

    Raises:
        RuntimeError: If validation fails (missing mappings or kernels)
    """
    manifest = _hydrate_manifest_template(manifest)
    _backfill_template_runtime_flags(manifest)
    _backfill_vision_contract_config(manifest)
    template = manifest.get("template", {})
    unsupported_reason = unsupported_template_lowering_reason(manifest)
    if unsupported_reason:
        raise RuntimeError(unsupported_reason)
    quant_summary = manifest.get("quant_summary", {})
    header_quant = {}
    entries = manifest.get("entries", [])
    weight_index = {
        str(e.get("name", "")): e
        for e in entries
        if isinstance(e, dict) and str(e.get("name", "")).strip()
    }
    entry_dtype = {}
    for e in entries:
        n = e.get("name")
        d = e.get("dtype")
        if isinstance(n, str) and isinstance(d, str):
            entry_dtype[n] = d.lower()

    if isinstance(quant_summary, dict):
        # Carry all top-level scalar quant declarations through header/footer
        # lowering. This covers projector weights (`mm0_w` / `mm1_w`) in the
        # vision path in addition to token/patch embeddings.
        for key, value in quant_summary.items():
            if isinstance(key, str) and isinstance(value, str) and value:
                header_quant[key] = value
        token_q = quant_summary.get("token_emb")
        if isinstance(token_q, str) and token_q:
            header_quant["token_emb"] = token_q
        lm_q = quant_summary.get("lm_head")
        if isinstance(lm_q, str) and lm_q:
            header_quant["lm_head"] = lm_q
        patch_q = quant_summary.get("patch_emb")
        if isinstance(patch_q, str) and patch_q:
            header_quant["patch_emb"] = patch_q
    # Fallback to actual manifest entry dtype when top-level quant_summary fields
    # are absent (common for HF fp32 conversions).
    if "token_emb" not in header_quant and "token_emb" in entry_dtype:
        header_quant["token_emb"] = entry_dtype["token_emb"]
    if "lm_head" not in header_quant:
        lm_head_entry = (
            entry_dtype.get("lm_head")
            or entry_dtype.get("lm_head.weight")
            or entry_dtype.get("output.weight")
        )
        if lm_head_entry:
            header_quant["lm_head"] = lm_head_entry
    if "patch_emb" not in header_quant:
        patch_entry = (
            entry_dtype.get("patch_emb.weight")
            or entry_dtype.get("patch_embeddings.weight")
            or entry_dtype.get("vision_model.embeddings.patch_embedding.weight")
            or entry_dtype.get("v.patch_embd.weight")
        )
        if patch_entry:
            header_quant["patch_emb"] = patch_entry
    if "patch_emb_aux" not in header_quant:
        patch_aux_entry = entry_dtype.get("v.patch_embd.weight.1")
        if patch_aux_entry:
            header_quant["patch_emb_aux"] = patch_aux_entry
    if "mm0_w" not in header_quant:
        mm0_entry = entry_dtype.get("mm.0.weight")
        if mm0_entry:
            header_quant["mm0_w"] = mm0_entry
    if "mm1_w" not in header_quant:
        mm1_entry = entry_dtype.get("mm.2.weight")
        if mm1_entry:
            header_quant["mm1_w"] = mm1_entry
    if "assistant_pre_projection" not in header_quant:
        pre_proj_entry = entry_dtype.get("assistant.pre_projection")
        if pre_proj_entry:
            header_quant["assistant_pre_projection"] = pre_proj_entry
    if "assistant_post_projection" not in header_quant:
        post_proj_entry = entry_dtype.get("assistant.post_projection")
        if post_proj_entry:
            header_quant["assistant_post_projection"] = post_proj_entry
    header_quant = _apply_header_quant_aliases(header_quant, entry_dtype)
    config = manifest.get("config", {})
    template_flags = template.get("flags", {}) if isinstance(template.get("flags"), dict) else {}
    template_contract = template.get("contract", {}) if isinstance(template.get("contract"), dict) else {}
    logits_contract = template_contract.get("logits_contract", {}) if isinstance(template_contract.get("logits_contract"), dict) else {}
    if str(logits_contract.get("lm_head", "")).strip().lower() == "none" or str(logits_contract.get("logits_layout", "")).strip().lower() == "none":
        logits_weight_source = "none"
    else:
        logits_weight_source = _resolve_logits_weight_source(config, weight_index)
    print(f"  [contract/logits] source={logits_weight_source}")
    activation_preference_by_op = config.get("activation_preference_by_op", {})
    if not isinstance(activation_preference_by_op, dict):
        activation_preference_by_op = {}
    # Default to Q8 activation preference for the v7 baseline path.
    # Model-specific overrides can still force FP32 by setting
    # config["prefer_q8_activation"]=false.
    prefer_q8_activation = bool(config.get("prefer_q8_activation", True))
    # Some families still need FP32-activation MLP matmuls for parity.
    # Keep this as an explicit manifest/template opt-in rather than a default.
    prefer_fp32_mlp_matmuls = (
        prefer_q8_activation
        and bool(config.get("prefer_fp32_mlp_matmuls", False))
    )
    registry = load_kernel_registry()

    # Validate quant safety before proceeding
    print(f"\n  [Quant Safety Check]")
    validate_quant_safety(manifest, registry, allow_fallback=allow_quant_fallback)

    if prefer_fp32_mlp_matmuls:
        print("  FP32 MLP matmul override: ON")

    num_layers = config.get("num_layers", 0)

    # Hydration is an explicit pipeline phase. Lowering must never recover a
    # circuit by model name or rerun conversion as a side effect.
    if not template or "sequence" not in template:
        raise RuntimeError(
            "HARD CIRCUIT HYDRATION FAULT: lowering requires a hydrated circuit with a sequence. "
            "Fix conversion or _hydrate_manifest_template; do not add model-specific recovery to the DSL."
        )

    from .configuration import _expand_numerical_operations, _manifest_contract_config
    if "checked_native_entry" in template and not isinstance(template["checked_native_entry"], bool):
        raise RuntimeError("checked_native_entry must be boolean")
    from .reduction_preflight import (
        bind_storage_reduction, check_circuit_reductions, operation_sites, storage_reductions,
    )

    # An arithmetic plan cannot supply a missing circuit-owned binding.
    for _, _, node in operation_sites(template, config):
        if node["op"] in CIRCUIT_BOUND_PROVIDER_OPS and not node.get("kernel"):
            _require_circuit_kernel_mapping(
                template.get("kernels", {}), node["op"], circuit_name=template.get("name", "")
            )

    expanded = _expand_numerical_operations(template, config)
    check_circuit_reductions(
        expanded,
        registry["kernels"],
        phase=mode,
        config=_manifest_contract_config(manifest),
    )
    numerical_contract_plans = (
        _resolve_manifest_numerical_contracts(manifest, mode)
        + _resolve_manifest_execution_contracts(manifest, mode)
    )
    numerical_contract_by_template_op = _index_numerical_contract_plans(numerical_contract_plans)
    kernel_execution_capabilities = _load_kernel_execution_capabilities()
    interface_resolver = _load_execution_contract_resolver()
    numerical_registry = interface_resolver.load_json(interface_resolver.DEFAULT_CONTRACTS)
    catalog = interface_resolver.load_kernel_capabilities(contracts=numerical_registry)
    operation_interfaces = catalog["operation_interfaces"]
    shared_ops = interface_resolver.load_json(V8_ROOT / "circuits/shared/numerical_operations.json")
    registry_by_id = {
        str(kernel.get("id")): kernel
        for kernel in registry.get("kernels", [])
        if isinstance(kernel, dict) and kernel.get("id")
    }
    for plan in numerical_contract_plans:
        print(
            "  [contract/numerics] "
            f"{plan['operation']}.{plan['phase']} -> "
            f"{plan['kernel']['id']} / "
            f"{(plan.get('contract') or plan.get('reduction'))['id']}"
        )

    template_flags = template.get("flags", {}) if isinstance(template.get("flags"), dict) else {}
    template_kernels = dict(template.get("kernels", {})) if isinstance(template.get("kernels"), dict) else {}
    # Runtime-config opt-in: use FP32->Q8_0 contract adapters for Q8_0 kernels.
    # Weight dtype still comes from the manifest; this only selects the activation
    # contract path when a model family explicitly requests it.
    prefer_q8_contract = bool(config.get("prefer_q8_0_contract", False))
    q8_contract_ops_raw = config.get("q8_0_contract_ops", [])
    q8_contract_ops = {
        str(op).strip()
        for op in q8_contract_ops_raw
        if str(op).strip()
    } if isinstance(q8_contract_ops_raw, (list, tuple, set)) else set()
    # Gemma parity guardrail: keep logits projection on FP32-activation kernels.
    # This remains a runtime config knob rather than template metadata.
    prefer_fp32_logits = bool(config.get("prefer_fp32_logits", False))
    # Embedding scaling is a circuit semantic. Missing metadata means no scaling;
    # the compiler must never infer it from a model or circuit name.
    scale_embeddings_sqrt_dim = bool(template_flags.get("scale_embeddings_sqrt_dim", False))
    config["scale_embeddings_sqrt_dim"] = scale_embeddings_sqrt_dim

    # Extract active op sequences from the template. Planned branch/stitch ops
    # may already exist in the schema, but only active ops are lowerable here.
    block_name = template["sequence"][0]
    block = template["block_types"][block_name]

    header_items = _normalize_template_op_items(block.get("header", []), config=config)
    body_items = _collect_body_items_for_validation(block.get("body", {}), config)
    footer_items = _normalize_block_footer_items(block, config)
    header_ops = [item["op"] for item in header_items]
    body_ops = [item["op"] for item in body_items]
    footer_ops = [item["op"] for item in footer_items]
    if "patchify" in (*header_ops, *body_ops, *footer_ops) and isinstance(
        template_kernels.get("patchify"), dict
    ):
        template_kernels["patchify"] = _resolve_patchify_kernel(
            config, template_kernels, header_quant
        )
    branch_plan = _build_block_branch_plan(block, config)
    branch_tap_targets: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for branch in branch_plan:
        tap_ref = branch.get("tap_ref") if isinstance(branch.get("tap_ref"), dict) else None
        if not isinstance(tap_ref, dict):
            continue
        section_name = str(tap_ref.get("section", "") or "").strip().lower()
        tap_op_id = str(tap_ref.get("op_id", "") or "").strip()
        if not section_name or not tap_op_id:
            continue
        active_layers = branch.get("layers", []) if section_name == "body" else [-1]
        for collect_index, layer_idx in enumerate(active_layers):
            try:
                normalized_layer = int(layer_idx) if section_name == "body" else -1
            except Exception:
                continue
            branch_tap_targets.setdefault((section_name, normalized_layer, tap_op_id), []).append(
                {
                    "name": branch.get("name", ""),
                    "kind": branch.get("kind", "fixed_branch"),
                    "tap": copy.deepcopy(branch.get("tap", {})),
                    "tap_ref": copy.deepcopy(tap_ref),
                    "producer_ops": copy.deepcopy(branch.get("producer_ops", [])),
                    "producer_items": copy.deepcopy(branch.get("producer_items", [])),
                    "collect": copy.deepcopy(branch.get("collect", {})),
                    "collect_contract": copy.deepcopy(branch.get("collect_contract", {})),
                    "stitches": copy.deepcopy(branch.get("stitches", [])),
                    "collect_index": collect_index,
                }
            )

    # For validation, we need all ops
    branch_template_ops: List[str] = []
    for branch in branch_plan:
        branch_template_ops.extend(branch.get("producer_ops", []))
    all_template_ops = _dedupe_preserve_order(header_ops + body_ops + footer_ops + branch_template_ops)

    print(f"\n{'='*60}")
    print("VALIDATION PHASE")
    print(f"{'='*60}")

    # VALIDATION 1: Check template ops have kernel mappings
    print(f"\n[1/2] Validating template ops...")
    print(f"  Header: {header_ops}")
    print(f"  Body: {body_ops}")
    print(f"  Footer: {footer_ops}")
    if branch_plan:
        print("  Branches:")
        for branch in branch_plan:
            producer_ops = ", ".join(branch.get("producer_ops", [])) or "(none)"
            print(
                f"    - {branch.get('name', '')}: status={branch.get('status', 'active')} "
                f"layers={branch.get('layers', [])} producer=[{producer_ops}]"
            )

    unmapped_ops = validate_template_ops(all_template_ops)
    if unmapped_ops:
        print(f"\n❌ HARD FAULT: Template ops have no kernel mapping!")
        for op in unmapped_ops:
            print(f"  - {op}")
        print(f"\nAction required:")
        print(f"  Add mappings to TEMPLATE_TO_KERNEL_OP in build_ir_v8.py")
        raise RuntimeError(f"Missing kernel mappings for: {unmapped_ops}")

    # Get required kernel ops (filter out None for metadata ops)
    required_kernel_ops = set()
    non_kernel_ops = []
    for template_op in all_template_ops:
        kernel_op = TEMPLATE_TO_KERNEL_OP[template_op]
        if kernel_op is None:
            non_kernel_ops.append(template_op)
        else:
            required_kernel_ops.add(kernel_op)

    print(f"  ✅ All {len(all_template_ops)} template ops have mappings")
    if non_kernel_ops:
        print(f"  Graph/metadata ops (no direct kernel): {', '.join(non_kernel_ops)}")
    print(f"  Required kernel ops: {', '.join(sorted(required_kernel_ops))}")

    # VALIDATION 2: Check kernels exist in registry
    print(f"\n[2/2] Validating kernel availability...")

    # Handle "matmul" specially - it maps to gemv (decode) or gemm (prefill)
    validation_kernel_ops = []
    for op in required_kernel_ops:
        validation_kernel_ops.extend(provider_operations(op))

    availability = validate_kernel_availability(registry, validation_kernel_ops)
    missing_kernels = [op for op, avail in availability.items() if not avail]

    if missing_kernels:
        print(f"\n❌ HARD FAULT: Required kernels not found in registry!")
        for op in missing_kernels:
            print(f"  - {op}")
        print(f"\nAction required:")
        print(f"  1. Implement missing kernels")
        print(f"  2. Add to kernel maps and regenerate KERNEL_REGISTRY.json")
        raise RuntimeError(f"Missing kernels: {missing_kernels}")

    print(f"  ✅ All required kernels available (matmul → gemv/gemm)")

    print(f"\n{'='*60}")
    print("IR1 GENERATION PHASE")
    print(f"{'='*60}")

    print(f"\nBuilding IR1 from template...")
    print(f"  Mode: {mode}")
    print(f"  Layers: {num_layers}")
    print(f"  Q8 contract override: {'ON' if prefer_q8_contract else 'OFF'}")
    print(f"  FP32 logits preference: {'ON' if prefer_fp32_logits else 'OFF'}")
    print(f"  Embed sqrt(dim) scale: {'ON' if scale_embeddings_sqrt_dim else 'OFF'}")

    arranged_kernels = []  # Pass 1: list of {kernel, op, section, layer, op_id, instance, dataflow}
    global_op_id = 0  # Global operation ID counter

    # ═══════════════════════════════════════════════════════════
    # IR1 now includes DATAFLOW information:
    #   - Each op has "dataflow" with "inputs" and "outputs"
    #   - Inputs reference the op_id that produced them
    #   - This enables the memory planner to assign physical buffers
    # ═══════════════════════════════════════════════════════════

    # Initialize dataflow tracker
    external_activation_slots = config.get("external_activation_slots", [])
    if not isinstance(external_activation_slots, list) or any(
        not isinstance(slot, str) or not slot.strip()
        for slot in external_activation_slots
    ):
        raise RuntimeError(
            "HARD CIRCUIT DATAFLOW FAULT: external_activation_slots must be a list "
            "of non-empty activation slot names"
        )
    declared_activation_slots = template.get("activation_buffers", {})
    if not isinstance(declared_activation_slots, dict):
        declared_activation_slots = {}
    unknown_external_slots = sorted(
        set(external_activation_slots) - set(declared_activation_slots)
    )
    if unknown_external_slots:
        raise RuntimeError(
            "HARD CIRCUIT DATAFLOW FAULT: external activation slots are not declared "
            f"by the circuit: {unknown_external_slots}"
        )
    dataflow_tracker = DataflowTracker(set(external_activation_slots))

    # Build activation dtype lookup (kernel_id -> activation dtype)
    kernel_act_dtype = {
        k.get("id"): k.get("quant", {}).get("activation", "fp32")
        for k in registry.get("kernels", [])
    }

    def _input_slot_override_for_kernel(op_type: str, kernel_id: Optional[str]) -> Optional[Dict[str, str]]:
        """Override dataflow input slot based on kernel activation dtype."""
        if not kernel_id:
            return None
        act = kernel_act_dtype.get(kernel_id, "fp32")
        if op_type in ("q_proj", "q_gate_proj", "k_proj", "v_proj", "qkv_packed_proj", "mlp_gate_up", "mlp_up"):
            return {"x": "main_stream" if act == "fp32" else "main_stream_q8"}
        if op_type == "projector_fc1":
            return {"x": "main_stream" if act == "fp32" else "main_stream_q8"}
        if op_type == "out_proj":
            return {"x": "attn_scratch" if act == "fp32" else "main_stream_q8"}
        if op_type == "projector_fc2":
            return {"x": "mlp_scratch" if act == "fp32" else "main_stream_q8"}
        if op_type == "branch_fc1":
            return {"x": "branch_normed" if act == "fp32" else "branch_normed"}
        if op_type == "branch_fc2":
            return {"x": "branch_mlp" if act == "fp32" else "branch_mlp"}
        if op_type == "mamba_in_proj":
            return {"x": "main_stream" if act == "fp32" else "main_stream_q8"}
        if op_type in ("recurrent_qkv_proj", "recurrent_gate_proj", "recurrent_alpha_proj", "recurrent_beta_proj"):
            return {"x": "main_stream" if act == "fp32" else "main_stream_q8"}
        if op_type in ("recurrent_out_proj", "mamba_out_proj"):
            return {"x": "recurrent_normed" if act == "fp32" else "main_stream_q8"}
        if op_type == "mlp_down":
            return {"x": "mlp_scratch" if act == "fp32" else "main_stream_q8"}
        if op_type == "logits":
            return {"x": "main_stream" if act == "fp32" else "main_stream_q8"}
        return None

    def _maybe_apply_q8_contract(
        kernel_id: Optional[str],
        weight_dtype: Optional[str],
        *,
        allow_q8_contract: bool,
    ) -> Optional[str]:
        """Optionally remap standard Q8_0 kernels to explicit contract adapters."""
        if not kernel_id or not allow_q8_contract:
            return kernel_id
        if weight_dtype != "q8_0":
            return kernel_id
        if kernel_id == "gemv_q8_0":
            return "gemv_q8_0_q8_0_contract"
        if kernel_id == "gemm_nt_q8_0":
            return "gemm_nt_q8_0_q8_0_contract"
        return kernel_id

    def _prefer_q8_activation_for_op(op_name: str, default: bool) -> bool:
        """
        Resolve activation preference from template metadata.

        The graph contract belongs in the template, not in architecture-named
        lowerer branches. Any family can declare per-op activation preferences
        here when a reference path requires FP32 inputs for specific matmuls.
        """
        pref = activation_preference_by_op.get(op_name)
        if pref is None:
            return default
        pref_lc = str(pref).strip().lower()
        if pref_lc in {"fp32", "float", "float32"}:
            return False
        if pref_lc in {"q8", "q8_0", "q8_k", "quantized"}:
            return True
        return default

    # Weight entries from manifest (for Pass 2 binding)

    # ═══════════════════════════════════════════════════════════
    # Op → Weight mapping (which weights each op uses for quant lookup)
    # ═══════════════════════════════════════════════════════════
    OP_TO_WEIGHT_KEYS = {
        "feature_concat_broadcast_rows": None,
        "audio_lstm_bidirectional_scan": ["weight_ih", "weight_hh", "bias_ih", "bias_hh"],
        "audio_adaptive_layer_norm": ["projection_weight", "projection_bias"],
        "audio_adain_instance_norm": ["norm_weight", "norm_bias"],
        "audio_scaled_sum_strided_checked": None,
        "audio_concat_channels_checked": None,
        "attention_full_token_major_checked": None,
        "linear_rows_checked": ["weight", "bias"],
        "embedding_three_table_layer_norm": ["word", "position", "token_type", "gamma", "beta"],
        "audio_duration_logits_to_frames": None,
        "runtime_extent_sum": None,
        "runtime_extent_scale": None,
        "runtime_extent_affine": None,
        "sinusoidal_features_checked": ["frequencies"],
        "sinusoidal_constant_tables_checked": ["positions", "frequencies"],
        "rope_pairwise_rows_checked": None,
        "audio_noise_counter_gaussian": None,
        "audio_spectrum_cartesian_checked": None,
        "audio_istft_complex_window_checked": None,
        "audio_upsample_linear_checked": None,
        "decoder_features_sequence": None,
        "audio_upsample_nearest_checked": None,
        "audio_conv_transpose1d_depthwise_checked": ["weight", "bias"],
        "audio_conv_transpose1d_dense_checked": ["weight", "bias"],
        "audio_conv_transpose1d_dense_crop_right_checked": ["weight", "bias"],
        "audio_reflect_pad1d_left_checked": None,
        "audio_zero_pad1d_left_checked": None,
        "audio_duration_expand": None,
        "runtime_copy_valid": None,
        "audio_istft_mag_phase": None,
        "audio_spectral_head_mag_phase": None,
        "audio_harmonic_source_checked": None,
        "alignment_attention_dtw": None,
        "attention_last_query_prob_trace": None,
        "audio_stft_mag_phase_checked": None,
        "clip_strided_checked": None,
        "tanh_strided_checked": None,
        "audio_snake_strided_checked": ["alpha"],
        "audio_snake_beta_strided_checked": ["alpha", "beta"],
        # Ops with quantized weights - look up in quant_summary
        "patch_proj": ["patch_emb"],
        "patch_proj_aux": ["patch_emb_aux"],
        "patch_projection_image": ["patch_emb", "patch_emb_aux", "patch_bias"],
        "patch_bias_add": None,
    "vision_position_ids": None,
    "position_ids_2d": None,
        "qkv_packed_proj": ["attn_qkv"],
        "qkv_proj": ["wq", "wk", "wv"],  # Split into 3 matmuls if no fused kernel
        "q_proj": ["wq"],
        "cross_q_proj": ["cross_wq"],
        "assistant_pre_projection": ["assistant_pre_projection"],
        "assistant_post_projection": ["assistant_post_projection"],
        "q_gate_proj": ["wq"],
        "attention_gate_projection": ["mla_gate_proj"],
        "k_proj": ["wk"],
        "v_proj": ["wv"],
        "cross_k_proj": ["cross_wk"],
        "cross_v_proj": ["cross_wv"],
        "recurrent_qkv_proj": ["attn_qkv"],
        "recurrent_gate_proj": ["attn_gate"],
        "recurrent_alpha_proj": ["ssm_alpha"],
        "recurrent_beta_proj": ["ssm_beta"],
        "recurrent_ssm_conv": ["ssm_conv1d"],
        "recurrent_out_proj": ["ssm_out"],
        "hyper_stream_expand": [],
        "hyper_mix_attn": ["attn_hyper_norm", "attn_hyper_mix_down", "attn_hyper_mix_up", "attn_hyper_inject"],
        "hyper_inject_attn": [],
        "hyper_mix_mlp": ["mlp_hyper_norm", "mlp_hyper_mix_down", "mlp_hyper_mix_up", "mlp_hyper_inject"],
        "hyper_inject_mlp": [],
        "hyper_mix_final": ["final_hyper_norm", "final_hyper_mix_down", "final_hyper_mix_up"],
        "ple_ngram_embed": ["ple_ngram_embedding", "ple_layer_multipliers", "ple_ngram_heads_offsets", "ple_ngram_heads_vocab_sizes"],
        "ple_key_proj": ["ple_key"],
        "ple_value_proj": ["ple_value"],
        "ple_gate_conv_inject": ["ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv"],
        "qsa_index_proj": ["index_qk"],
        "qsa_index_select": ["index_q_norm", "index_k_norm"],
        "qsa_attention": [],
    "mamba_in_proj": ["mamba_in_proj"],
    "mamba_in_proj_split": [],
    "mamba_dt_softplus": ["mamba_dt_bias"],
    "mamba_conv1d_silu": ["mamba_conv1d", "mamba_conv1d_bias"],
    "mamba_selective_scan": ["mamba_a", "mamba_d"],
    "mamba_rmsnorm_gate": ["mamba_norm"],
    "mamba_out_proj": ["mamba_out_proj"],
    "moe_router": ["moe_router"],
    "full_softmax_topk_router": [],
    "group_limited_topk_router": ["moe_router_bias"],
    "moe_relu2_expert_mlp": ["moe_expert_up", "moe_expert_down"],
    "shared_relu2_expert_mlp": ["moe_shared_up", "moe_shared_down"],
    "moe_swiglu_expert_mlp": ["moe_expert_gate", "moe_expert_gate_scale", "moe_expert_up", "moe_expert_up_scale", "moe_expert_down", "moe_expert_down_scale"],
    "moe_swiglu_packed_expert_mlp": ["moe_expert_gate_up", "moe_expert_down"],
    "shared_swiglu_expert_mlp": ["moe_shared_gate", "moe_shared_gate_scale", "moe_shared_up", "moe_shared_up_scale", "moe_shared_down", "moe_shared_down_scale"],
    "gated_shared_swiglu_expert_mlp": ["moe_shared_gate", "moe_shared_up", "moe_shared_down", "moe_shared_router"],
    "farskip_routed_shared_combine": ["moe_shared_gate", "moe_shared_up", "moe_shared_down"],
    "kv_a_proj": ["mla_kv_a_proj"],
    "kv_a_layernorm": ["mla_kv_a_norm"],
    "kv_lora_decompress": ["mla_kv_b_proj"],
    "partial_rope_concat": [],
    "mla_attention": [],
        "out_proj": ["wo"],
        "rwkv7_r_proj": ["attn_Wr"],
        "rwkv7_k_proj": ["attn_Wk"],
        "rwkv7_v_proj": ["attn_Wv"],
        "rwkv7_out_proj": ["attn_Wo"],
        "cross_out_proj": ["cross_wo"],
        "mlp_gate_up": ["w1"],
        "mlp_up": ["w3"],
        "mlp_down": ["w2"],
        "projector_fc1": ["mm0_w"],
        "projector_prep": [],
        "projector_fc2": ["mm1_w"],
        "branch_fc1": ["branch_fc1_w"],
        "branch_fc2": ["branch_fc2_w"],
        "dense_embedding_lookup": [],  # Uses token_emb, usually q8_0
        "logits": [],  # Uses lm_head/token_emb, usually q8_0

        # Ops with fp32 weights (no quant lookup needed)
        "audio_wav_decode": None,
        "audio_pcm_decode": None,
        "audio_resample": None,
        "audio_pad_or_truncate": None,
        "audio_hann_window": None,
        "audio_torch_cpu_randn": None,
        "audio_dither": None,
        "audio_preemphasis": None,
        "audio_stft_tables": None,
        "audio_stft": None,
        "audio_mel_filters": None,
        "audio_log_mel": None,
        "audio_feature_normalize": None,
        "audio_fastconformer_subsampling": [
            "conv0_weight", "conv0_bias",
            "depthwise1_weight", "depthwise1_bias",
            "pointwise1_weight", "pointwise1_bias",
            "depthwise2_weight", "depthwise2_bias",
            "pointwise2_weight", "pointwise2_bias",
            "linear_weight", "linear_bias",
        ],
        "audio_relative_position": None,
        "audio_fastconformer_block": [
            "ff1_norm_weight", "ff1_norm_bias", "ff1_up_weight", "ff1_up_bias",
            "ff1_down_weight", "ff1_down_bias", "attn_norm_weight", "attn_norm_bias",
            "q_weight", "q_bias", "k_weight", "k_bias", "v_weight", "v_bias",
            "relative_weight", "attn_bias_u", "attn_bias_v", "attn_out_weight",
            "attn_out_bias", "conv_norm_weight", "conv_norm_bias", "conv_pw1_weight",
            "conv_pw1_bias", "conv_dw_weight", "conv_dw_bias", "conv_bn_mean",
            "conv_bn_variance", "conv_bn_weight", "conv_bn_bias", "conv_pw2_weight",
            "conv_pw2_bias", "ff2_norm_weight", "ff2_norm_bias", "ff2_up_weight",
            "ff2_up_bias", "ff2_down_weight", "ff2_down_bias", "out_norm_weight",
            "out_norm_bias",
        ],
        "audio_encoder_projection": ["weight", "bias"],
        "audio_tdt_embedding": ["token_emb"],
        "audio_tdt_lstm": ["weight_ih", "weight_hh", "bias_ih", "bias_hh"],
        "audio_tdt_projection": ["weight", "bias"],
        "audio_tdt_joint_add": None,
        "audio_tdt_relu": None,
        "audio_tdt_joint_head": ["weight", "bias"],
        "audio_tdt_argmax": None,
        "audio_feature_window": None,
        "audio_conv1d_stem_1": ["audio_conv1_weight", "audio_conv1_bias"],
        "audio_conv1d_stem_2": ["audio_conv2_weight", "audio_conv2_bias"],
        "layout_channel_to_token": None,
        "cross_attn": None,
        "cross_attn_norm": None,
        "rmsnorm": None,  # gamma is always fp32
        "layernorm": None,  # gamma/beta are fp32
        "attn_norm": None,
        "block_rmsnorm": None,
        "post_attention_norm": None,
        "ffn_norm": None,
        "post_ffn_norm": None,
        "gemma4_per_layer_prepare": [
            "per_layer_token_emb",
            "per_layer_model_proj",
            "per_layer_proj_norm",
        ],
        "gemma4_per_layer_embed": [
            "per_layer_inp_gate",
            "per_layer_proj",
            "per_layer_post_norm",
            "layer_output_scale",
        ],
        "assistant_layer_scale": None,
        "final_logit_softcap": None,
        "final_logit_scale": None,
        "v_norm": [],
        "unweighted_rmsnorm": [],
        "qk_norm_no_weight_scaled": [],
        "final_rmsnorm": None,
        "qk_norm": None,  # Per-head RMSNorm gamma is always fp32
        "q_norm": None,  # Gemma4 assistant per-head Q RMSNorm gamma is fp32

        # Ops without weights (compute-only)
        "patchify": None,
        "position_embeddings": None,
        "vision_position_ids": None,
        "position_ids_2d": None,
        "split_qkv_packed": None,
        "mrope_qk": None,
        "rope_qk": None,
        "rope_q": None,
        "mla_kv_cache_batch_store": None,
        "mla_kv_cache_store": None,
        "kv_cache_store": None,  # Store K,V to KV cache (no weights)
        "kv_cache_store_shared_q": None,
        "attn": None,
        "attn_sliding": None,
        "attn_shared_kv": None,
        "attn_sliding_shared_kv": None,
        "split_q_gate": None,
        "recurrent_split_qkv": None,
        "recurrent_dt_gate": None,
        "recurrent_conv_state_update": None,
        "recurrent_silu": None,
        "recurrent_split_conv_qkv": None,
        "recurrent_qk_l2_norm": None,
        "recurrent_core": None,
        "recurrent_norm_gate": None,
        "rwkv7_time_mix_shifts": None,
        "rwkv7_ln0": None,
        "rwkv7_lora_gates": None,
        "rwkv7_vgate_produce": None,
        "rwkv7_vgate_vmix": None,
        "rwkv7_kk_factor": None,
        "rwkv7_norm_kk": None,
        "rwkv7_scale_k": None,
        "rwkv7_wkv_decode": None,
        "rwkv7_channelmix_decode": None,
        "attn_gate_sigmoid_mul": None,
        "attn_gate_softplus_mul": None,
        "residual_add": None,
        "add_stream": None,
        "silu_mul": None,
        "geglu": None,
        "spatial_merge": None,
        "projector_prep": None,
        "branch_spatial_merge": None,
        "branch_layernorm": None,
        "projector_gelu": None,
        "branch_gelu": None,
        "branch_concat": None,

        # Metadata ops (no kernel)
        "tokenizer": "metadata",  # Deprecated, use bpe_tokenizer
        "bpe_tokenizer": "metadata",  # BPE tokenizer init
        "wordpiece_tokenizer": "metadata",  # WordPiece tokenizer init
        "tiktoken_tokenizer": "metadata",  # TikToken tokenizer init
        "rwkv7_trie_tokenizer": "metadata",  # RWKV-7 trie tokenizer init
        "patch_embeddings": "metadata",  # Vision model patches
        "weight_tying": "metadata",
        "lm_head": "metadata",  # Signals separate lm_head weight (not tied)
    }
    BF16_DENSE_MATMUL_OPS = {
        "patch_proj",
        "patch_proj_aux",
        "qkv_packed_proj",
        "qkv_proj",
        "q_proj",
        "q_gate_proj",
        "attention_gate_projection",
        "k_proj",
        "v_proj",
        "out_proj",
        "mlp_gate_up",
        "mlp_up",
        "mlp_down",
        "projector_fc1",
        "projector_fc2",
        "branch_fc1",
        "branch_fc2",
        "assistant_pre_projection",
        "assistant_post_projection",
        "ple_key_proj",
        "ple_value_proj",
        "qsa_index_proj",
    }

    def map_op_to_kernel(op: str, layer_quant: Dict, mode: str, header_quant: Dict) -> List[str]:
        """
        Map template op → kernel ID(s).

        Logic:
            1. If metadata op → return []
            2. If has weight keys → lookup quant → find gemv/gemm kernel
            3. If fp32-only → find fp32 kernel

        Note: prefer_parallel is currently DISABLED (always False).
              OpenMP fork/join overhead makes per-kernel parallelism slower than
              serial for inference workloads (tested: 3.1 tok/s parallel vs 5.9
              tok/s serial on Qwen 0.5B). Needs a persistent thread pool instead
              of OpenMP parallel loops. See gemv_omp.c for the kernel
              implementations — they are numerically correct but need a different
              threading model.
        """
        # DISABLED: OpenMP fork/join overhead (~50-200us per call) makes parallel
        # kernels slower for inference. Each decode token calls kernels 500+ times,
        # so thread management overhead dominates. Needs persistent thread pool.
        use_parallel = False  # Was: prefer_parallel and op in PARALLEL_OPS

        # Contract-bearing operations are selected before GraphIR is built.
        # Legacy template overrides and heuristic dispatch are not consulted.
        resolved_plan = numerical_contract_by_template_op.get(op)
        if op in CIRCUIT_BOUND_PROVIDER_OPS:
            kernel_id = _require_circuit_kernel_mapping(
                template_kernels,
                op,
                circuit_name=str(template.get("name", "") or ""),
            )
            _validate_circuit_bound_provider(
                registry_by_id.get(kernel_id),
                op=op,
                provider_id=kernel_id,
                circuit_name=str(template.get("name", "") or ""),
                phase=mode,
            )
            # The final plan/emission check also requires equality with the
            # numerical resolver's provider when this op has a phase plan.
            return [kernel_id]

        if resolved_plan is not None:
            if resolved_plan.get("phase") != mode:
                raise RuntimeError(
                    f"HARD CONTRACT FAULT: resolved {op!r} plan is for "
                    f"{resolved_plan.get('phase')!r}, not active mode {mode!r}."
                )
            selected = str(resolved_plan["kernel"]["id"])
            validate_resolved_expert_storage(op, registry_by_id.get(selected, {}), layer_quant)
            return [selected]
        # Template-specified kernel overrides (keeps IR dumb and data-driven)
        if op == "rope_qk":
            return [_resolve_rope_qk_kernel(config, template_kernels, mode)]
        if op == "rope_q":
            override = str(template_kernels.get("rope_q", "") or "").strip()
            if not override:
                raise RuntimeError("HARD KERNEL RESOLUTION FAULT: rope_q requires an exact circuit kernel mapping.")
            return [override]
        if op == "mrope_qk":
            override = str(template_kernels.get("mrope_qk", "") or "").strip()
            if not override:
                raise RuntimeError("HARD KERNEL RESOLUTION FAULT: mrope_qk requires an exact circuit kernel mapping.")
            return [override]
        if op == "position_embeddings":
            return [_resolve_position_embeddings_kernel(config, template_kernels)]
        if op == "kv_cache_store_shared_q":
            override = str(template_kernels.get(op, "") or "").strip()
            if not override:
                raise RuntimeError(f"HARD KERNEL RESOLUTION FAULT: {op} requires an exact circuit kernel mapping.")
            return [override]
        if op == "assistant_layer_scale":
            override = str(template_kernels.get(op, "") or "").strip()
            if not override:
                raise RuntimeError(f"HARD KERNEL RESOLUTION FAULT: {op} requires an exact circuit kernel mapping.")
            return [override]

        if op in ("attn_shared_kv", "attn_sliding_shared_kv"):
            if op == "attn_sliding_shared_kv":
                mode_key = f"attn_sliding_shared_kv_{mode}"
                attn_kernel = template_kernels.get(mode_key) or template_kernels.get("attn_sliding_shared_kv")
            else:
                mode_key = f"attn_shared_kv_{mode}"
                attn_kernel = template_kernels.get(mode_key) or template_kernels.get("attn_shared_kv")
            if attn_kernel:
                return [attn_kernel]
            raise RuntimeError(
                f"HARD KERNEL RESOLUTION FAULT: {op}.{mode} requires an exact circuit kernel mapping."
            )

        if op in ("attn", "attn_sliding"):
            mode_key = f"{op}_{mode}"
            attn_kernel = template_kernels.get(mode_key) or template_kernels.get(op)
            decode_kv_cache_dtype = str(config.get("decode_kv_cache_dtype", "fp32") or "fp32").strip().lower()
            if (
                op == "attn"
                and mode == "decode"
                and decode_kv_cache_dtype in {"bf16", "bfloat16"}
                and attn_kernel == "attention_forward_decode_head_major_gqa_flash"
            ):
                attn_kernel = "attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract"
            elif (
                op == "attn"
                and mode == "decode"
                and decode_kv_cache_dtype in {"fp16", "f16"}
                and attn_kernel == "attention_forward_decode_head_major_gqa_flash"
            ):
                attn_kernel = "attention_forward_decode_head_major_gqa_flash_f16cache"
            if attn_kernel:
                return [attn_kernel]
            if op == "attn" and mode == "prefill" and not _attention_contract_is_causal(template, config):
                return ["attention_forward_full_head_major_gqa_flash_strided"]

        kernel_op = TEMPLATE_TO_KERNEL_OP.get(op)
        weight_info = OP_TO_WEIGHT_KEYS.get(op)

        # Composite providers own several independently quantized tensors. Their
        # concrete provider must follow the layer's complete storage tuple before
        # a circuit default is considered; otherwise a Q5_K default can be bound
        # to a Q6_K tensor and interpret every following row at the wrong stride.
        explicit_kernel = resolve_storage_aware_circuit_provider(
            registry,
            template_op=op,
            kernel_op=kernel_op,
            explicit_kernel=str(template_kernels.get(op, "") or "").strip(),
            weight_keys=weight_info,
            layer_quant=layer_quant,
            header_quant=header_quant,
            mode=mode,
            prefer_q8_activation=prefer_q8_activation,
            bf16_dense_matmul=op in BF16_DENSE_MATMUL_OPS,
        )
        if explicit_kernel is not None:
            return [explicit_kernel]

        if not kernel_op:
            return []

        # Metadata ops - no kernel
        if weight_info == "metadata":
            return []

        # Explicit no-weight math ops. These are real kernels, but they must not
        # flow through the header/footer weighted path below, which would invent
        # a q8_0 weight requirement and fail to bind kernels such as Gemma4 V RMSNorm.
        if op == "residual_save":
            return ["memcpy"]
        if op == "mla_attention":
            return [_require_phase_kernel_mapping(template_kernels, op, mode)]
        if op in {
            "v_norm",
            "unweighted_rmsnorm",
            "qk_norm_no_weight_scaled",
            "projector_prep",
            "group_limited_topk_router",
            "mamba_in_proj_split",
        }:
            kernel_id = find_kernel(
                registry,
                op=kernel_op,
                quant={},
                mode=mode,
                prefer_q8_activation=prefer_q8_activation,
                prefer_parallel=use_parallel,
            )
            return [kernel_id] if kernel_id else []

        # Ops with quantized weights
        if isinstance(weight_info, list) and weight_info:
            # NOTE: For v7, qkv_proj uses standard gemm_nt_* (prefill) or gemv_* (decode)
            # The head-major QKV projection kernel (ck_qkv_project_head_major_quant)
            # was from ckernel_orchestration.c which is not used in v7.
            # Fall through to standard matmul handling which splits into q_proj, k_proj, v_proj.

            # NOTE: For v7, out_proj uses standard gemm_nt_* (prefill) or gemv_* (decode)
            # The head-major attention projection kernel (ck_attention_project_head_major_quant)
            # was from ckernel_orchestration.c which is not used in v7.
            # Fall through to standard matmul handling below.

            composite_provider = resolve_weighted_composite_provider(
                registry,
                template_op=op,
                kernel_op=kernel_op,
                layer_quant=layer_quant,
                header_quant=header_quant,
                mode=mode,
                prefer_q8_activation=prefer_q8_activation,
            )
            if composite_provider is not None:
                return [composite_provider]
            if op == "shared_swiglu_expert_mlp":
                return [resolve_swiglu_moe_provider(
                    registry,
                    kernel_op=kernel_op,
                    layer_quant=layer_quant,
                    weight_prefix="moe_shared",
                    mode=mode,
                    prefer_q8_activation=prefer_q8_activation,
                )]
            if op == "gated_shared_swiglu_expert_mlp":
                return [resolve_swiglu_moe_provider(
                    registry,
                    kernel_op=kernel_op,
                    layer_quant=layer_quant,
                    weight_prefix="moe_shared",
                    mode=mode,
                    prefer_q8_activation=prefer_q8_activation,
                )]

            if op == "farskip_routed_shared_combine":
                gate_dtype = str(layer_quant.get("moe_shared_gate", "")).lower()
                up_dtype = str(layer_quant.get("moe_shared_up", "")).lower()
                down_dtype = str(layer_quant.get("moe_shared_down", "")).lower()
                if gate_dtype == "bf16" and up_dtype == "bf16" and down_dtype == "bf16":
                    return ["farskip_swiglu_shared_combine_bf16"]
                raise RuntimeError(
                    "FarSkip reference provider currently requires BF16 shared-expert weights; "
                    f"got gate={gate_dtype}, up={up_dtype}, down={down_dtype}"
                )

            if op == "moe_relu2_expert_mlp":
                up_dtype = str(layer_quant.get("moe_expert_up", "")).lower()
                down_dtype = str(layer_quant.get("moe_expert_down", "")).lower()
                if up_dtype == "q5_0" and down_dtype == "q8_0":
                    return ["moe_relu2_expert_forward_q5_0_q8_0"]
                if up_dtype == "q5_0" and down_dtype == "q5_0":
                    return ["moe_relu2_expert_forward_q5_0_q5_0"]
            if op == "shared_relu2_expert_mlp":
                up_dtype = str(layer_quant.get("moe_shared_up", "")).lower()
                down_dtype = str(layer_quant.get("moe_shared_down", "")).lower()
                if up_dtype == "q5_1" and down_dtype == "q8_0":
                    return ["moe_relu2_shared_forward_q5_1_q8_0"]

            # Try fused kernel first (e.g., qkv_projection)
            weight_dtype = layer_quant.get(weight_info[0], "fp32")
            if weight_dtype == "fp32":
                weight_dtype = header_quant.get(weight_info[0], weight_dtype)
            weight_dtype = str(weight_dtype or "fp32").lower()
            force_split_dense_qkv = op == "qkv_proj"
            if op in BF16_DENSE_MATMUL_OPS and weight_dtype == "bf16" and not force_split_dense_qkv:
                return ["gemm_nt_bf16" if mode == "prefill" else "gemv_bf16"]
            kernel_prefer_q8_activation = _prefer_q8_activation_for_op(op, prefer_q8_activation)
            if op in ("mlp_gate_up", "mlp_up", "mlp_down") and prefer_fp32_mlp_matmuls:
                kernel_prefer_q8_activation = False
            if op == "projector_fc2":
                # projector_fc2 consumes the fp32 GELU output from projector_fc1.
                # There is no intervening quantize op in the vision footer, so it
                # must stay on an fp32-activation kernel.
                kernel_prefer_q8_activation = False
            allow_q8_contract = bool(
                weight_dtype == "q8_0"
                and (
                    op in q8_contract_ops
                    or (prefer_q8_contract and kernel_prefer_q8_activation)
                )
            )
            if allow_q8_contract:
                # Preserve the reference contract flow: select the FP32-activation
                # kernel first, then remap to the internal Q8 contract adapter.
                kernel_prefer_q8_activation = False
            kernel_id = None if force_split_dense_qkv else find_kernel(
                registry, op=kernel_op, quant={"weight": weight_dtype}, mode=mode,
                prefer_q8_activation=kernel_prefer_q8_activation,
                prefer_parallel=use_parallel
            )
            kernel_id = _maybe_apply_q8_contract(
                kernel_id,
                weight_dtype,
                allow_q8_contract=allow_q8_contract,
            )
            if kernel_id:
                return [kernel_id]

            # Fallback: split into individual matmuls
            # Return list of (kernel_id, split_op_name) tuples
            kernels = []
            # Map weight key to split op name
            weight_to_split_op = {
                "wq": "q_proj", "wk": "k_proj", "wv": "v_proj",
                "w1": "mlp_gate", "w3": "mlp_up", "w2": "mlp_down",
                "attn_qkv": "recurrent_qkv_proj",
                "attn_gate": "recurrent_gate_proj",
                "ssm_alpha": "recurrent_alpha_proj",
                "ssm_beta": "recurrent_beta_proj",
            }
            for w_key in weight_info:
                w_dtype = layer_quant.get(w_key, "fp32")
                if w_dtype == "fp32":
                    w_dtype = header_quant.get(w_key, w_dtype)
                w_dtype = str(w_dtype or "fp32").lower()
                split_op = weight_to_split_op.get(w_key, op)
                split_plan = numerical_contract_by_template_op.get(split_op)
                if split_plan is not None:
                    if split_plan.get("phase") != mode:
                        raise RuntimeError(
                            f"HARD CONTRACT FAULT: resolved {split_op!r} plan is for "
                            f"{split_plan.get('phase')!r}, not active mode {mode!r}."
                        )
                    kernels.append((str(split_plan["kernel"]["id"]), split_op))
                    continue
                if split_op in BF16_DENSE_MATMUL_OPS and w_dtype == "bf16":
                    kernels.append((
                        "gemm_nt_bf16" if mode == "prefill" else "gemv_bf16",
                        split_op,
                    ))
                    continue
                split_prefer_q8_activation = _prefer_q8_activation_for_op(split_op, prefer_q8_activation)
                if split_op in ("mlp_gate_up", "mlp_down", "mlp_gate", "mlp_up") and prefer_fp32_mlp_matmuls:
                    split_prefer_q8_activation = False
                split_allow_q8_contract = bool(
                    prefer_q8_contract
                    and w_dtype == "q8_0"
                    and split_prefer_q8_activation
                )
                if split_allow_q8_contract:
                    split_prefer_q8_activation = False
                k = find_kernel(
                    registry, op="matmul", quant={"weight": w_dtype}, mode=mode,
                    prefer_q8_activation=split_prefer_q8_activation,
                    prefer_parallel=use_parallel
                )
                if k:
                    k = _maybe_apply_q8_contract(
                        k,
                        w_dtype,
                        allow_q8_contract=split_allow_q8_contract,
                    )
                    kernels.append((k, split_op))
            return kernels

        # Header/footer ops with weights (embedding, logits)
        if isinstance(weight_info, list) and not weight_info:
            # Header/footer ops with weights (embedding/logits).
            if op in ("dense_embedding_lookup", "embedding"):
                weight_dtype = header_quant.get("token_emb", "q8_0")
            elif op == "logits":
                if logits_weight_source == "lm_head":
                    weight_dtype = header_quant.get("lm_head")
                    if not weight_dtype:
                        raise RuntimeError(
                            "Logits contract failed: untied lm_head selected but lm_head dtype is missing "
                            "(expected output.weight/lm_head.weight in manifest quant summary)."
                        )
                else:
                    weight_dtype = header_quant.get("token_emb")
                    if not weight_dtype:
                        raise RuntimeError(
                            "Logits contract failed: tied logits selected but token_emb dtype is missing."
                        )
            else:
                weight_dtype = "q8_0"

            kernel_prefer_q8_activation = _prefer_q8_activation_for_op(op, prefer_q8_activation)
            if op == "logits" and prefer_fp32_logits:
                kernel_prefer_q8_activation = False
            allow_q8_contract = bool(
                prefer_q8_contract
                and weight_dtype == "q8_0"
                and kernel_prefer_q8_activation
            )
            if allow_q8_contract:
                kernel_prefer_q8_activation = False

            kernel_id = find_kernel(
                registry, op=kernel_op, quant={"weight": weight_dtype}, mode=mode,
                prefer_q8_activation=kernel_prefer_q8_activation,
                prefer_parallel=use_parallel
            )
            kernel_id = _maybe_apply_q8_contract(
                kernel_id,
                weight_dtype,
                allow_q8_contract=allow_q8_contract,
            )
            if op == "logits":
                print(
                    f"  [debug/logits] mode={mode} weight={weight_dtype} "
                    f"prefer_q8={kernel_prefer_q8_activation} "
                    f"prefer_fp32_logits={prefer_fp32_logits} -> {kernel_id}"
                )
            return [kernel_id] if kernel_id else []

        # Ops with fp32 weights or no weights
        kernel_id = find_kernel(
            registry, op=kernel_op, quant={"weight": "fp32"}, mode=mode,
            prefer_q8_activation=prefer_q8_activation,
            prefer_parallel=use_parallel
        )
        if kernel_id:
            return [kernel_id]

        # Try without weight quant requirement
        kernel_id = find_kernel(
            registry, op=kernel_op, quant={"weight": "none"}, mode=mode,
            prefer_q8_activation=prefer_q8_activation,
            prefer_parallel=use_parallel
        )
        return [kernel_id] if kernel_id else []

    def map_template_op_to_kernel(
        op: str,
        layer_quant: Dict,
        mode: str,
        header_quant: Dict,
        explicit_kernel: Optional[str] = None,
    ) -> List[str]:
        """Resolve and validate an authoritative circuit provider override."""
        explicit_kernel = str(explicit_kernel or "").strip()
        if not explicit_kernel:
            return map_op_to_kernel(op, layer_quant, mode, header_quant)

        _validate_circuit_bound_provider(
            registry_by_id.get(explicit_kernel),
            op=op,
            provider_id=explicit_kernel,
            circuit_name=str(template.get("name", "") or ""),
            phase=mode,
            fault="HARD CIRCUIT KERNEL FAULT",
        )
        if numerical_contract_by_template_op.get(op) is not None:
            resolved = map_op_to_kernel(op, layer_quant, mode, header_quant)
            if resolved != [explicit_kernel]:
                raise RuntimeError(
                    "HARD CIRCUIT KERNEL FAULT: explicit provider conflicts with "
                    f"the resolved numerical contract for {op!r}: "
                    f"circuit={explicit_kernel!r}, contract={resolved!r}."
                )
        return [explicit_kernel]

    # ═══════════════════════════════════════════════════════════
    # Parse template → Generate IR1
    # The builder walks the declared template graph and lowers explicit ops into
    # kernel calls. Keep the control vocabulary generic: if future templates add
    # branch/collect/stitch or route/dispatch/combine semantics, those should
    # arrive here as declared graph constructs, not as architecture-specific
    # if/else branches keyed on model families.
    # ═══════════════════════════════════════════════════════════

    # Track op instance counts during PASS 1 for data flow lookup
    pass1_instance_counts: Dict[tuple, int] = {}  # (layer, op_type) -> count

    def get_op_info(op_type: str, section: str, layer: int) -> dict:
        """Get op_id and instance for an op. Data flow is handled in IR Lower."""
        nonlocal pass1_instance_counts, global_op_id

        # Track instance for body ops (for repeated ops like rmsnorm, residual_add)
        if section == "body":
            key = (layer, op_type)
            instance = pass1_instance_counts.get(key, 0)
            pass1_instance_counts[key] = instance + 1
        else:
            instance = 0

        # Assign global op_id
        op_id = global_op_id
        global_op_id += 1

        return {
            "op_id": op_id,
            "instance": instance,
        }

    def annotate_branch_taps(emitted_start: int, section: str, layer: int, op_item: Dict[str, Any]) -> None:
        op_id = str(op_item.get("id", "") or "").strip()
        if not op_id or len(arranged_kernels) <= emitted_start:
            return
        taps = branch_tap_targets.get((section, layer, op_id))
        if not taps:
            return
        graph = arranged_kernels[-1].setdefault("graph", {})
        graph["branch_taps"] = copy.deepcopy(taps)

    def emit_branch_producers(section: str, layer_idx: int, op_item: Dict[str, Any], layer_quant: Dict[str, Any]) -> None:
        op_id = str(op_item.get("id", "") or "").strip()
        if not op_id:
            return
        taps = branch_tap_targets.get((section, layer_idx, op_id))
        if not taps:
            return

        branch_op_alias = {
            "spatial_merge": "branch_spatial_merge",
            "layernorm": "branch_layernorm",
        }

        for tap in taps:
            branch_name = str(tap.get("name", "") or "").strip()
            collect_contract = tap.get("collect_contract") if isinstance(tap.get("collect_contract"), dict) else {}
            collect_index = int(tap.get("collect_index", 0) or 0)
            producer_items = tap.get("producer_items", []) if isinstance(tap.get("producer_items"), list) else []

            for producer_item in producer_items:
                branch_op = str(producer_item.get("op", "") or "").strip()
                if not branch_op:
                    continue
                lowered_op = branch_op_alias.get(branch_op, branch_op)
                template_weight_refs = (
                    producer_item.get("weight_refs")
                    if isinstance(producer_item.get("weight_refs"), dict)
                    else {}
                )
                branch_quant = dict(layer_quant)
                if lowered_op == "branch_fc1" and "W" in template_weight_refs:
                    resolved = str(template_weight_refs["W"]).replace("{L}", str(layer_idx))
                    entry = weight_index.get(resolved)
                    if isinstance(entry, dict):
                        branch_quant["branch_fc1_w"] = str(entry.get("dtype", "fp32") or "fp32")
                if lowered_op == "branch_fc2" and "W" in template_weight_refs:
                    resolved = str(template_weight_refs["W"]).replace("{L}", str(layer_idx))
                    entry = weight_index.get(resolved)
                    if isinstance(entry, dict):
                        branch_quant["branch_fc2_w"] = str(entry.get("dtype", "fp32") or "fp32")
                kernels = map_template_op_to_kernel(
                    lowered_op,
                    branch_quant,
                    mode,
                    header_quant,
                    producer_item.get("kernel"),
                )

                params: Dict[str, Any] = _materialize_template_config_params(
                    producer_item.get("params"), config
                )
                output_view: Optional[Dict[str, Any]] = None
                output_view_decl = producer_item.get("output_view")
                if output_view_decl is not None:
                    if not isinstance(output_view_decl, dict) or output_view_decl.get("kind") != "collect_slice":
                        raise RuntimeError(
                            f"HARD CIRCUIT VIEW FAULT: branch {branch_name!r} output_view must declare kind='collect_slice'"
                        )
                    output_name = str(output_view_decl.get("output", "") or "").strip()
                    if not output_name:
                        raise RuntimeError(
                            f"HARD CIRCUIT VIEW FAULT: branch {branch_name!r} collect_slice must name its output"
                        )
                    collect_rows = int(collect_contract.get("rows", 0) or 0)
                    collect_slice_dim = int(collect_contract.get("slice_dim", 0) or 0)
                    collect_item_bytes = int(collect_contract.get("bytes_per_elem", 4) or 4)
                    if collect_rows <= 0 or collect_slice_dim <= 0 or collect_item_bytes <= 0:
                        raise RuntimeError(
                            f"HARD CIRCUIT VIEW FAULT: branch {branch_name!r} collect_slice has invalid extent"
                        )
                    output_view = {
                        "kind": "collect_slice",
                        "output": output_name,
                        "offset_bytes": collect_rows * collect_slice_dim * collect_index * collect_item_bytes,
                        "size_bytes": collect_rows * collect_slice_dim * collect_item_bytes,
                        "index": collect_index,
                    }

                graph_slots = _template_graph_slots(producer_item, mode)
                if output_view is not None:
                    declared_outputs = graph_slots.get("outputs", {}) if graph_slots else {}
                    if output_name not in declared_outputs:
                        raise RuntimeError(
                            f"HARD CIRCUIT VIEW FAULT: branch {branch_name!r} collect_slice output "
                            f"{output_name!r} is not a declared graph output"
                        )

                for k in kernels:
                    if isinstance(k, tuple):
                        kernel_id, split_op = k
                    else:
                        kernel_id, split_op = k, lowered_op
                    op_info = get_op_info(split_op, "branch", layer_idx)
                    arranged = {
                        "op_id": op_info["op_id"],
                        "kernel": kernel_id,
                        "op": split_op,
                        "template_op_id": f"branch.{branch_name}.{producer_item.get('id', split_op)}",
                        "section": "branch",
                        "layer": layer_idx,
                        "instance": op_info["instance"],
                        "branch_name": branch_name,
                        "branch_source_layer": layer_idx,
                        "branch_collect_index": collect_index,
                        "template_weight_refs": copy.deepcopy(template_weight_refs),
                        "params": params,
                    }
                    if graph_slots:
                        arranged["graph_slots"] = graph_slots
                    _copy_template_runtime_annotations(producer_item, arranged)
                    if output_view is not None and output_name == output_view.get("output"):
                        arranged["output_view"] = copy.deepcopy(output_view)
                    arranged_kernels.append(arranged)
                    print(
                        f"      [{op_info['op_id']:3d}] {split_op:20s} → {kernel_id}  "
                        f"(branch: {branch_name}, layer: {layer_idx})"
                    )

                if not kernels and OP_TO_WEIGHT_KEYS.get(lowered_op) != "metadata":
                    print(f"            {lowered_op:20s} → (no kernel)")

    for block_name in template["sequence"]:
        block_def = template["block_types"][block_name]
        if not _template_item_is_active(block_def, config):
            continue
        block_sequence = block_def.get("sequence", ["header", "body", "footer"])
        block_layer_count = num_layers
        block_layers_key = str(block_def.get("layers_from_config", "") or "").strip()
        if block_layers_key:
            if block_layers_key not in config:
                raise RuntimeError(
                    f"HARD CIRCUIT LAYER FAULT: block {block_name!r} requires "
                    f"missing config field {block_layers_key!r}."
                )
            block_layer_count = int(config[block_layers_key])
            if block_layer_count <= 0:
                raise RuntimeError(
                    f"HARD CIRCUIT LAYER FAULT: block {block_name!r} has invalid "
                    f"layer count {block_layer_count} from {block_layers_key!r}."
                )

        print(f"\n  Block: {block_name}")

        for section_name in block_sequence:
            section_def = block_def.get(section_name)
            if section_def is None:
                continue

            # Get active ops list. Section items may carry ids/metadata even when
            # the lowerer only needs the op names today. Footer stitches also
            # require every circuit-declared branch producer to be active.
            if section_name == "footer":
                ops = _normalize_block_footer_items(block_def, config)
            elif isinstance(section_def, dict):
                ops = _normalize_template_op_items(
                    section_def.get("ops", []), config=config
                )
            else:
                ops = _normalize_template_op_items(section_def, config=config)

            # Body: loop over layers
            if section_name == "body":
                for layer_idx in range(block_layer_count):
                    layer_key = f"layer.{layer_idx}"
                    base_layer_quant = quant_summary.get(layer_key, {})
                    if not isinstance(base_layer_quant, dict):
                        base_layer_quant = {}
                    layer_quant = _apply_layer_quant_aliases(
                        base_layer_quant,
                        block_def["body"],
                        config,
                        layer_idx,
                    )
                    layer_quant = _apply_layer_quant_entry_fallback(
                        layer_quant,
                        entry_dtype,
                        layer_idx,
                    )
                    # Reset instance counts for each layer
                    pass1_instance_counts = {k: v for k, v in pass1_instance_counts.items()
                                             if k[0] != layer_idx}

                    print(f"\n    Layer {layer_idx}:")
                    layer_items = _resolve_body_items_for_layer(
                        block_def["body"], config, layer_idx
                    )
                    layer_ops = [item["op"] for item in layer_items]

                    # Track pre-norm instance for quantize insertion
                    norm_instance = 0
                    active_pre_norm_quant_contract: Optional[str] = None
                    active_pre_norm_quant_op_name: Optional[str] = None
                    active_pre_norm_quant_instance = 0
                    active_pre_norm_quant_graph_slots: Optional[Dict[str, object]] = None
                    active_pre_norm_quant_live = False

                    for op_idx, op_item in enumerate(layer_items):
                        op = op_item["op"]
                        emitted_start = len(arranged_kernels)

                        # Check if we need to insert quantize op after rmsnorm
                        # v7 compatibility: quantize activation before Q8_0 activation kernels
                        if (
                            op in ACTIVATION_QUANTIZATION_ANCHOR_OP_NAMES
                            and op_idx + 1 < len(layer_ops)
                        ):
                            next_op = layer_ops[op_idx + 1]
                            next_item = layer_items[op_idx + 1]
                            next_kernels = []
                            next_kernels.extend(
                                map_template_op_to_kernel(
                                    next_op,
                                    layer_quant,
                                    mode,
                                    header_quant,
                                    next_item.get("kernel"),
                                )
                            )
                            needs_quantize = False

                            for nk in next_kernels:
                                nk_id = nk[0] if isinstance(nk, tuple) else nk
                                if kernel_needs_q8_activation(registry, nk_id):
                                    needs_quantize = True
                                    break

                            if needs_quantize:
                                # Insert quantize op after pre-norm (will be appended after op below)
                                pass  # Flag is set, handled below

                        # Insert residual_save BEFORE pre-norm to save input for skip connection
                        if should_insert_residual_save(layer_ops, op_idx, op_item):
                            residual_save_op_name = f"residual_save"
                            residual_save_info = get_op_info(residual_save_op_name, "body", layer_idx)
                            arranged_kernels.append({
                                "op_id": residual_save_info["op_id"],
                                "kernel": "memcpy",
                                "op": residual_save_op_name,
                                "template_op_id": op_item.get("id"),
                                "section": "body",
                                "layer": layer_idx,
                                "instance": norm_instance,  # Same instance as pre-norm
                                "_auto_inserted": True,
                            })
                            print(f"      [{residual_save_info['op_id']:3d}] {residual_save_op_name:20s} → memcpy  (inst: {norm_instance}) [AUTO-INSERTED before {op}]")

                        kernels = map_template_op_to_kernel(
                            op,
                            layer_quant,
                            mode,
                            header_quant,
                            op_item.get("kernel"),
                        )

                        # Check if we need to insert quantize op BEFORE out_proj or mlp_down
                        # v7 compatibility: quantize activation output before these projections
                        if op in ("out_proj", "mlp_down", "recurrent_out_proj", "mamba_out_proj") and kernels:
                            first_kernel = kernels[0]
                            fk_id = first_kernel[0] if isinstance(first_kernel, tuple) else first_kernel
                            if kernel_needs_q8_activation(registry, fk_id):
                                for kreg in registry.get("kernels", []):
                                    if kreg.get("id") == fk_id:
                                        act_dtype, quant_contract = (
                                            get_kernel_activation_quantization_contract(
                                                registry, fk_id, mode
                                            )
                                        )
                                        quantize_kernel = get_quantize_kernel_for_activation(
                                            registry, act_dtype, quant_contract
                                        )
                                        if quantize_kernel:
                                            quant_op_name = f"quantize_{op}_input"
                                            quant_op_info = get_op_info(quant_op_name, "body", layer_idx)
                                            quant_arranged = {
                                                "op_id": quant_op_info["op_id"],
                                                "kernel": quantize_kernel,
                                                "op": quant_op_name,
                                                "template_op_id": op_item.get("id"),
                                                "section": "body",
                                                "layer": layer_idx,
                                                "instance": 0,
                                            }
                                            graph_slots = _template_graph_slots(op_item, mode)
                                            graph_inputs = graph_slots.get("inputs", {})
                                            projection_input = (
                                                graph_inputs.get("x")
                                                or graph_inputs.get("A")
                                                or graph_inputs.get("input")
                                            )
                                            if projection_input:
                                                quant_arranged["graph_slots"] = {
                                                    "inputs": {"input": projection_input},
                                                    "outputs": {"output": "main_stream_q8"},
                                                }
                                            arranged_kernels.append(quant_arranged)
                                            # Projection-input quantizers share the
                                            # planner-owned Q8 workspace. Writing a
                                            # transformed stream there invalidates
                                            # the earlier pre-norm value.
                                            active_pre_norm_quant_live = False
                                            print(f"      [{quant_op_info['op_id']:3d}] {quant_op_name:20s} → {quantize_kernel}  (inst: 0) [AUTO-INSERTED]")
                                        break

                        for k in kernels:
                            # Handle both plain kernel ID and (kernel_id, split_op) tuples
                            if isinstance(k, tuple):
                                kernel_id, split_op = k
                            else:
                                kernel_id, split_op = k, op

                            # A normed FP32 stream may feed consumers that share
                            # Q8_K storage but require different arithmetic
                            # contracts. Re-quantize at the exact consumer
                            # boundary instead of treating storage identity as
                            # numerical-contract identity.
                            if (
                                op in PRE_NORM_Q8_DIRECT_CONSUMERS
                                and kernel_needs_q8_activation(registry, kernel_id)
                            ):
                                act_dtype, required_contract = (
                                    get_kernel_activation_quantization_contract(
                                        registry, kernel_id, mode
                                    )
                                )
                                if (
                                    required_contract != active_pre_norm_quant_contract
                                    or not active_pre_norm_quant_live
                                ):
                                    if not active_pre_norm_quant_op_name:
                                        raise RuntimeError(
                                            "HARD NUMERICAL CONTRACT FAULT: Q8 consumer "
                                            f"{kernel_id!r} has no active pre-norm quantizer."
                                        )
                                    quantize_kernel = get_quantize_kernel_for_activation(
                                        registry, act_dtype, required_contract
                                    )
                                    quant_op_info = get_op_info(
                                        active_pre_norm_quant_op_name, "body", layer_idx
                                    )
                                    quant_arranged = {
                                        "op_id": quant_op_info["op_id"],
                                        "kernel": quantize_kernel,
                                        "op": active_pre_norm_quant_op_name,
                                        "template_op_id": op_item.get("id"),
                                        "section": "body",
                                        "layer": layer_idx,
                                        "instance": active_pre_norm_quant_instance,
                                        "_auto_inserted": True,
                                    }
                                    if active_pre_norm_quant_graph_slots:
                                        quant_arranged["graph_slots"] = copy.deepcopy(
                                            active_pre_norm_quant_graph_slots
                                        )
                                    arranged_kernels.append(quant_arranged)
                                    print(
                                        f"      [{quant_op_info['op_id']:3d}] "
                                        f"{active_pre_norm_quant_op_name:20s} → "
                                        f"{quantize_kernel}  "
                                        f"(inst: {active_pre_norm_quant_instance}) "
                                        f"[AUTO-INSERTED contract switch]"
                                    )
                                    active_pre_norm_quant_contract = required_contract
                                    active_pre_norm_quant_live = True

                            # Get op_id and instance (data flow is handled in IR Lower)
                            op_info = get_op_info(split_op, "body", layer_idx)

                            arranged = {
                                "op_id": op_info["op_id"],
                                "kernel": kernel_id,
                                "op": split_op,
                                "template_op_id": op_item.get("id"),
                                "section": "body",
                                "layer": layer_idx,
                                "instance": op_info["instance"],
                                "params": _materialize_template_config_params(
                                    op_item.get("params"), config
                                ),
                            }
                            graph_slots = _template_graph_slots(op_item, mode)
                            # Legacy input-only overrides retain the declared dataflow output.
                            # Phase-specific contracts still require every edge explicitly.
                            if (split_op == "mlp_down" and set(graph_slots) == {"inputs"}
                                    and "graph_slots_by_phase" not in op_item
                                    and "outputs" not in op_item.get("graph_slots", {})):
                                from .dataflow import OP_DATAFLOW
                                graph_slots["outputs"] = {
                                    port: spec["slot"]
                                    for port, spec in OP_DATAFLOW[split_op]["outputs"].items()
                                }
                            if graph_slots:
                                arranged["graph_slots"] = graph_slots
                            _copy_template_runtime_annotations(op_item, arranged)
                            if isinstance(op_item.get("weight_refs"), dict):
                                arranged["template_weight_refs"] = copy.deepcopy(
                                    op_item["weight_refs"]
                                )
                            arranged_kernels.append(arranged)
                            print(f"      [{op_info['op_id']:3d}] {split_op:20s} → {kernel_id}  (inst: {op_info['instance']})")

                        annotate_branch_taps(emitted_start, "body", layer_idx, op_item)
                        emit_branch_producers("body", layer_idx, op_item, layer_quant)

                        if not kernels and OP_TO_WEIGHT_KEYS.get(op) != "metadata":
                            print(f"            {op:20s} → (no kernel)")

                        # Insert one quantize op after a declared activation
                        # anchor if any direct projection consumer needs a Q8
                        # activation. Some projections share the anchor output,
                        # so checking only the immediate next op can miss the
                        # required quantized view.
                        if (
                            op in ACTIVATION_QUANTIZATION_ANCHOR_OP_NAMES
                            and op_idx + 1 < len(layer_ops)
                        ):
                            section_kernels = []
                            for future_op_item in layer_items[op_idx + 1:]:
                                future_op = future_op_item["op"]
                                if future_op in PRE_NORM_OP_NAMES:
                                    break
                                # Only projections that directly consume the
                                # normed stream should trigger quantize_input_N.
                                # Later consumers such as out_proj/mlp_down have
                                # their own quantize insertion after attention
                                # or activation transforms.
                                if future_op not in PRE_NORM_Q8_DIRECT_CONSUMERS:
                                    break
                                section_kernels.extend(
                                    map_template_op_to_kernel(
                                        future_op,
                                        layer_quant,
                                        mode,
                                        header_quant,
                                        future_op_item.get("kernel"),
                                    )
                                )

                            for nk in section_kernels:
                                nk_id = nk[0] if isinstance(nk, tuple) else nk
                                if kernel_needs_q8_activation(registry, nk_id):
                                    # Get activation dtype from kernel
                                    for kreg in registry.get("kernels", []):
                                        if kreg.get("id") == nk_id:
                                            act_dtype, quant_contract = (
                                                get_kernel_activation_quantization_contract(
                                                    registry, nk_id, mode
                                                )
                                            )
                                            quantize_kernel = get_quantize_kernel_for_activation(
                                                registry, act_dtype, quant_contract
                                            )
                                            if quantize_kernel:
                                                quant_op_name = f"quantize_input_{norm_instance}"
                                                quant_op_info = get_op_info(quant_op_name, "body", layer_idx)
                                                quant_arranged = {
                                                    "op_id": quant_op_info["op_id"],
                                                    "kernel": quantize_kernel,
                                                    "op": quant_op_name,
                                                    "template_op_id": op_item.get("id"),
                                                    "section": "body",
                                                    "layer": layer_idx,
                                                    "instance": norm_instance,
                                                }
                                                norm_graph_slots = (
                                                    op_item.get("graph_slots")
                                                    if isinstance(op_item, dict)
                                                    else None
                                                )
                                                norm_outputs = (
                                                    norm_graph_slots.get("outputs")
                                                    if isinstance(norm_graph_slots, dict)
                                                    else None
                                                )
                                                if isinstance(norm_outputs, dict):
                                                    normalized_slot = norm_outputs.get("output")
                                                    if isinstance(normalized_slot, str) and normalized_slot:
                                                        quant_arranged["graph_slots"] = {
                                                            "inputs": {"input": normalized_slot},
                                                            "outputs": {"output": "main_stream_q8"},
                                                        }
                                                elif op == "block_rmsnorm":
                                                    quant_arranged["graph_slots"] = {
                                                        "inputs": {"input": "layer_input"},
                                                        "outputs": {"output": "main_stream_q8"},
                                                    }
                                                arranged_kernels.append(quant_arranged)
                                                active_pre_norm_quant_contract = quant_contract
                                                active_pre_norm_quant_op_name = quant_op_name
                                                active_pre_norm_quant_instance = norm_instance
                                                active_pre_norm_quant_graph_slots = copy.deepcopy(
                                                    quant_arranged.get("graph_slots")
                                                )
                                                active_pre_norm_quant_live = True
                                                print(f"      [{quant_op_info['op_id']:3d}] {quant_op_name:20s} → {quantize_kernel}  (inst: {norm_instance}) [AUTO-INSERTED]")
                                            break
                                    break
                            norm_instance += 1

            # Header/Footer: run once (no layer quant)
            else:
                print(f"\n    {section_name.capitalize()}:")
                footer_quantize_inserted = False  # Track if we've inserted quantize for footer
                for op_idx, op_item in enumerate(ops):
                    op = op_item["op"]
                    emitted_start = len(arranged_kernels)
                    if op == "patch_embeddings":
                        for patch_op in ("patchify", "patch_proj"):
                            kernels = map_op_to_kernel(patch_op, {}, mode, header_quant)
                            for k in kernels:
                                if isinstance(k, tuple):
                                    kernel_id, split_op = k
                                else:
                                    kernel_id, split_op = k, patch_op
                                op_info = get_op_info(split_op, section_name, -1)
                                arranged_kernels.append({
                                    "op_id": op_info["op_id"],
                                    "kernel": kernel_id,
                                    "op": split_op,
                                    "template_op_id": op_item.get("id"),
                                    "section": section_name,
                                    "layer": -1,
                                    "instance": op_info["instance"],
                                    "params": _materialize_template_config_params(
                                        op_item.get("params"), config
                                    ),
                                })
                                print(f"      [{op_info['op_id']:3d}] {split_op:20s} → {kernel_id}  (inst: {op_info['instance']})")
                            if not kernels:
                                print(f"            {patch_op:20s} → (no kernel)")
                        annotate_branch_taps(emitted_start, section_name, -1, op_item)
                        continue
                    kernels = map_template_op_to_kernel(
                        op,
                        {},
                        mode,
                        header_quant,
                        op_item.get("kernel"),
                    )

                    # Footer: Insert quantize op BEFORE any op that needs Q8 activation
                    # (after rmsnorm outputs FP32, before logits needs Q8_0)
                    if section_name == "footer" and not footer_quantize_inserted:
                        for k in kernels:
                            k_id = k[0] if isinstance(k, tuple) else k
                            if kernel_needs_q8_activation(registry, k_id):
                                # Get activation dtype from kernel
                                for kreg in registry.get("kernels", []):
                                    if kreg.get("id") == k_id:
                                        act_dtype, quant_contract = (
                                            get_kernel_activation_quantization_contract(
                                                registry, k_id, mode
                                            )
                                        )
                                        quantize_kernel = get_quantize_kernel_for_activation(
                                            registry, act_dtype, quant_contract
                                        )
                                        if quantize_kernel:
                                            quant_op_name = "quantize_final_output"
                                            quant_op_info = get_op_info(quant_op_name, section_name, -1)
                                            arranged_kernels.append({
                                                "op_id": quant_op_info["op_id"],
                                                "kernel": quantize_kernel,
                                                "op": quant_op_name,
                                                "template_op_id": op_item.get("id"),
                                                "section": section_name,
                                                "layer": -1,
                                                "instance": 0,
                                            })
                                            print(f"      [{quant_op_info['op_id']:3d}] {quant_op_name:20s} → {quantize_kernel}  (inst: 0) [AUTO-INSERTED before {op}]")
                                            footer_quantize_inserted = True
                                        break
                                break

                    for k in kernels:
                        # Handle both plain kernel ID and (kernel_id, split_op) tuples
                        if isinstance(k, tuple):
                            kernel_id, split_op = k
                        else:
                            kernel_id, split_op = k, op

                        # Get op_id and instance (data flow is handled in IR Lower)
                        op_info = get_op_info(split_op, section_name, -1)

                        arranged = {
                            "op_id": op_info["op_id"],
                            "kernel": kernel_id,
                            "op": split_op,
                            "template_op_id": op_item.get("id"),
                            "section": section_name,
                            "layer": -1,
                            "instance": op_info["instance"],
                            "params": _materialize_template_config_params(
                                op_item.get("params"), config
                            ),
                        }
                        graph_slots = _template_graph_slots(op_item, mode)
                        if graph_slots:
                            arranged["graph_slots"] = graph_slots
                        _copy_template_runtime_annotations(op_item, arranged)
                        if isinstance(op_item.get("weight_refs"), dict):
                            arranged["template_weight_refs"] = copy.deepcopy(
                                op_item["weight_refs"]
                            )
                        arranged_kernels.append(arranged)
                        print(f"      [{op_info['op_id']:3d}] {split_op:20s} → {kernel_id}  (inst: {op_info['instance']})")

                    annotate_branch_taps(emitted_start, section_name, -1, op_item)

                    if not kernels:
                        if OP_TO_WEIGHT_KEYS.get(op) == "metadata":
                            print(f"            {op:20s} → (metadata)")
                        else:
                            print(f"            {op:20s} → (no kernel)")

    print(f"\n✓ Pass 1: Generated {len(arranged_kernels)} kernel calls")

    # GraphIR records the selected provider's execution capability for every
    # versioned kernel map. Later stages may carry it but must not reinterpret it.
    alternatives = storage_reductions(expanded, mode)
    required_provider_numerics = template_contract.get("provider_numerical_requirements", {})
    if not isinstance(required_provider_numerics, dict):
        raise RuntimeError("HARD PROVIDER NUMERICAL FAULT: circuit requirements must be an object")
    for arranged in arranged_kernels:
        kernel_id = str(arranged.get("kernel", ""))
        _validate_selected_provider_contract(
            arranged, registry_by_id.get(kernel_id, {}), config,
            required_provider_numerics,
        )
        capability = kernel_execution_capabilities.get(kernel_id)
        if capability is not None:
            arranged["resolved_execution"] = _graph_ir_execution_metadata(capability)
        plan = numerical_contract_by_template_op.get(str(arranged.get("op", "")))
        if plan is None:
            bind_storage_reduction(arranged, registry_by_id.get(kernel_id, {}), alternatives, mode)
            provider = catalog["kernels"].get(kernel_id, registry_by_id.get(kernel_id, {}))
            _guard_unresolved_reduction(provider, numerical_registry["contracts"], shared_ops,
                                        config.get("numerical_contract_mode", "bringup"))
            continue
        arranged["required_contract"] = copy.deepcopy(plan["requirements"])
        arranged["resolved_contract"] = _graph_ir_contract_metadata(plan)

    # Join explicit circuit edges to the selected provider's canonical logical
    # interface before dataflow or memory planning can reinterpret them. Maps
    # without operation_interface remain visible migration debt; once a map is
    # hardened, every explicit graph_slots declaration becomes fail-closed.
    for arranged in arranged_kernels:
        kernel_id = str(arranged.get("kernel", "") or "")
        provider = registry_by_id.get(kernel_id, {})
        interface_id = str(provider.get("operation_interface", "") or "").strip()
        if not interface_id:
            continue
        interface = operation_interfaces.get(interface_id)
        if interface is None:
            raise RuntimeError(
                "HARD CIRCUIT INTERFACE FAULT: selected provider interface is absent "
                f"from the canonical catalog: provider={kernel_id!r}, "
                f"interface={interface_id!r}."
            )
        resolved = arranged.get("resolved_contract")
        resolved_interface = (
            str(resolved.get("operation_interface", "") or "").strip()
            if isinstance(resolved, dict)
            else ""
        )
        if resolved_interface and resolved_interface != interface_id:
            raise RuntimeError(
                "HARD CIRCUIT INTERFACE FAULT: numerical resolution and selected "
                f"provider disagree: op={arranged.get('op')!r}, "
                f"resolved={resolved_interface!r}, provider={interface_id!r}."
            )
        selection = provider.get("selection")
        if isinstance(selection, dict):
            phases = selection.get("phases")
            if isinstance(phases, list) and mode not in phases:
                raise RuntimeError(
                    "HARD CIRCUIT INTERFACE FAULT: selected provider is not certified "
                    f"for this phase: provider={kernel_id!r}, phase={mode!r}, "
                    f"certified={phases!r}."
                )
        context = (
            f"circuit={template.get('name', '<embedded>')} "
            f"section={arranged.get('section')} layer={arranged.get('layer')} "
            f"op={arranged.get('op')} instance={arranged.get('instance', 0)}"
        )
        try:
            arranged["interface_validation"] = validate_graph_slots(
                graph_slots=arranged.get("graph_slots"),
                interface=interface,
                provider_id=kernel_id,
                operation=str(arranged.get("op", "")),
                phase=mode,
                context=context,
            )
        except CircuitInterfaceError as exc:
            raise BuildDiagnosticError(
                str(exc),
                code="CKE-V8-CIRCUIT-INTERFACE",
                stage="circuit_validation",
                summary=exc.summary,
                remediation=exc.remediation,
                location={
                    "circuit": template.get("name", "<embedded>"),
                    "section": arranged.get("section"),
                    "layer": arranged.get("layer"),
                    "operation": arranged.get("op"),
                    "instance": arranged.get("instance", 0),
                    "provider": kernel_id,
                    "operation_interface": interface_id,
                },
                expected=exc.expected,
                observed={**exc.observed, "interface_detail": exc.detail},
            ) from exc

    _attach_semantic_checkpoints(template, arranged_kernels, registry, config)

    # ═══════════════════════════════════════════════════════════
    # PASS 1.5: Add dataflow information
    # For each op, record what it reads from and writes to
    # This enables the memory planner to assign physical buffers
    # ═══════════════════════════════════════════════════════════
    print(f"\n  Pass 1.5: Computing dataflow graph...")

    current_layer = -1
    for ir_op in arranged_kernels:
        op_id = ir_op["op_id"]
        op_type = ir_op["op"]
        layer = ir_op["layer"]
        instance = ir_op.get("instance", 0)

        # Reset tracker for new layer
        if layer != current_layer and layer >= 0:
            dataflow_tracker.reset_for_layer(layer)
            current_layer = layer

        # Record dataflow for this op (override input slot based on kernel activation dtype)
        kernel_id = ir_op.get("kernel")
        input_override = _input_slot_override_for_kernel(op_type, kernel_id)
        graph_slots = ir_op.get("graph_slots", {}) if isinstance(ir_op.get("graph_slots"), dict) else {}
        interface_validation = ir_op.get("interface_validation")
        if (
            isinstance(interface_validation, dict)
            and interface_validation.get("status") == "validated"
        ):
            explicit_input_override = dict(interface_validation.get("inputs", {}))
            explicit_output_override = dict(interface_validation.get("outputs", {}))
        else:
            explicit_input_override = _canonical_graph_slot_overrides(
                op_type,
                "inputs",
                graph_slots.get("inputs") if isinstance(graph_slots.get("inputs"), dict) else {},
            )
            explicit_output_override = _canonical_graph_slot_overrides(
                op_type,
                "outputs",
                graph_slots.get("outputs") if isinstance(graph_slots.get("outputs"), dict) else {},
            )
        # Template graph_slots describe the semantic producer/consumer edge.
        # Kernel activation dtype decides the physical view of that edge. For
        # example GLM4 q_proj semantically consumes main_stream, but a Q4_K x
        # Q8_K kernel must read main_stream_q8 produced by quantize_input_0.
        # Keep the kernel ABI override last so explicit circuit slots cannot
        # accidentally wire a quantized kernel back to the FP32 stream.
        merged_input_override = dict(explicit_input_override or {})
        kernel_act = str(kernel_act_dtype.get(kernel_id, "fp32") or "fp32").lower() if kernel_id else "fp32"
        if input_override:
            # Explicit template graph slots are the semantic edge. For FP32-activation
            # kernels no physical view remap is needed, so preserve explicit sources
            # such as Kimi's block_rmsnorm -> layer_input. Quantized kernels still
            # override to the Q8 physical view produced by an inserted quantize op.
            if not (explicit_input_override and kernel_act == "fp32"):
                merged_input_override.update(input_override)
                # OP_DATAFLOW uses canonical semantic names such as ``x``,
                # while hardened provider interfaces may expose the same
                # activation as ``A``. Apply the selected quantized physical
                # view to the provider's declared activation port as well.
                # Otherwise the semantic slot can bypass the planner-owned Q8
                # workspace, or force an inserted quantizer to read and write
                # that workspace in place.
                if (
                    explicit_input_override
                    and kernel_act != "fp32"
                    and isinstance(interface_validation, dict)
                    and interface_validation.get("status") == "validated"
                ):
                    physical_slots = set(input_override.values())
                    if len(physical_slots) == 1:
                        physical_slot = next(iter(physical_slots))
                        input_dtypes = (
                            interface_validation.get("port_dtypes", {}).get("inputs", {})
                        )
                        for port_name in explicit_input_override:
                            if str(input_dtypes.get(port_name, "")).lower() == kernel_act:
                                merged_input_override[port_name] = physical_slot
        dataflow_info = dataflow_tracker.record_op(
            op_id,
            op_type,
            layer,
            instance,
            merged_input_override or None,
            explicit_output_override or None,
            ir_op.get("interface_validation"),
        )
        for input_name, input_info in dataflow_info.get("inputs", {}).items():
            source = str(input_info.get("from", ""))
            if input_name in explicit_input_override and source.startswith("uninitialized:"):
                raise RuntimeError(
                    "HARD CIRCUIT DATAFLOW FAULT: explicit graph input reads an "
                    f"uninitialized slot: op={op_type!r}, layer={layer}, "
                    f"input={input_name!r}, slot={input_info.get('slot')!r}."
                )
        ir_op["dataflow"] = dataflow_info

    # Print dataflow stats
    stats = dataflow_tracker.get_stats()
    print(f"  ✓ Pass 1.5: Added dataflow to {len(arranged_kernels)} ops")
    print(f"    Active slots: {', '.join(stats['slots_active'])}")

    # ═══════════════════════════════════════════════════════════
    # PASS 2: Bind weights from sidecar entries
    # Uses instance counts from PASS 1 (stored in ir_op["instance"])
    # ═══════════════════════════════════════════════════════════
    print(f"\n  Pass 2: Binding weights from sidecar...")

    # Mapping for repeated ops: (op_type, instance_index) -> weight_keys
    # Instance index is 0-based (first occurrence = 0)
    REPEATED_OP_WEIGHTS = {
        # rmsnorm: 1st (pre-attention) uses ln1_gamma, 2nd (pre-MLP) uses ln2_gamma
        ("rmsnorm", 0): ["ln1_gamma"],      # Pre-attention norm
        ("rmsnorm", 1): ["ln2_gamma"],      # Pre-MLP norm
        ("layernorm", 0): ["ln1_gamma", "ln1_beta"],  # Pre-attention norm
        ("layernorm", 1): ["ln2_gamma", "ln2_beta"],  # Pre-MLP norm
        ("attn_norm", 0): ["ln1_gamma"],    # Pre-attention norm (Gemma)
        ("block_rmsnorm", 0): ["ln1_gamma"], # Generic pre-block norm
        ("block_rmsnorm", 1): ["post_attention_norm"], # Second Kimi MLA block norm before MLP/MoE
        ("ffn_norm", 0): ["ln2_gamma"],     # Pre-MLP norm (Gemma)
        ("post_attention_norm", 0): ["post_attention_norm"],
        ("post_ffn_norm", 0): ["post_ffn_norm"],
        ("v_norm", 0): [],
        # residual_add: both instances use same weights (none), but tracked for consistency
        ("residual_add", 0): [],            # Post-attention residual
        ("residual_add", 1): [],            # Post-MLP residual
    }

    # Footer-specific weights (no instance tracking needed)
    FOOTER_OP_WEIGHTS = {
        "rmsnorm": ["final_ln_weight", "final_ln_bias"],
        "layernorm": ["final_ln_weight", "final_ln_bias"],
        "final_rmsnorm": ["final_ln_weight", "final_ln_bias"],
    }

    def _footer_weight_keys(op_name: str) -> List[str]:
        if op_name == "logits":
            if logits_weight_source == "none":
                return []
            return ["lm_head"] if logits_weight_source == "lm_head" else ["token_emb"]
        if op_name in FOOTER_OP_WEIGHTS:
            return FOOTER_OP_WEIGHTS[op_name]
        return TEMPLATE_OP_WEIGHTS.get(op_name, [])

    def _header_weight_keys(op_name: str) -> List[str]:
        if op_name == "patch_proj" and "patch_proj_aux" in header_ops and "patch_bias_add" in header_ops:
            # Qwen3-VL applies the shared patch bias after the dual projection streams
            # are merged, so keep the first projection weight-only here.
            return ["patch_emb"]
        return TEMPLATE_OP_WEIGHTS.get(op_name, [])

    def resolve_weight_name(weight_key: str, op_section: str, op_layer: int) -> Optional[str]:
        patterns = WEIGHT_PATTERNS.get(weight_key, [weight_key])
        candidates: List[str] = []
        for pattern in patterns:
            name = str(pattern)
            if op_section == "body":
                name = name.replace("{L}", str(op_layer))
            candidates.append(name)

        # Back-compat direct fallback.
        direct = f"layer.{op_layer}.{weight_key}" if op_section == "body" else str(weight_key)
        if direct not in candidates:
            candidates.append(direct)

        for cand in candidates:
            if cand in weight_index:
                return cand
        return None

    def resolve_branch_weight_name(ir_op: Dict[str, Any], weight_key: str) -> Optional[str]:
        explicit_refs = ir_op.get("template_weight_refs") if isinstance(ir_op.get("template_weight_refs"), dict) else {}
        branch_layer_raw = ir_op.get("branch_source_layer", ir_op.get("layer", -1))
        try:
            branch_layer = int(branch_layer_raw)
        except Exception:
            branch_layer = -1
        explicit = explicit_refs.get(_resolve_branch_weight_ref_alias(weight_key))
        if isinstance(explicit, str) and explicit.strip():
            cand = explicit.replace("{L}", str(branch_layer))
            if cand in weight_index:
                return cand
        if branch_layer < 0:
            return None
        patterns = WEIGHT_PATTERNS.get(weight_key, [weight_key])
        for pattern in patterns:
            cand = str(pattern).replace("{L}", str(branch_layer))
            if cand in weight_index:
                return cand
        return None

    def resolve_explicit_weight_name(
        ir_op: Dict[str, Any], weight_key: str
    ) -> Optional[str]:
        explicit_refs = (
            ir_op.get("template_weight_refs")
            if isinstance(ir_op.get("template_weight_refs"), dict)
            else {}
        )
        explicit = explicit_refs.get(weight_key)
        if not isinstance(explicit, str) or not explicit.strip():
            return None
        try:
            op_layer = int(ir_op.get("layer", -1))
        except Exception:
            op_layer = -1
        candidate = explicit.replace("{L}", str(op_layer))
        return candidate if candidate in weight_index else None

    for ir_op in arranged_kernels:
        op = ir_op["op"]
        layer = ir_op["layer"]
        section = ir_op["section"]
        circuit_weight_binding = _circuit_op_weight_binding(template, section, op)

        # Use instance from PASS 1 (already computed with data flow)
        instance_idx = ir_op.get("instance", 0)

        # Get weight keys for this op - check repeated op mapping first
        explicit_refs = (
            ir_op.get("template_weight_refs")
            if isinstance(ir_op.get("template_weight_refs"), dict)
            else {}
        )
        if section == "branch":
            branch_weight_map = {
                "layernorm": ["branch_norm_gamma", "branch_norm_beta"],
                "branch_layernorm": ["branch_norm_gamma", "branch_norm_beta"],
                "branch_fc1": ["branch_fc1_w", "branch_fc1_b"],
                "branch_fc2": ["branch_fc2_w", "branch_fc2_b"],
            }
            weight_keys = list(branch_weight_map.get(op, []))
            if not weight_keys and explicit_refs:
                weight_keys = list(explicit_refs.keys())
        elif explicit_refs:
            weight_keys = list(explicit_refs.keys())
        elif circuit_weight_binding is not None:
            weight_keys = list(circuit_weight_binding["weights"])
        elif section == "body" and (op, instance_idx) in REPEATED_OP_WEIGHTS:
            weight_keys = REPEATED_OP_WEIGHTS[(op, instance_idx)]
        elif section == "header":
            weight_keys = _header_weight_keys(op)
        elif section == "footer":
            weight_keys = _footer_weight_keys(op)
        else:
            weight_keys = TEMPLATE_OP_WEIGHTS.get(op, [])

        ir_op["weights"] = {}

        for wkey in weight_keys:
            if section == "branch":
                weight_name = resolve_branch_weight_name(ir_op, str(wkey))
            elif explicit_refs:
                weight_name = resolve_explicit_weight_name(ir_op, str(wkey))
            else:
                weight_name = resolve_weight_name(str(wkey), section, int(layer))

            # Look up in manifest entries
            if weight_name and weight_name in weight_index:
                entry = weight_index[weight_name]
                ir_op["weights"][wkey] = {
                    "name": weight_name,
                    "offset": _entry_offset(entry),
                    "size": _entry_size(entry),
                    "dtype": entry.get("dtype", "unknown"),
                }
            else:
                # Weight not found - might be optional (biases)
                pass

        _require_circuit_op_weights(
            circuit_weight_binding,
            ir_op["weights"], section, op, int(layer),
        )

    # Count weights bound
    total_weights = sum(len(op["weights"]) for op in arranged_kernels)
    print(f"  ✓ Pass 2: Bound {total_weights} weights to {len(arranged_kernels)} ops")

    # ==========================================================================
    # POST-IR1 COMPLETENESS CHECK
    # Validate that no template ops were silently dropped.
    # This catches the class of bugs where a required kernel returns None
    # and the op is silently skipped (e.g., Gemma logits drop).
    # ==========================================================================
    _check_ir1_completeness(manifest, arranged_kernels)
    _validate_resolved_kernels_are_emitted(numerical_contract_plans, arranged_kernels)

    if (template.get("runtime_lengths") or template.get("runtime_views")
            or template.get("checked_native_entry") is True):
        if template.get("checked_native_entry") is True and "native_entry" not in template:
            raise RuntimeError("checked native entry requires circuit-declared native_entry")
        if "native_entry" in template:
            manifest["config"]["native_entry"] = copy.deepcopy(template["native_entry"])
        declared_producers = {
            spec.get("producer")
            for spec in template.get("runtime_lengths", {}).values()
            if isinstance(spec, dict)
        }
        tagged = [
            op for op in arranged_kernels
            if op.get("template_op_id") in declared_producers
            or op.get("produces_runtime_lengths")
            or op.get("consumes_runtime_lengths")
        ]
        normalized = normalize_runtime_extents(
            template,
            [{"op_id": str(op.get("template_op_id") or ""),
              "produces_runtime_lengths": op.get("produces_runtime_lengths", {}),
              "consumes_runtime_lengths": op.get("consumes_runtime_lengths", []),
              "runtime_scalar_bindings": op.get("runtime_scalar_bindings", {}),
              "returns_status": op.get("returns_status", False)}
             for op in tagged],
        )
        manifest["config"]["runtime_extent_contract"] = normalized
        for op in arranged_kernels:
            op["runtime_extent_contract"] = copy.deepcopy(normalized)

    _validate_attention_projection_shapes(arranged_kernels, manifest, mode)
    return arranged_kernels


_ATTENTION_PROJECTION_PORTS = {
    "q_proj": ("wq", "bq"),
    "k_proj": ("wk", "bk"),
    "v_proj": ("wv", "bv"),
    "qkv_packed_proj": ("attn_qkv", "bqkv"),
}


def _attention_projection_shape(op: Dict, config: Dict) -> Tuple[int, int]:
    layer = int(op.get("layer", -1))
    width, _ = compute_matmul_dims(op["op"], config)
    params = {}
    apply_layer_attention_dims(op["op"], params, layer, config)
    return params.get("_output_dim", width), int(config["embed_dim"])


def _validate_attention_projection_shapes(ops: List[Dict], manifest: Dict, mode: str = "decode") -> None:
    """Verify bound logical axes or record precisely which evidence bring-up lacks."""
    config = manifest.get("config", {})
    production = config.get("numerical_contract_mode") == "production"
    entries = {entry["name"]: entry for entry in manifest.get("entries", []) if "name" in entry}
    for op in ops:
        ports = _ATTENTION_PROJECTION_PORTS.get(op["op"])
        if not ports:
            continue
        op.pop("incomplete_projection_evidence", None)
        missing_dims = [key for key in ("head_dim", "embed_dim") if not config.get(key)]
        rows, cols = (None, config.get("embed_dim")) if missing_dims else _attention_projection_shape(op, config)
        weights = op.get("weights", {})
        for port, expected in zip(ports, ([rows, cols], [rows])):
            if port == ports[1] and port not in weights:
                continue  # This projection declares no bias.
            ref = weights.get(port)
            name = ref.get("name") if isinstance(ref, dict) else ref
            entry = entries.get(name, {})
            shape = entry.get("shape")
            wrong_shape = bool(shape) and (
                not isinstance(shape, list) or len(shape) != len(expected)
                or any(type(actual) is not int or actual <= 0 or (axis is not None and actual != axis)
                       for axis, actual in zip(expected, shape))
            )
            if not name:
                reason = "missing weight binding"
            elif name not in entries:
                reason = "bound tensor absent from manifest"
            elif not shape:
                reason = "missing logical tensor shape"
            elif wrong_shape:
                reason = "logical tensor axes disagree"
            elif missing_dims:
                reason = "missing circuit dimensions: " + ", ".join(missing_dims)
            else:
                continue
            error = BuildDiagnosticError(
                f"HARD ATTENTION GEOMETRY FAULT: layer={op.get('layer')} op={op['op']} "
                f"tensor={name} shape={shape} expected={expected} phase={mode} port={port}: {reason}",
                code="CKE-V8-ATTENTION-GEOMETRY", stage="weight_binding",
                summary=reason,
                location={"layer": op.get("layer"), "operation": op["op"], "phase": mode,
                          "tensor": name, "source_tensor": entry.get("source_name") or name, "port": port},
                expected={"shape": expected}, observed={"shape": shape},
                remediation="Check the source tensor mapping, logical axis order and per-layer head geometry.",
            )
            if production or wrong_shape:
                raise error
            op.setdefault("incomplete_projection_evidence", []).append(error.diagnostic)


def _check_ir1_completeness(manifest: Dict, ir1_ops: List[Dict]) -> None:
    """
    Verify that all expected template ops are present in IR1.

    This catches silent kernel drops where find_kernel() returns None
    but the error is not propagated.

    Handles:
    - op splitting (qkv_proj → q_proj + k_proj + v_proj)
    - metadata ops (tokenizer, weight_tying, lm_head - not in IR1)
    - optional ops (post_attention_norm, post_ffn_norm - only if weights exist)

    Raises:
        RuntimeError: If required ops are missing from IR1
    """
    template = manifest.get("template", {})
    if not template or "sequence" not in template:
        return  # Can't validate without template

    # Op groups for validation
    # Only include splits if both parts are real ops that can exist in IR1
    SPLIT_OPS = {
        "patch_embeddings": ["patchify", "patch_proj"],
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "q_gate_proj": ["q_gate_proj"],
        "recurrent_qkv_proj": ["recurrent_qkv_proj"],
        "recurrent_gate_proj": ["recurrent_gate_proj"],
        "recurrent_alpha_proj": ["recurrent_alpha_proj"],
        "recurrent_beta_proj": ["recurrent_beta_proj"],
        "recurrent_packed_proj": [
            "recurrent_qkv_proj",
            "recurrent_gate_proj",
            "recurrent_alpha_proj",
            "recurrent_beta_proj",
        ],
        # mlp_gate_up -> mlp_gate + mlp_up is not a real split pattern
        # mlp_gate_up produces gate+up tensor, geglu/silu_mul processes it
    }

    NON_KERNEL_OPS = {
        "bpe_tokenizer",
        "wordpiece_tokenizer",
        "tiktoken_tokenizer",
        "rwkv7_trie_tokenizer",
        "tokenizer",
        "weight_tying",
        "lm_head",
        "dense_embedding_lookup",  # Meta-kernel, expanded to embedding_forward
    }

    OPTIONAL_OPS = {
        "post_attention_norm",
        "post_ffn_norm",
    }

    # Validate every active block. Component circuits may condition whole
    # blocks on the artifact scope, so an inactive frontend must not make a
    # decoder-only artifact appear incomplete (and vice versa).
    config = manifest.get("config", {})
    template_ops: List[str] = []
    for block_name in template["sequence"]:
        block = template["block_types"].get(block_name, {})
        if not isinstance(block, dict) or not _template_item_is_active(block, config):
            continue
        template_ops.extend(
            _extract_template_ops(block.get("header", []), config=config)
        )
        template_ops.extend(
            _collect_body_ops_for_validation(block.get("body", {}), config)
        )
        template_ops.extend(
            producer
            for branch in _build_block_branch_plan(block, config)
            for producer in branch.get("producer_ops", [])
        )
        template_ops.extend(
            item["op"]
            for item in _normalize_block_footer_items(block, config)
        )

    # Determine which optional ops are present in manifest
    manifest_entries = {e.get("name", "") for e in manifest.get("entries", [])}

    def optional_present(op: str) -> bool:
        """Check if optional op should be present based on manifest weights."""
        if op == "post_attention_norm":
            return any("post_attention_norm" in n for n in manifest_entries)
        if op == "post_ffn_norm":
            # Handle both naming conventions (ln3 vs post_ffn_norm)
            return any(x in n for x in ["post_ffn_norm", "post_ffw_norm", "ln3"] for n in manifest_entries)
        return True

    # Collect actual ops from IR1 (use "op" field, not "kernel")
    actual_ops = {op.get("op", "") for op in ir1_ops}

    missing = []

    for op in template_ops:
        # Skip metadata ops - they don't generate IR1 kernels
        if op in NON_KERNEL_OPS:
            continue

        # Skip optional ops that aren't present in manifest
        if op in OPTIONAL_OPS and not optional_present(op):
            continue

        # Handle split ops: accept either fused or split versions
        if op in SPLIT_OPS:
            split_required = SPLIT_OPS[op]
            # Check if fused version exists
            if op in actual_ops:
                continue
            # Check if all split versions exist
            if all(x in actual_ops for x in split_required):
                continue
            # Neither fused nor split found - mark as missing
            missing.append(f"{op} (requires: {split_required})")
        else:
            # Regular op - must exist in IR1
            if op not in actual_ops:
                missing.append(op)

    if missing:
        raise RuntimeError(
            f"\n❌ HARD FAULT: Incomplete IR1 - {len(missing)} ops silently dropped\n"
            f"   Missing ops: {sorted(missing)}\n"
            f"   Template ops: {sorted(set(template_ops))}\n"
            f"   Actual IR1 ops: {sorted(actual_ops)}\n"
            f"   This indicates find_kernel() returned None for required ops.\n"
            f"   Fix: declare and register the exact required kernel operation.\n"
        )

    print(f"  ✓ IR1 completeness check passed ({len(template_ops)} expected, {len(ir1_ops)} generated)")
