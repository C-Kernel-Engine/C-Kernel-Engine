"""Configuration, circuit inputs, shared contracts and validation."""

import copy
import fnmatch
import importlib.util
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from jsonschema import Draft202012Validator
from strict_json_v8 import load_unique_json
from resolve_layout_chain_v8 import rank_layout_routes

from .kernel_maps import WEIGHT_PATTERNS
from .serving import generate_serving_adapter, serving_protocol


# Script directory
SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
PROJECT_ROOT = SCRIPT_DIR.parent  # version/v8
REPO_ROOT = PROJECT_ROOT.parent.parent  # repo root
V8_ROOT = REPO_ROOT / "version" / "v8"


# ANSI colors for output
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
CYAN = '\033[96m'
RESET = '\033[0m'


class BuildDiagnosticError(RuntimeError):
    """Build failure carrying stable, renderer-friendly repair context."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        stage: str,
        category: str = "implementation_defect",
        summary: str = "v8 build contract failed",
        remediation: str = "Repair the declared circuit/provider contract; do not disable validation.",
        location: Optional[Dict[str, Any]] = None,
        expected: Optional[Dict[str, Any]] = None,
        observed: Optional[Dict[str, Any]] = None,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ):
        super().__init__(message)
        self.diagnostic = {
            "code": code,
            "stage": stage,
            "category": category,
            "summary": summary,
            "detail": message,
            "remediation": remediation,
            "location": location or {},
            "expected": expected or {},
            "observed": observed or {},
            "candidates": candidates or [],
        }


def _kernel_map_by_id(registry: Dict[str, Any], kernel_id: str) -> Dict[str, Any]:
    matches = [
        kernel for kernel in registry.get("kernels", [])
        if isinstance(kernel, dict) and kernel.get("id") == kernel_id
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"HARD PHYSICAL CONTRACT FAULT: expected one kernel map for {kernel_id!r}, "
            f"found {len(matches)}."
        )
    return matches[0]


def _single_kernel_port_name(
    registry: Dict[str, Any], kernel_id: str, field: str
) -> Optional[str]:
    """Return a provider's sole named port without inferring operation semantics."""
    kernel = _kernel_map_by_id(registry, kernel_id)
    ports = kernel.get(field)
    if not isinstance(ports, list) or len(ports) != 1:
        return None
    name = ports[0].get("name") if isinstance(ports[0], dict) else None
    return str(name).strip() if name else None


_ATTENTION_INPUT_PORT_ALIASES = {
    "q": ("q", "query", "q_token"),
    "k": ("k", "key", "k_cache", "key_cache"),
    "v": ("v", "value", "v_cache", "value_cache"),
}


def _prefill_kv_owner_store_precedes_attention(
    layer: int,
    owner: int,
    store_kernel: str,
    local_store: Optional[Dict[str, Any]],
    preceding_ops: List[Dict[str, Any]],
) -> bool:
    if owner == layer:
        candidates = (local_store,) if local_store is not None else ()
    elif 0 <= owner < layer:
        candidates = preceding_ops
    else:
        return False
    return any(op.get("kernel") == store_kernel
               and op.get("layer") == owner
               and op.get("_cache_append") is True for op in candidates)


def _attention_input_port_name(
    registry: Dict[str, Any], kernel_id: str, semantic: str
) -> str:
    """Resolve a Q/K/V role from the selected attention provider interface."""
    aliases = _ATTENTION_INPUT_PORT_ALIASES.get(semantic)
    if aliases is None:
        raise RuntimeError(
            f"HARD PHYSICAL CONTRACT FAULT: unknown attention input role {semantic!r}."
        )
    provider = _kernel_map_by_id(registry, kernel_id)
    inputs = provider.get("inputs")
    runtime_buffers = provider.get("runtime_buffers")
    has_declared_ports = isinstance(inputs, list) or isinstance(runtime_buffers, list)
    if not has_declared_ports and not provider.get("physical_contract_version"):
        # Legacy numerical providers may predate explicit physical ports. Keep
        # their established semantic name; the route resolver will decline to
        # manage the edge. Physical providers must always declare their ports.
        return semantic
    ports = [
        *(inputs if isinstance(inputs, list) else []),
        *(runtime_buffers if isinstance(runtime_buffers, list) else []),
    ]
    names = {
        str(port.get("name", "")).strip()
        for port in ports
        if isinstance(port, dict)
    }
    matches = [alias for alias in aliases if alias in names]
    if provider.get("prefill_history_scope") == "prior_cache" and semantic in {"k", "v"}:
        current = "k" if semantic == "k" else "v"
        prior = "k_cache" if semantic == "k" else "v_cache"
        ports_by_name = {
            str(port.get("name", "")): port for port in ports
            if isinstance(port, dict)
        }
        prior_port = ports_by_name.get(prior, {})
        prior_bindings = [
            param for param in (provider.get("call_abi") or {}).get("params", [])
            if f"input:{prior}" in param.get("ports", [])
        ]
        expected_source = "runtime:kv_cache_k_layer" if semantic == "k" else "runtime:kv_cache_v_layer"
        in_place = provider.get("prior_cache_binding")
        if in_place is not None:
            cache_bindings = {
                "fp16": ("kv_cache_store_batch_f16", "_f16"),
                "bf16": ("kv_cache_store_batch_bf16", "_u16"),
            }
            cache_dtype = str(prior_port.get("dtype", ""))
            store_kernel, source_suffix = cache_bindings.get(cache_dtype, (None, ""))
            if (store_kernel is None
                    or in_place != {"mode": "in_place_store_before_attention",
                                    "store_kernel": store_kernel}
                    or set(matches) != {prior}
                    or prior_port.get("storage_class") != "state"
                    or prior_port.get("access") != "read"
                    or len(prior_bindings) != 1
                    or prior_bindings[0].get("source") != expected_source + source_suffix):
                raise RuntimeError(
                    f"HARD PHYSICAL CONTRACT FAULT: prior-cache attention provider {kernel_id!r} "
                    f"has no proven in-place {cache_dtype.upper() or 'typed'} cache binding.")
            return prior
        if (set(matches) != {current, prior}
                or prior_port.get("storage_class") != "state"
                or prior_port.get("access") != "read"
                or len(prior_bindings) != 1
                or prior_bindings[0].get("source") != expected_source):
            raise RuntimeError(
                f"HARD PHYSICAL CONTRACT FAULT: prior-cache attention provider {kernel_id!r} "
                f"requires current {current!r} and read-only state {prior!r} "
                f"bound to {expected_source!r}."
            )
        return current
    if len(matches) != 1:
        raise RuntimeError(
            f"HARD PHYSICAL CONTRACT FAULT: attention provider {kernel_id!r} "
            f"must declare exactly one {semantic.upper()} input port from {aliases!r}; "
            f"found {matches!r}."
        )
    return matches[0]


def _resolve_layout_edge(
    registry: Dict[str, Any],
    *,
    producer_kernel: str,
    producer_port: str,
    consumer_kernel: str,
    consumer_port: str,
) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
    """Resolve a physical producer route without changing numerical ownership."""
    producer = _kernel_map_by_id(registry, producer_kernel)
    consumer = _kernel_map_by_id(registry, consumer_kernel)
    if not consumer.get("physical_contract_version"):
        return False, None, None
    producer_selection = producer.get("selection")
    producer_group = (
        str(producer_selection.get("equivalence_group", ""))
        if isinstance(producer_selection, dict)
        else ""
    )
    producers = []
    for candidate in registry.get("kernels", []):
        if not isinstance(candidate, dict) or not candidate.get("physical_contract_version"):
            continue
        selection = candidate.get("selection")
        if not isinstance(selection, dict):
            continue
        if selection.get("status") != "production" or "prefill" not in selection.get("phases", []):
            continue
        if candidate.get("id") == producer_kernel:
            producers.append(candidate)
            continue
        if (
            producer_group
            and candidate.get("physical_alias_of") == producer_kernel
            and selection.get("equivalence_group") == producer_group
            and candidate.get("op") == producer.get("op")
        ):
            producers.append(candidate)
    if not producers:
        return False, None, None
    converters = [
        kernel for kernel in registry.get("kernels", [])
        if isinstance(kernel, dict) and isinstance(kernel.get("layout_conversion"), dict)
    ]
    route = rank_layout_routes(
        producers,
        producer_port=producer_port,
        consumers=[consumer],
        consumer_port=consumer_port,
        converters=converters,
    )[0]
    selected = _kernel_map_by_id(registry, route.producer.provider_id)
    if selected.get("id") != producer.get("id"):
        def _execution_abi(provider: Dict[str, Any]) -> List[Dict[str, Any]]:
            return [
                {key: value for key, value in param.items() if key != "ports"}
                for param in (provider.get("call_abi") or {}).get("params", [])
                if isinstance(param, dict)
            ]

        numerical_abi = _execution_abi(producer)
        physical_abi = _execution_abi(selected)
        if numerical_abi != physical_abi:
            raise RuntimeError(
                f"HARD PHYSICAL CONTRACT FAULT: provider {selected.get('id')!r} "
                f"does not preserve the call ABI of numerical provider {producer_kernel!r}."
            )
    impl = selected.get("impl") if isinstance(selected.get("impl"), dict) else {}
    physical_execution = {
        "provider_id": route.producer.provider_id,
        "numerical_kernel_id": producer_kernel,
        "function": str(impl.get("function", "") or ""),
        "output_layout": route.producer.layout,
        "consumer_layout": route.consumer.layout,
        "converter_id": route.converter_id,
        "selection_priority": route.producer.priority,
    }
    physical_variants = selected.get("physical_variants")
    if physical_variants is not None and not isinstance(physical_variants, dict):
        raise RuntimeError(
            f"HARD PHYSICAL CONTRACT FAULT: provider {selected.get('id')!r} "
            "physical_variants must be an object."
        )
    if isinstance(physical_variants, dict):
        unknown_variants = set(physical_variants) - {"mixed_visual_chunk_function"}
        if unknown_variants:
            raise RuntimeError(
                f"HARD PHYSICAL CONTRACT FAULT: provider {selected.get('id')!r} "
                f"declares unknown physical variants {sorted(unknown_variants)}."
            )
        mixed_function = str(
            physical_variants.get("mixed_visual_chunk_function", "") or ""
        )
        if mixed_function:
            physical_execution["mixed_visual_chunk_function"] = mixed_function
    if not physical_execution["function"]:
        raise RuntimeError(
            f"physical provider {route.producer.provider_id!r} has no impl.function"
        )
    return True, route.converter_id, physical_execution


def _load_numerical_contract_resolver():
    path = SCRIPT_DIR / "resolve_attention_contracts_v8.py"
    spec = importlib.util.spec_from_file_location("resolve_attention_contracts_v8", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load numerical contract resolver: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_execution_contract_resolver():
    path = SCRIPT_DIR / "resolve_numerical_execution_contracts_v8.py"
    spec = importlib.util.spec_from_file_location("resolve_numerical_execution_contracts_v8", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load execution contract resolver: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config_value(config: Dict[str, Any], dotted_key: str) -> Tuple[bool, Any]:
    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _contract_selector_matches(selector: Any, config: Dict[str, Any], operation: str) -> bool:
    if selector is None:
        return True
    if not isinstance(selector, dict) or not selector:
        raise RuntimeError(
            f"Numerical contract {operation!r} has an invalid selector. "
            "Declare selector.config_equals and/or selector.config_not_equals."
        )
    supported = {"config_equals", "config_not_equals"}
    unknown = set(selector) - supported
    if unknown:
        raise RuntimeError(
            f"Numerical contract {operation!r} selector has unsupported keys: "
            f"{sorted(unknown)}"
        )
    predicates = 0
    for key, expected in (selector.get("config_equals") or {}).items():
        predicates += 1
        found, current = _config_value(config, str(key))
        if not found or current != expected:
            return False
    for key, rejected in (selector.get("config_not_equals") or {}).items():
        predicates += 1
        found, current = _config_value(config, str(key))
        if found and current == rejected:
            return False
    if predicates == 0:
        raise RuntimeError(
            f"Numerical contract {operation!r} has an invalid selector. "
            "Declare at least one configuration predicate."
        )
    return True


def _manifest_contract_config(manifest: Dict[str, Any]) -> Dict[str, Any]:
    config = dict(manifest.get("config") or {})
    dtypes: Dict[str, set] = {}
    summary = manifest.get("quant_summary") or {}
    if not isinstance(summary, dict):
        raise RuntimeError("quant_summary must be an object")

    def normalized_dtype(value: Any) -> str:
        dtype = str(value or "").lower()
        return {"f16": "fp16", "f32": "fp32"}.get(dtype, dtype)

    def verify_summary_dtype(name, dtype, layer, slot):
        layer_key = f"layer.{layer}"
        weights = summary.get(layer_key)
        if isinstance(weights, dict) and slot in weights:
            declared = normalized_dtype(weights[slot])
            if dtype != declared:
                raise RuntimeError(
                    f"Conflicting weight dtype for {name}: entry={dtype} "
                    f"quant_summary.{layer_key}.{slot}={declared}"
                )

    vision_weight_aliases = {
        "attn_qkv": "attn_qkv", "attn_out": "wo",
        "ffn_up": "w3", "ffn_down": "w2",
    }
    for entry in manifest.get("entries", []):
        name = str(entry.get("name", ""))
        parts = name.split(".", 2)
        if len(parts) == 3 and parts[0] == "layer" and parts[1].isdigit():
            dtypes.setdefault(parts[2], set()).add(normalized_dtype(entry.get("dtype")))
        vision_match = re.fullmatch(r"v\.blk\.(\d+)\.(attn_qkv|attn_out|ffn_up|ffn_down)\.weight", name)
        if vision_match:
            verify_summary_dtype(name, normalized_dtype(entry.get("dtype")),
                                 vision_match.group(1), vision_weight_aliases[vision_match.group(2)])
    for layer, weights in summary.items():
        if not isinstance(layer, str) or not re.fullmatch(r"layer\.\d+", layer) or not isinstance(weights, dict):
            continue
        for name, dtype in weights.items():
            dtypes.setdefault(str(name), set()).add(normalized_dtype(dtype))
    # Resolve physical aliases for the canonical slots used by storage selectors.
    # Read every layer even when a partial quant summary is also present.
    circuit = manifest.get("template") or {}
    slots = {
        key.split(".", 1)[1]
        for request in (circuit.get("required_numerical_contracts") or {}).values()
        for predicates in (request.get("selector") or {}).values()
        for key in predicates if key.startswith("layer_weight_dtypes.")
    }
    for slot in slots:
        # Header and footer weights can have a global storage declaration.
        global_dtype = normalized_dtype(summary[slot]) if isinstance(summary.get(slot), str) else None
        if global_dtype:
            dtypes.setdefault(slot, set()).add(global_dtype)
        patterns = dict.fromkeys([f"layer.{{L}}.{slot}", *WEIGHT_PATTERNS.get(slot, ())])
        for pattern in patterns:
            match_name = re.compile(re.escape(pattern).replace(r"\{L\}", r"([0-9]+)")).fullmatch
            for entry in manifest.get("entries", []):
                name = str(entry.get("name", ""))
                match = match_name(name)
                if match:
                    dtype = normalized_dtype(entry.get("dtype"))
                    if match.groups():
                        verify_summary_dtype(name, dtype, match.group(1), slot)
                    elif global_dtype and dtype != global_dtype:
                        raise RuntimeError(
                            f"Conflicting weight dtype for {name}: entry={dtype} "
                            f"quant_summary.{slot}={global_dtype}"
                        )
                    dtypes.setdefault(slot, set()).add(dtype)
    # Only uniform, manifest-proven storage types can select a global contract.
    config["layer_weight_dtypes"] = {
        key: next(iter(values)) for key, values in dtypes.items()
        if len(values) == 1 and "" not in values
    }
    return config


def _resolve_manifest_numerical_contracts(
    manifest: Dict[str, Any],
    mode: str,
) -> List[Dict[str, Any]]:
    circuit = manifest.get("template") if isinstance(manifest.get("template"), dict) else {}
    required = circuit.get("required_contracts")
    if not isinstance(required, dict) or not required:
        return []

    resolver = _load_numerical_contract_resolver()
    contracts = resolver.load_json(resolver.DEFAULT_CONTRACTS)
    kernels = resolver.load_kernel_capabilities()
    circuit_name = str(circuit.get("name", "")).strip()
    source_path = V8_ROOT / "circuits" / f"{circuit_name}.json" if circuit_name else None
    plans: List[Dict[str, Any]] = []
    config = _manifest_contract_config(manifest)
    for operation, operation_doc in required.items():
        selector = operation_doc.get("selector") if isinstance(operation_doc, dict) else None
        if not _contract_selector_matches(selector, config, str(operation)):
            continue
        phases = operation_doc.get("phases") if isinstance(operation_doc, dict) else None
        if not isinstance(phases, dict) or mode not in phases:
            continue
        try:
            plan = resolver.resolve_contract(
                circuit,
                contracts,
                kernels,
                operation=str(operation),
                phase=mode,
                mode=str((manifest.get("config") or {}).get("numerical_contract_mode", "bringup")),
                source_circuit_path=source_path if source_path and source_path.is_file() else None,
            )
        except resolver.ContractError as exc:
            raise RuntimeError(
                f"Numerical contract resolution failed for {circuit_name or '<embedded>'} "
                f"{operation}.{mode}: {exc}"
            ) from exc
        plans.append(plan)
    return plans


def _expand_numerical_operations(circuit: Dict[str, Any], config=None) -> Dict[str, Any]:
    """Expand shared operation declarations before selection, independently of provider IDs."""
    from .reduction_preflight import operation_sites

    shared = load_unique_json(V8_ROOT / "circuits/shared/numerical_operations.json")
    required = dict(circuit.get("required_numerical_contracts") or {})
    for _, _, node in operation_sites(circuit, config):
        op = node["op"]
        if op in shared:
            if op in required and required[op] != shared[op]:
                raise RuntimeError(f"HARD CONTRACT FAULT: conflicting shared declaration for {op}")
            required[op] = shared[op]
    # A checked operation may have several incompatible ABIs. Only an exact
    # operation/provider pair can name a shared contract. Never fill in an
    # inactive phase or selector of a circuit-owned declaration.
    pinned = load_unique_json(V8_ROOT / "circuits/shared/checked_graph.json")
    storage = load_unique_json(V8_ROOT / "circuits/shared/storage_reductions.json")
    groups = dict(circuit.get("storage_reductions", {}))
    declared = {op for rule in required.values() for op in rule["template_ops"]}
    for _, _, node in operation_sites(circuit, config):
        op, kernel = node["op"], node.get("kernel")
        if not isinstance(kernel, str) or op in declared:
            continue
        rule = pinned.get(op, {}).get(kernel)
        if not rule and op in storage["pinned_operations"]:
            groups[op] = [op]
        if rule:
            if op in required and required[op] != rule:
                raise RuntimeError(f"HARD CONTRACT FAULT: conflicting checked providers for {op}")
            required[op] = rule
    expanded = {**circuit, "required_numerical_contracts": required}
    if groups:
        expanded["storage_reductions"] = groups
    return expanded


def _resolve_manifest_execution_contracts(
    manifest: Dict[str, Any],
    mode: str,
) -> List[Dict[str, Any]]:
    circuit = manifest.get("template") if isinstance(manifest.get("template"), dict) else {}
    circuit = _expand_numerical_operations(circuit, manifest.get("config"))
    required = circuit.get("required_numerical_contracts")
    requirements = (circuit.get("contract") or {}).get("provider_numerical_requirements", {})
    if not isinstance(requirements, dict):
        raise RuntimeError("HARD PROVIDER NUMERICAL FAULT: circuit requirements must be an object")
    if not isinstance(required, dict) or not required:
        unbound = sorted(op for op, alternatives in requirements.items() if isinstance(alternatives, list))
        if unbound:
            raise RuntimeError(
                f"HARD PROVIDER NUMERICAL FAULT: {mode} has no storage-selected contracts "
                f"for {unbound}; declare required_numerical_contracts."
            )
        return []

    resolver = _load_execution_contract_resolver()
    contracts = resolver.load_json(resolver.DEFAULT_CONTRACTS)
    kernels = resolver.load_kernel_capabilities(contracts=contracts)
    circuit_name = str(circuit.get("name", "")).strip()
    source_path = V8_ROOT / "circuits" / f"{circuit_name}.json" if circuit_name else None
    resolution_mode = str((manifest.get("config") or {}).get("numerical_contract_mode", "bringup"))
    plans: List[Dict[str, Any]] = []
    config = _manifest_contract_config(manifest)
    failures = []
    for operation, operation_doc in required.items():
        selector = operation_doc.get("selector") if isinstance(operation_doc, dict) else None
        if not _contract_selector_matches(selector, config, str(operation)):
            continue
        phases = operation_doc.get("phases") if isinstance(operation_doc, dict) else None
        if not isinstance(phases, dict) or mode not in phases:
            continue
        try:
            plan = resolver.resolve_contract(
                circuit,
                contracts,
                kernels,
                operation=str(operation),
                phase=mode,
                mode=resolution_mode,
                source_circuit_path=source_path if source_path and source_path.is_file() else None,
            )
        except resolver.ContractError as exc:
            failures.append(f"{operation}.{mode}: {exc}")
            continue
        plans.append(plan)
    if failures:
        raise RuntimeError(
            f"Numerical execution contract resolution failed for {circuit_name or '<embedded>'} "
            + "\n".join(failures)
        )
    for op, alternatives in requirements.items():
        if isinstance(alternatives, list):
            matches = [plan for plan in plans if op in plan["template_ops"]]
            if len(matches) != 1:
                raise RuntimeError(
                    f"HARD PROVIDER NUMERICAL FAULT: {op}.{mode} requires exactly one "
                    f"storage-selected contract, matched {len(matches)}; "
                    f"resolved weight dtypes={config.get('layer_weight_dtypes', {})}"
                )
    return plans


def _load_kernel_execution_capabilities() -> Dict[str, Dict[str, Any]]:
    resolver = _load_numerical_contract_resolver()
    document = resolver.load_kernel_execution_capabilities()
    kernels = document.get("kernels")
    if not isinstance(kernels, dict):
        raise RuntimeError("HARD CONTRACT FAULT: kernel execution capability registry is malformed.")
    return kernels


def _graph_ir_execution_metadata(capability: Dict[str, Any]) -> Dict[str, Any]:
    metadata = {
        "schema": "cke.graph_ir_execution_contract",
        "schema_version": 1,
        "kernel_id": capability["id"],
        "op": capability["op"],
        "implementation": copy.deepcopy(capability["implementation"]),
    }
    for key in ("numerical_contract", "reference", "production"):
        if capability.get(key) is not None:
            metadata[key] = copy.deepcopy(capability[key])
    selection = capability.get("selection")
    if (
        isinstance(selection, dict)
        and str(selection.get("status", "") or "").strip()
        and not isinstance(selection.get("priority"), bool)
        and isinstance(selection.get("priority"), int)
        and str(selection.get("equivalence_group", "") or "").strip()
        and isinstance(selection.get("phases"), list)
    ):
        metadata["provider_selection"] = {
            "status": str(selection["status"]),
            "priority": selection["priority"],
            "equivalence_group": str(selection["equivalence_group"]),
            "phases": list(selection["phases"]),
        }
    else:
        # Disclosed null: legacy providers carry no selection block and the
        # resolver must never infer or fabricate one.
        metadata["provider_selection"] = None
    return metadata


def _validate_selected_provider_contract(
    arranged: Dict[str, Any], provider: Dict[str, Any],
    config: Dict[str, Any], required_numerics: Dict[str, Any],
) -> None:
    op = str(arranged.get("op", ""))
    kernel_id = str(arranged.get("kernel", ""))
    required = required_numerics.get(op)
    declared = provider.get("numerical_contract")
    if isinstance(declared, dict) and declared.get("circuit_binding_required") is True and required is None:
        raise RuntimeError(
            f"HARD PROVIDER NUMERICAL FAULT: {op} selected {kernel_id} "
            "but the circuit omits its required provider numerical contract."
        )
    if required is not None:
        # A circuit entry may declare one accepted contract id or an explicit
        # list of alternatives when storage dtype selects between certified
        # providers (for example FP32- vs BF16-weight channelmix). The value is
        # a closed allow-list, never a wildcard.
        if isinstance(required, str):
            allowed = [required] if required else []
        elif isinstance(required, list):
            allowed = list(required)
        else:
            allowed = []
        actual = declared.get("id") if isinstance(declared, dict) else None
        if (
            not allowed
            or not all(isinstance(item, str) and item for item in allowed)
            or actual not in allowed
        ):
            raise RuntimeError(
                f"HARD PROVIDER NUMERICAL FAULT: {op} selected {kernel_id} "
                f"with contract {actual!r}, requires {allowed!r}."
            )
        arranged["resolved_provider_numerical_contract"] = copy.deepcopy(declared)

    constraints = provider.get("constraints", {})
    if not isinstance(constraints, dict):
        raise RuntimeError(f"HARD PROVIDER DIMENSION FAULT: {kernel_id} has invalid constraints")
    bounds = constraints.get("dimensions")
    if bounds is None:
        return
    if not isinstance(bounds, dict):
        raise RuntimeError(f"HARD PROVIDER DIMENSION FAULT: {kernel_id} has invalid dimension bounds")
    for dimension, limits in bounds.items():
        value = config.get(dimension)
        minimum = limits.get("min") if isinstance(limits, dict) else None
        maximum = limits.get("max") if isinstance(limits, dict) else None
        if (not isinstance(dimension, str) or not dimension
                or type(minimum) is not int or type(maximum) is not int
                or minimum < 0 or maximum < minimum
                or type(value) is not int or not minimum <= value <= maximum):
            raise RuntimeError(
                f"HARD PROVIDER DIMENSION FAULT: {op} selected {kernel_id}, "
                f"{dimension}={value!r} outside [{minimum}, {maximum}]."
            )


def _validate_resolved_kernels_are_emitted(
    plans: List[Dict[str, Any]],
    arranged_kernels: List[Dict[str, Any]],
) -> None:
    for plan in plans:
        selected = str((plan.get("kernel") or {}).get("id", ""))
        template_ops = {str(item) for item in plan.get("template_ops", [])}
        governed = [item for item in arranged_kernels if str(item.get("op", "")) in template_ops]
        if not governed:
            raise RuntimeError(
                f"HARD CONTRACT FAULT: resolved operation {plan.get('operation')}.{plan.get('phase')} "
                f"governs {sorted(template_ops)}, but GraphIR emitted none of those operations. "
                "Fix the circuit operation binding; do not bypass contract validation."
            )
        for item in governed:
            emitted = str(item.get("kernel", ""))
            resolved = item.get("resolved_contract") if isinstance(item.get("resolved_contract"), dict) else {}
            if emitted != selected or resolved.get("kernel_id") != selected:
                raise RuntimeError(
                    f"HARD CONTRACT FAULT: GraphIR operation {item.get('op')} selected {emitted!r}, "
                    f"but authoritative resolution requires {selected!r} for "
                    f"{plan.get('operation')}.{plan.get('phase')}. Fix the circuit or kernel map; "
                    "do not add a fallback or validation bypass."
                )


def _index_numerical_contract_plans(
    plans: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    indexed: Dict[str, Dict[str, Any]] = {}
    for plan in plans:
        for template_op in plan.get("template_ops", []):
            op = str(template_op).strip()
            if not op:
                continue
            existing = indexed.get(op)
            if existing is not None:
                raise RuntimeError(
                    f"HARD CONTRACT FAULT: template op {op!r} is governed by both "
                    f"{existing.get('operation')!r} and {plan.get('operation')!r}. "
                    "Make circuit contract bindings unique; do not rely on declaration order."
                )
            indexed[op] = plan
    return indexed


def _graph_ir_contract_metadata(plan: Dict[str, Any]) -> Dict[str, Any]:
    contract = plan.get("contract") if isinstance(plan.get("contract"), dict) else plan["reduction"]
    metadata = {
        "schema": "cke.graph_ir_numerical_contract",
        "schema_version": 1,
        "operation": plan["operation"],
        "phase": plan["phase"],
        "required_contract_id": plan["requirements"].get("contract_id"),
        "resolved_contract_id": contract["id"],
        "contract_id": contract["id"],
        "kernel_id": plan["kernel"]["id"],
        "function": plan["kernel"]["function"],
        "selector": plan["kernel"].get("selector"),
        "implementation": copy.deepcopy(plan["implementation"]),
    }
    if isinstance(contract.get("semantics"), dict):
        metadata["semantics"] = copy.deepcopy(contract["semantics"])
    if plan.get("operation_interface"):
        metadata["operation_interface"] = str(plan["operation_interface"])
        metadata["interface_call_abi"] = str(
            plan["kernel"].get("interface_call_abi", "")
        )
    if isinstance(plan.get("checkpoint"), dict):
        metadata["checkpoint"] = copy.deepcopy(plan["checkpoint"])
    return metadata


def _is_vision_mrope_operation(operation: Dict[str, Any]) -> bool:
    """Classify vision M-RoPE from circuit/contract semantics, never kernel names."""
    resolved = operation.get("resolved_contract")
    semantics = resolved.get("semantics") if isinstance(resolved, dict) else None
    position = semantics.get("position_transform") if isinstance(semantics, dict) else None
    if isinstance(semantics, dict):
        return bool(
            semantics.get("operator_family") == "vision_mrope"
            and isinstance(position, dict)
            and position.get("pairing") == "multi_section"
            and int(position.get("position_rank", 0) or 0) == 4
        )

    op_type = str(operation.get("op", ""))
    if op_type == "mrope_qk":
        return True
    if op_type != "rope_qk":
        return False

    params = operation.get("params") if isinstance(operation.get("params"), dict) else {}
    return str(params.get("rope_mode", "")).strip().lower() == "vision"


def _is_text_mrope_operation(operation: Dict[str, Any]) -> bool:
    """Classify text M-RoPE from resolved contract semantics."""
    resolved = operation.get("resolved_contract")
    semantics = resolved.get("semantics") if isinstance(resolved, dict) else None
    position = semantics.get("position_transform") if isinstance(semantics, dict) else None
    if isinstance(semantics, dict):
        return bool(
            semantics.get("operator_family") == "text_mrope"
            and isinstance(position, dict)
            and position.get("pairing") == "multi_section"
        )

    interface_validation = (
        operation.get("interface_validation")
        if isinstance(operation.get("interface_validation"), dict)
        else {}
    )
    operation_interface = str(
        interface_validation.get("operation_interface", "") or ""
    ).strip()
    if operation_interface.startswith("mrope.text_"):
        return True

    if str(operation.get("op", "")) != "rope_qk":
        return False
    params = operation.get("params") if isinstance(operation.get("params"), dict) else {}
    return str(params.get("rope_mode", "")).strip().lower() == "text_mrope"


def _entry_offset(entry: Dict[str, Any]) -> int:
    """Read manifest offset, accepting both file_offset (v7) and offset (tiny train init)."""
    try:
        return int(entry.get("file_offset", entry.get("offset", 0)) or 0)
    except Exception:
        return 0


def _entry_size(entry: Dict[str, Any]) -> int:
    try:
        return int(entry.get("size", entry.get("size_bytes", 0)) or 0)
    except Exception:
        return 0


def _c_string_literal(text: str) -> str:
    return json.dumps(str(text))


def _collect_chat_marker_strings(chat_contract: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(chat_contract, dict):
        return []

    out: List[str] = []
    seen: set[str] = set()

    for field in ("template_markers", "token_stop_markers", "stop_text_markers"):
        values = chat_contract.get(field)
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, str):
                continue
            text = value.strip()
            if not text or text in seen:
                continue
            seen.add(text)
            out.append(text)
    return out


def _generate_chat_contract_c_api(
    chat_contract: Optional[Dict[str, Any]],
    special_tokens: Optional[Dict[str, Any]] = None,
) -> str:
    """Emit the native text formatters from declarative circuit metadata."""
    if not isinstance(chat_contract, dict):
        return ""

    turn_prefix = str(chat_contract.get("turn_prefix") or "")
    turn_suffix = str(chat_contract.get("turn_suffix") or "")
    conversation_prefix = str(chat_contract.get("conversation_prefix") or "")
    assistant_prefix = str(chat_contract.get("assistant_generation_prefix") or "")
    if not turn_prefix or not assistant_prefix:
        return ""

    role_labels = chat_contract.get("role_labels")
    if not isinstance(role_labels, dict):
        role_labels = {}
    system_label = str(role_labels.get("system") or "system")
    user_label = str(role_labels.get("user") or "user")
    system_prefix = turn_prefix.replace("{role}", system_label)
    user_prefix = turn_prefix.replace("{role}", user_label)
    turn_prefix_by_role = chat_contract.get("turn_prefix_by_role")
    if isinstance(turn_prefix_by_role, dict):
        system_prefix = str(turn_prefix_by_role.get("system", system_prefix)).replace(
            "{role}", system_label
        )
        user_prefix = str(turn_prefix_by_role.get("user", user_prefix)).replace(
            "{role}", user_label
        )
    turn_suffix_by_role = chat_contract.get("turn_suffix_by_role")
    system_suffix = turn_suffix
    user_suffix = turn_suffix
    if isinstance(turn_suffix_by_role, dict):
        system_suffix = str(turn_suffix_by_role.get("system", system_suffix))
        user_suffix = str(turn_suffix_by_role.get("user", user_suffix))

    thinking_default = str(chat_contract.get("thinking_mode_default") or "").strip()
    tool_protocol = serving_protocol(chat_contract)
    conversation_by_mode = chat_contract.get("conversation_prefix_by_thinking_mode")
    if thinking_default and isinstance(conversation_by_mode, dict):
        override = conversation_by_mode.get(thinking_default)
        if isinstance(override, str):
            conversation_prefix = override
    assistant_by_mode = chat_contract.get("assistant_generation_prefix_by_thinking_mode")
    if thinking_default and isinstance(assistant_by_mode, dict):
        override = assistant_by_mode.get(thinking_default)
        if isinstance(override, str):
            assistant_prefix = override

    last_user_prefix = str(chat_contract.get("last_user_prefix") or "")
    last_user_by_mode = chat_contract.get("last_user_prefix_by_thinking_mode")
    if thinking_default and isinstance(last_user_by_mode, dict):
        override = last_user_by_mode.get(thinking_default)
        if isinstance(override, str):
            last_user_prefix = override

    system_mode = str(chat_contract.get("system_prompt_mode") or "disabled").strip().lower()
    if system_mode not in {"disabled", "dedicated_turn", "prepend_first_user"}:
        raise ValueError(f"unsupported chat_contract.system_prompt_mode: {system_mode}")
    system_separator = str(chat_contract.get("system_prompt_separator") or "\n\n")
    default_system = str(chat_contract.get("default_system_prompt") or "")
    system_content_prefix = ""
    system_prefix_by_mode = chat_contract.get("system_prompt_prefix_by_thinking_mode")
    if thinking_default and isinstance(system_prefix_by_mode, dict):
        override = system_prefix_by_mode.get(thinking_default)
        if isinstance(override, str):
            system_content_prefix = override
    inject_default_system = bool(chat_contract.get("inject_default_system_prompt"))
    render_empty_system_turn = bool(chat_contract.get("render_empty_system_turn"))
    bos_prefix = str(chat_contract.get("force_bos_text_if_tokenizer_add_bos_false") or "")
    if bool((special_tokens or {}).get("add_bos_token", False)):
        bos_prefix = ""

    # Only expose historical turns when the contract defines their delimiters.
    history_prefix = str((turn_prefix_by_role or {}).get("assistant", turn_prefix)
                         if isinstance(turn_prefix_by_role, dict) else turn_prefix)
    history_suffix = str((turn_suffix_by_role or {}).get("assistant", turn_suffix)
                         if isinstance(turn_suffix_by_role, dict) else turn_suffix)
    history_enabled = bool(history_prefix and history_suffix and (
        "{role}" in history_prefix or isinstance(turn_prefix_by_role, dict)
        and "assistant" in turn_prefix_by_role))
    history_prefix = history_prefix.replace("{role}", str(role_labels.get("assistant") or "assistant"))

    # Only restore an explicitly declared, active generation preamble.
    lead = str(chat_contract.get("assistant_history_preamble") or "")
    if not history_enabled or assistant_prefix != history_prefix + lead:
        lead = ""

    def lit(value: str) -> str:
        return _c_string_literal(value)

    system_date = ""
    date_header = ""
    if chat_contract.get("system_date_format"):
        if chat_contract["system_date_format"] not in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d"):
            raise ValueError("unsupported system date format")
        if thinking_default not in ("", "suppressed"):
            raise ValueError("dated chat contract requires its declared suppressed mode")
        date_header = "#include <time.h>"
        system_date = f"""
        time_t now = time(NULL);
        struct tm local;
        char date[64];
        if (now == (time_t)-1 || !localtime_r(&now, &local) ||
            !strftime(date, sizeof date, {lit(chat_contract["system_date_format"])}, &local)) return -1;
        position = ck_model_chat_append(output, output_capacity, position, date);
        position = ck_model_chat_append(output, output_capacity, position, {lit(chat_contract.get("system_after_date", ""))});"""
    unsupported = chat_contract.get("unsupported_system_markers", [])
    if not isinstance(unsupported, list) or any(not isinstance(m, str) or not m for m in unsupported):
        raise ValueError("invalid unsupported system markers")
    system_guard = "\n    ".join(
        f"if (strstr(system_value, {lit(marker)})) return -1;" for marker in unsupported)
    trim_history = "while (*user_value == 10) ++user_value;" if chat_contract.get("assistant_strip_leading_newlines") else ""

    markers = [last_user_prefix, *(chat_contract.get("last_user_prefix_suppression_markers") or [])]
    guard = " && ".join(
        f"!ck_model_chat_contains(user_value, {lit(marker)})"
        for marker in markers if isinstance(marker, str) and marker.strip()
    ) if last_user_prefix else ""
    user_guard = f"if ({guard}) " if guard else ""
    marker_helper = """
static int ck_model_chat_contains(const char *text, const char *marker) {
    for (; *text; ++text) {
        size_t i = 0;
        while (marker[i] && text[i]) {
            unsigned char a = text[i], b = marker[i];
            if (a >= 'A' && a <= 'Z') a += 'a' - 'A';
            if (b >= 'A' && b <= 'Z') b += 'a' - 'A';
            if (a != b) break;
            ++i;
        }
        if (!marker[i]) return 1;
    }
    return 0;
}
""" if guard else ""

    return f"""
{date_header}
{marker_helper}
/* Chat formatting is generated from the circuit chat_contract. The host must
 * not infer prompt syntax from the model name. */
static int ck_model_chat_append(char *output, int capacity, int position, const char *text) {{
    const int length = text ? (int)strlen(text) : 0;
    if (output && capacity > 0 && position < capacity) {{
        int writable = capacity - position - 1;
        if (writable < 0) writable = 0;
        const int copied = length < writable ? length : writable;
        if (copied > 0) memcpy(output + position, text, (size_t)copied);
        output[position + copied] = '\\0';
    }}
    return position + length;
}}

CK_EXPORT const char *ck_model_tool_protocol(void) {{
    return {lit(tool_protocol)};
}}

CK_EXPORT int ck_model_has_chat_template(void) {{
    return 1;
}}

/* Return the required byte count excluding NUL. A NULL/zero-capacity output is
 * a size query. Return a negative required count when the supplied buffer is
 * too small. */
CK_EXPORT int ck_model_format_turns(const char *system_text,
                                    const char *const *turns, int count,
                                    char *output, int output_capacity) {{
    if (!turns || count < 1 || !(count & 1) || count > 255 ||
        (count > 1 && !{int(history_enabled)})) return -1;
    const char *system_value = system_text ? system_text : "";
    {system_guard}
    if (!system_value[0] && {1 if inject_default_system else 0}) {{
        system_value = {lit(default_system)};
    }}
    int position = 0;
    if (output && output_capacity > 0) output[0] = '\\0';
    position = ck_model_chat_append(output, output_capacity, position, {lit(bos_prefix)});
    position = ck_model_chat_append(output, output_capacity, position, {lit(conversation_prefix)});
    if ((system_value[0] || {1 if system_content_prefix or render_empty_system_turn else 0}) &&
        !strcmp({lit(system_mode)}, "dedicated_turn")) {{
        position = ck_model_chat_append(output, output_capacity, position, {lit(system_prefix)});{system_date}
        position = ck_model_chat_append(output, output_capacity, position, {lit(system_content_prefix)});
        position = ck_model_chat_append(output, output_capacity, position, system_value);
        position = ck_model_chat_append(output, output_capacity, position, {lit(system_suffix)});
    }}
    for (int turn = 0; turn < count; ++turn) {{
        const char *user_value = turns[turn];
        if (!user_value) return -1;
        if (turn & 1) {{
            {trim_history}
            position = ck_model_chat_append(output, output_capacity, position, {lit(history_prefix)});
            if ({int(bool(lead))} && strncmp(user_value, {lit(lead)}, sizeof({lit(lead)}) - 1))
                position = ck_model_chat_append(output, output_capacity, position, {lit(lead)});
            position = ck_model_chat_append(output, output_capacity, position, user_value);
            position = ck_model_chat_append(output, output_capacity, position, {lit(history_suffix)});
            continue;
        }}
        position = ck_model_chat_append(output, output_capacity, position, {lit(user_prefix)});
        if (!turn && (system_value[0] || {1 if system_content_prefix else 0}) &&
            !strcmp({lit(system_mode)}, "prepend_first_user")) {{
            position = ck_model_chat_append(output, output_capacity, position, {lit(system_content_prefix)});
            position = ck_model_chat_append(output, output_capacity, position, system_value);
            if (user_value[0]) {{
                position = ck_model_chat_append(output, output_capacity, position, {lit(system_separator)});
            }}
        }}
        if (turn == count - 1) {user_guard}position = ck_model_chat_append(output, output_capacity, position, {lit(last_user_prefix)});
        position = ck_model_chat_append(output, output_capacity, position, user_value);
        position = ck_model_chat_append(output, output_capacity, position, {lit(user_suffix)});
    }}
    position = ck_model_chat_append(output, output_capacity, position, {lit(assistant_prefix)});
    if (!output || output_capacity <= 0) return position;
    if (position >= output_capacity) return position > 0 ? -position : -1;
    return position;
}}

CK_EXPORT int ck_model_format_chat(const char *system_text, const char *user_text,
                                   char *output, int output_capacity) {{
    const char *one[] = {{user_text ? user_text : ""}};
    return ck_model_format_turns(system_text, one, 1, output, output_capacity);
}}
""" + generate_serving_adapter(tool_protocol, chat_contract)


def _coerce_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            return True
        if raw in {"0", "false", "no", "off"}:
            return False
    return None


def _has_untied_lm_head_weight(weight_index: Dict[str, Dict[str, Any]]) -> bool:
    return any(
        key in weight_index
        for key in ("output.weight", "lm_head.weight", "lm_head_weight", "lm_head")
    )


def _resolve_logits_weight_source(
    config: Dict[str, Any],
    weight_index: Dict[str, Dict[str, Any]],
) -> str:
    """
    Decide logits weight source for this manifest.

    Returns:
      - "lm_head": untied head (output/lm_head weight must be used)
      - "token_emb": tied head (token embedding shared)

    Rules:
      - tie_word_embeddings=false -> strict untied (must not fallback to token_emb)
      - tie_word_embeddings unknown + untied head present -> treat as untied
      - otherwise -> tied path
    """
    tie_cfg = _coerce_bool(config.get("tie_word_embeddings"))
    has_untied = _has_untied_lm_head_weight(weight_index)

    if tie_cfg is False:
        if not has_untied:
            raise RuntimeError(
                "Logits contract failed: tie_word_embeddings=false but no output/lm_head weight exists in manifest. "
                "Fix conversion/template contract before lowering."
            )
        return "lm_head"

    if tie_cfg is None and has_untied:
        return "lm_head"

    return "token_emb"


def _load_builtin_template_doc(
    template_name: Optional[str],
    *,
    _component_stack: Tuple[str, ...] = (),
) -> Optional[Dict[str, Any]]:
    name = str(template_name or "").strip().lower()
    if not name:
        return None
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise RuntimeError(f"HARD CIRCUIT COMPONENT FAULT: invalid circuit name {name!r}")
    if name in _component_stack:
        chain = " -> ".join((*_component_stack, name))
        raise RuntimeError(f"HARD CIRCUIT COMPONENT FAULT: cyclic circuit reference: {chain}")
    path = V8_ROOT / "circuits" / f"{name}.json"
    if not path.exists():
        return None
    doc = load_unique_json(path)
    if "tensor_blocks_version" in doc:
        from .tensor_blocks import expand
        doc = expand(doc)[0]
    _raise_on_forbidden_template_metadata(doc, source=str(path))
    parent_name = str(doc.get("extends", "") or "").strip().lower()
    if parent_name:
        if not re.fullmatch(r"[a-z0-9_]+", parent_name):
            raise RuntimeError(
                f"HARD CIRCUIT INHERITANCE FAULT: {path} has invalid parent {parent_name!r}"
            )
        parent_doc = _load_builtin_template_doc(
            parent_name,
            _component_stack=(*_component_stack, name),
        )
        if parent_doc is None:
            raise RuntimeError(
                f"HARD CIRCUIT INHERITANCE FAULT: {path} references missing parent {parent_name!r}"
            )
        overrides = copy.deepcopy(doc)
        overrides.pop("extends", None)
        for block in overrides.pop("replace_inherited_layer_kinds", []):
            if not overrides.get("block_types", {}).get(block, {}).get("body", {}).get("ops_by_kind"):
                raise RuntimeError(f"Missing replacement layer kinds for {block}")
            parent_doc["block_types"][block]["body"]["ops_by_kind"] = {}
        for key in overrides.pop("remove_inherited_numerical_contracts", []):
            inherited = parent_doc.get("required_numerical_contracts", {})
            if key not in inherited or key in overrides.get("required_numerical_contracts", {}):
                raise RuntimeError(f"Invalid inherited numerical contract removal: {key}")
            from .reduction_preflight import operation_sites
            active = {node['op'] for _, _, node in operation_sites(_merge_template_defaults(parent_doc, overrides))}
            if active.intersection(inherited[key]["template_ops"]):
                raise RuntimeError(f"Cannot remove active numerical contract: {key}")
            del inherited[key]
        doc = _merge_template_defaults(parent_doc, overrides)
        doc["inherited_from"] = parent_name
        _raise_on_forbidden_template_metadata(doc, source=str(path))
    components = doc.get("components")
    if components is not None:
        if not isinstance(components, dict) or not components:
            raise RuntimeError(
                f"HARD CIRCUIT COMPONENT FAULT: {path} components must be a non-empty object"
            )
        sequence = _template_sequence(doc)
        if set(sequence) != set(str(key) for key in components):
            raise RuntimeError(
                f"HARD CIRCUIT COMPONENT FAULT: {path} sequence must name every component exactly; "
                f"sequence={sequence!r} components={sorted(str(key) for key in components)!r}"
            )
        resolved_blocks: Dict[str, Any] = {}
        resolved_components: Dict[str, Any] = {}
        for component_name in sequence:
            ref = components.get(component_name)
            if not isinstance(ref, dict):
                raise RuntimeError(
                    f"HARD CIRCUIT COMPONENT FAULT: {path} component {component_name!r} must be an object"
                )
            circuit_name = str(ref.get("circuit", "") or "").strip().lower()
            block_name = str(ref.get("block", "") or "").strip()
            runtime_role = str(ref.get("runtime_role", "") or "").strip().lower()
            if not circuit_name or not block_name or not runtime_role:
                raise RuntimeError(
                    f"HARD CIRCUIT COMPONENT FAULT: {path} component {component_name!r} "
                    "must explicitly name runtime_role, circuit, and block"
                )
            for port_kind in ("imports", "exports"):
                ports = ref.get(port_kind, {})
                if not isinstance(ports, dict):
                    raise RuntimeError(
                        f"HARD CIRCUIT COMPONENT FAULT: {path} component {component_name!r} "
                        f"{port_kind} must be an object"
                    )
                for public_name, internal_name in ports.items():
                    if not str(public_name).strip() or not isinstance(internal_name, str) or not internal_name.strip():
                        raise RuntimeError(
                            f"HARD CIRCUIT COMPONENT FAULT: {path} component {component_name!r} "
                            f"has invalid {port_kind} binding {public_name!r}: {internal_name!r}"
                        )
            component_doc = _load_builtin_template_doc(
                circuit_name,
                _component_stack=(*_component_stack, name),
            )
            if component_doc is None:
                raise RuntimeError(
                    f"HARD CIRCUIT COMPONENT FAULT: {path} references missing circuit {circuit_name!r}"
                )
            block_def = _template_block_def(component_doc, block_name)
            if not block_def:
                raise RuntimeError(
                    f"HARD CIRCUIT COMPONENT FAULT: {path} component {component_name!r} references "
                    f"missing block {circuit_name}.{block_name}"
                )
            resolved_blocks[component_name] = copy.deepcopy(block_def)
            resolved_components[component_name] = {
                **copy.deepcopy(ref),
                "runtime_role": runtime_role,
                "circuit": circuit_name,
                "block": block_name,
                "circuit_version": int(component_doc.get("version", 0) or 0),
            }
        declared_blocks = doc.get("block_types")
        if declared_blocks not in (None, {}):
            raise RuntimeError(
                f"HARD CIRCUIT COMPONENT FAULT: {path} may not duplicate block_types when components are declared"
            )
        doc["block_types"] = resolved_blocks
        doc["resolved_components"] = resolved_components
        if len(sequence) > 1 and not isinstance(doc.get("stitch"), list):
            raise RuntimeError(
                f"HARD CIRCUIT STITCH FAULT: {path} multi-component circuit requires explicit stitch edges"
            )
        stitch = doc.get("stitch")
        if len(sequence) > 1 and (not isinstance(stitch, list) or not stitch):
            raise RuntimeError(
                f"HARD CIRCUIT STITCH FAULT: {path} multi-component circuit requires at least one stitch edge"
            )
        seen_edges: set[str] = set()
        for index, edge in enumerate(stitch or []):
            if not isinstance(edge, dict):
                raise RuntimeError(f"HARD CIRCUIT STITCH FAULT: {path} stitch[{index}] must be an object")
            edge_id = str(edge.get("id", "") or "").strip()
            source = str(edge.get("from", "") or "").strip()
            target = str(edge.get("to", "") or "").strip()
            operation = str(edge.get("op", "") or "").strip()
            from_output = str(edge.get("from_output", "") or "").strip()
            to_input = str(edge.get("to_input", "") or "").strip()
            if not all((edge_id, source, target, operation, from_output, to_input)):
                raise RuntimeError(
                    f"HARD CIRCUIT STITCH FAULT: {path} stitch[{index}] must explicitly declare "
                    "id, from, to, op, from_output, and to_input"
                )
            if edge_id in seen_edges:
                raise RuntimeError(f"HARD CIRCUIT STITCH FAULT: {path} duplicates stitch id {edge_id!r}")
            seen_edges.add(edge_id)
            if source not in components or target not in components:
                raise RuntimeError(
                    f"HARD CIRCUIT STITCH FAULT: {path} stitch {edge_id!r} references unknown "
                    f"components {source!r}->{target!r}"
                )
            source_exports = components[source].get("exports", {})
            target_imports = components[target].get("imports", {})
            if from_output not in source_exports:
                raise RuntimeError(
                    f"HARD CIRCUIT STITCH FAULT: {path} stitch {edge_id!r} references undeclared "
                    f"export {source}.{from_output}"
                )
            if to_input not in target_imports:
                raise RuntimeError(
                    f"HARD CIRCUIT STITCH FAULT: {path} stitch {edge_id!r} references undeclared "
                    f"import {target}.{to_input}"
                )
    return doc


def _merge_template_defaults(
    default_doc: Dict[str, Any],
    override_doc: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    merged = copy.deepcopy(default_doc)
    if not isinstance(override_doc, dict):
        return merged
    for key, value in override_doc.items():
        if value is None:
            continue
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _merge_template_defaults(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


_FORBIDDEN_TEMPLATE_FLAG_KEYS: Dict[str, str] = {
    "activation_preference_by_op": "per-op activation dtype policy",
    "prefer_fp32_mlp_matmuls": "MLP activation dtype policy",
    "prefer_q8_0_contract": "quantized activation contract policy",
    "prefer_fp32_logits": "logits activation dtype policy",
}

_FORBIDDEN_TEMPLATE_KEY_NAMES: Dict[str, str] = {
    "dtype": "tensor dtype metadata",
    "weight_dtype": "weight dtype metadata",
    "weight_dtypes": "weight dtype metadata",
    "weight_quant": "weight quant metadata",
    "weight_quant_type": "weight quant metadata",
    "quant_type_by_op": "per-op quant metadata",
}


def _apply_circuit_runtime_defaults(
    config: Dict[str, Any],
    circuit: Optional[Dict[str, Any]],
    *,
    source: str,
) -> Dict[str, Any]:
    contract = circuit.get("contract") if isinstance(circuit, dict) else None
    defaults = contract.get("runtime_defaults") if isinstance(contract, dict) else None
    if defaults is None:
        return dict(config)
    schema_path = V8_ROOT / "schemas" / "circuit_runtime_defaults.schema.json"
    with schema_path.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    errors = sorted(
        Draft202012Validator(schema).iter_errors(defaults),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "<root>"
        raise RuntimeError(
            f"HARD CIRCUIT DEFAULT FAULT: {source} runtime_defaults invalid at "
            f"{location}: {error.message}"
        )

    merged = copy.deepcopy(config)
    for key, value in defaults.items():
        if isinstance(value, dict):
            current = merged.get(key)
            current = dict(current) if isinstance(current, dict) else {}
            for item_key, item_value in value.items():
                current.setdefault(item_key, copy.deepcopy(item_value))
            merged.setdefault(key, current)
            if isinstance(merged.get(key), dict):
                for item_key, item_value in current.items():
                    merged[key].setdefault(item_key, item_value)
        else:
            merged.setdefault(key, copy.deepcopy(value))
    return merged


def _iter_template_graph_slots(node: Any):
    """Yield every circuit-declared graph slot, including phase-specific edges."""
    if isinstance(node, dict):
        shared = node.get("graph_slots")
        if isinstance(shared, dict):
            yield from _iter_graph_slot_sections(shared)
        by_phase = node.get("graph_slots_by_phase")
        if isinstance(by_phase, dict):
            for phase in by_phase.values():
                if isinstance(phase, dict):
                    yield from _iter_graph_slot_sections(phase)
        for value in node.values():
            yield from _iter_template_graph_slots(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_template_graph_slots(value)


def _iter_graph_slot_sections(graph_slots: Dict[str, Any]):
    for section in ("inputs", "outputs"):
        edges = graph_slots.get(section)
        if isinstance(edges, dict):
            for slot in edges.values():
                if isinstance(slot, str) and slot.strip():
                    yield slot


def _validate_declared_activation_slots(
    template: Optional[Dict[str, Any]],
    config: Dict[str, Any],
    *,
    source: str,
) -> None:
    """Fail closed when a circuit names a slot it never allocates or binds.

    The memory planner answers unknown slots with its legacy A_LAYER_INPUT
    fallback, which silently aliases unrelated graph edges.  Circuits opt into
    this check when their graph owns every activation region.
    """
    if not bool(config.get("require_declared_activation_slots")):
        return
    if not isinstance(template, dict):
        return
    declared = set(_template_activation_bindings(template))
    raw_buffers = template.get("activation_buffers")
    if isinstance(raw_buffers, dict):
        declared.update(str(name).strip() for name in raw_buffers)
    # Regions the planner owns regardless of circuit declarations.
    declared.update({"kv_cache", "logits"})
    undeclared = set()
    for slot in _iter_template_graph_slots(template):
        normalized = slot.split(":", 1)[1] if slot.startswith("external:") else slot
        if normalized not in declared:
            undeclared.add(slot)
    if undeclared:
        raise RuntimeError(
            "HARD CIRCUIT ACTIVATION SLOT FAULT: "
            f"{source} declares graph slots that are neither activation_buffers "
            f"nor activation_bindings: {sorted(undeclared)}"
        )


def _validated_circuit_weight_policy(template: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    contract = template.get("contract") if isinstance(template.get("contract"), dict) else {}
    policy = contract.get("weight_policy") if isinstance(contract, dict) else None
    if policy is None:
        return None
    schema_path = V8_ROOT / "schemas" / "circuit_weight_policy.schema.json"
    with schema_path.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    errors = sorted(
        Draft202012Validator(schema).iter_errors(policy),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "<root>"
        raise RuntimeError(
            f"HARD CIRCUIT WEIGHT POLICY FAULT at {location}: {error.message}. "
            "Fix the circuit; do not add a family branch in lowering."
        )
    return policy


def _ignored_manifest_weights(
    template: Dict[str, Any], config: Dict[str, Any], model_weights: set[str]
) -> Dict[str, str]:
    """Resolve circuit-declared ignored weights; undeclared extras remain hard faults."""
    policy = _validated_circuit_weight_policy(template)
    if policy is None:
        return {}

    ignored: Dict[str, str] = {}
    for rule in policy.get("ignore", []):
        condition = rule.get("when")
        if isinstance(condition, dict):
            current: Any = config
            for part in str(condition["config_key"]).split("."):
                if not isinstance(current, dict) or part not in current:
                    current = None
                    break
                current = current[part]
            if current != condition["equals"]:
                continue
        matches = sorted(name for name in model_weights if fnmatch.fnmatchcase(name, rule["pattern"]))
        for name in matches:
            if name in ignored:
                raise RuntimeError(
                    f"HARD CIRCUIT WEIGHT POLICY FAULT: {name!r} matches multiple ignore rules."
                )
            ignored[name] = str(rule["reason"])
    return ignored


def _circuit_op_weight_binding(
    template: Dict[str, Any], section: str, op: str
) -> Optional[Dict[str, Any]]:
    policy = _validated_circuit_weight_policy(template)
    if policy is None:
        return None
    matches = [
        rule
        for rule in policy.get("op_bindings", [])
        if rule.get("section") == section and rule.get("op") == op
    ]
    if len(matches) > 1:
        raise RuntimeError(
            f"HARD CIRCUIT WEIGHT POLICY FAULT: multiple bindings for {section}.{op}."
        )
    return matches[0] if matches else None


def _circuit_op_weight_keys(
    template: Dict[str, Any], section: str, op: str
) -> Optional[List[str]]:
    binding = _circuit_op_weight_binding(template, section, op)
    return list(binding["weights"]) if binding else None


def _require_circuit_op_weights(
    binding: Optional[Dict[str, Any]], bound: Dict[str, Any], section: str, op: str, layer: int
) -> None:
    if binding is None or not binding.get("required"):
        return
    missing = sorted(set(binding["weights"]) - set(bound))
    if missing:
        raise RuntimeError(
            f"HARD CIRCUIT WEIGHT POLICY FAULT: {section}.{op} layer {layer} "
            f"is missing required weights: {', '.join(missing)}"
        )


def _collect_forbidden_template_metadata(
    node: Any,
    path: Tuple[str, ...] = (),
) -> List[Tuple[str, str]]:
    issues: List[Tuple[str, str]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            key_str = str(key)
            next_path = path + (key_str,)
            if len(next_path) == 2 and next_path[0] == "flags" and key_str in _FORBIDDEN_TEMPLATE_FLAG_KEYS:
                issues.append((".".join(next_path), _FORBIDDEN_TEMPLATE_FLAG_KEYS[key_str]))
            if key_str in _FORBIDDEN_TEMPLATE_KEY_NAMES:
                issues.append((".".join(next_path), _FORBIDDEN_TEMPLATE_KEY_NAMES[key_str]))
            issues.extend(_collect_forbidden_template_metadata(value, next_path))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            issues.extend(_collect_forbidden_template_metadata(item, path + (f"[{idx}]",)))
    return issues


def _raise_on_forbidden_template_metadata(
    template_doc: Optional[Dict[str, Any]],
    *,
    source: str,
) -> None:
    if not isinstance(template_doc, dict):
        return
    issues = _collect_forbidden_template_metadata(template_doc)
    if not issues:
        return
    details = "; ".join(f"{path} ({reason})" for path, reason in issues)
    raise RuntimeError(
        f"Template '{source}' declares dtype/quant policy that must not live in templates: {details}. "
        "Keep templates to graph/order metadata; derive weight dtypes from the weights manifest and runtime config."
    )


def _validate_segmented_prefill_contract(
    circuit: Optional[Dict[str, Any]],
    *,
    source: str,
) -> None:
    if not isinstance(circuit, dict):
        return
    contract = circuit.get("contract") if isinstance(circuit.get("contract"), dict) else {}
    if "multimodal_bridge" not in contract:
        return
    required = circuit.get("required_contracts")
    required = required if isinstance(required, dict) else {}
    attention_docs = [
        doc for doc in required.values()
        if isinstance(doc, dict) and doc.get("op") == "attention"
        and "attn" in (doc.get("template_ops") or [])
    ]
    attention_batching = []
    for attention in attention_docs:
        phases = attention.get("phases") if isinstance(attention.get("phases"), dict) else {}
        prefill = phases.get("prefill") if isinstance(phases.get("prefill"), dict) else {}
        requirements = prefill.get("requires") if isinstance(prefill.get("requires"), dict) else {}
        batching = requirements.get("execution.prefill_batching")
        if batching is not None:
            attention_batching.append(str(batching))
    if not attention_batching:
        return
    bridge = contract.get("multimodal_bridge") if isinstance(contract.get("multimodal_bridge"), dict) else {}
    schedules = bridge.get("prefill_schedules")
    if not isinstance(schedules, dict) or not schedules:
        raise RuntimeError(
            f"HARD CONTRACT FAULT: multimodal bridge in {source} must declare prefill_schedules."
        )
    expected_schedule_core = {
        "segmented_append": {
            "segments": ["text_before", "visual", "text_after"],
            "cache_transition": "append_preserve",
        },
        "unified_mixed": {
            "segments": ["text_before", "visual", "text_after"],
            "cache_transition": "single_pass",
        },
    }
    for name, schedule in schedules.items():
        schedule_core = copy.deepcopy(schedule) if isinstance(schedule, dict) else schedule
        position_transform = (
            schedule_core.pop("position_transform", None)
            if isinstance(schedule_core, dict) else None
        )
        deepstack_injection = (
            schedule_core.pop("deepstack_injection", None)
            if isinstance(schedule_core, dict) else None
        )
        projection_groups = (
            schedule_core.pop("projection_row_group_boundaries", None)
            if isinstance(schedule_core, dict) else None
        )
        if projection_groups is not None:
            operations = (
                projection_groups.get("operations")
                if isinstance(projection_groups, dict) else None
            )
            if (
                not isinstance(projection_groups, dict)
                or set(projection_groups) not in (
                    {"policy", "operations"},
                    {"policy", "operations", "text_after_row_group"},
                )
                or projection_groups.get("policy") != "restart_each_segment"
                or not isinstance(operations, list)
                or not operations
                or any(not isinstance(op, str) or not op for op in operations)
                or len(set(operations)) != len(operations)
                or projection_groups.get("text_after_row_group", "segment")
                not in {"segment", "single_token"}
            ):
                raise RuntimeError(
                    "HARD CONTRACT FAULT: invalid projection row-group boundaries "
                    f"in {source}."
                )
        expected = expected_schedule_core.get(name)
        if expected is None or not isinstance(schedule_core, dict):
            raise RuntimeError(
                "HARD CONTRACT FAULT: unsupported mixed-prefill schedule "
                f"{name!r} in {source}."
            )
        position_transition = schedule_core.pop("position_transition", None)
        if schedule_core != expected:
            raise RuntimeError(
                "HARD CONTRACT FAULT: unsupported mixed-prefill schedule "
                f"{name!r} in {source}."
            )
        if name == "unified_mixed":
            if position_transition != "explicit_full_sequence":
                raise RuntimeError(
                    "HARD CONTRACT FAULT: unified mixed-prefill requires "
                    f"explicit_full_sequence positions in {source}."
                )
            if (
                not isinstance(position_transform, dict)
                or not str(position_transform.get("kernel_id", "") or "").strip()
                or not str(position_transform.get("contract_id", "") or "").strip()
            ):
                raise RuntimeError(
                    "HARD CONTRACT FAULT: unified mixed-prefill requires an exact "
                    f"positions-aware kernel and numerical contract in {source}."
                )
            if (
                not isinstance(deepstack_injection, dict)
                or not str(deepstack_injection.get("kernel_id", "") or "").strip()
                or not str(deepstack_injection.get("contract_id", "") or "").strip()
                or deepstack_injection.get("target") != "visual_rows_after_decoder_layer"
                or deepstack_injection.get("layers_from_config") != "num_deepstack_layers"
            ):
                raise RuntimeError(
                    "HARD CONTRACT FAULT: unified mixed-prefill requires an exact "
                    f"deepstack injection kernel and numerical contract in {source}."
                )
        else:
            if position_transition == "segment_defined" and (
                not isinstance(position_transform, dict)
                or not str(position_transform.get("kernel_id", "") or "").strip()
                or not str(position_transform.get("contract_id", "") or "").strip()
            ):
                raise RuntimeError(
                    "HARD CONTRACT FAULT: segmented mixed-prefill requires an exact "
                    f"positions-aware kernel and numerical contract in {source}."
                )
            if position_transition == "runtime_offset" and position_transform is not None:
                raise RuntimeError(
                    "HARD CONTRACT FAULT: runtime-offset segmented prefill must not "
                    f"declare an explicit position transform in {source}."
                )
            if position_transition not in {"segment_defined", "runtime_offset"}:
                raise RuntimeError(
                    "HARD CONTRACT FAULT: segmented mixed-prefill has unsupported "
                    f"position transition {position_transition!r} in {source}."
                )
            if deepstack_injection is not None:
                raise RuntimeError(
                    "HARD CONTRACT FAULT: segmented mixed-prefill cannot declare a "
                    f"full-sequence deepstack_injection in {source}."
                )

    if any(value not in schedules for value in attention_batching):
        raise RuntimeError(
            "HARD CONTRACT FAULT: mixed-prefill schedules and attention providers disagree "
            f"in {source}; declared batching={attention_batching}."
        )


def _resolve_kv_cache_dtype(config: Dict[str, Any]) -> str:
    """Resolve the persistent KV storage contract shared by prefill and decode."""
    dtype = str(config.get("decode_kv_cache_dtype", "fp32") or "fp32").strip().lower()
    if dtype in {"bf16", "bfloat16"}:
        return "bf16"
    if dtype in {"fp16", "f16"}:
        return "fp16"
    if dtype == "fp32":
        return "fp32"
    raise RuntimeError(
        f"HARD MEMORY PLAN FAULT: unsupported persistent KV dtype {dtype!r}"
    )


def _validated_kernel_codegen_capability(kernel_id: str, kernel_map: Dict) -> Optional[Dict]:
    capability = kernel_map.get("codegen_capability")
    if capability is None:
        return None
    schema_path = V8_ROOT / "schemas" / "kernel_codegen_capability.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(capability),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "<root>"
        raise RuntimeError(
            f"HARD CODEGEN CAPABILITY FAULT: kernel {kernel_id!r} capability is invalid "
            f"at {location}: {error.message}"
        )
    function = str((kernel_map.get("impl") or {}).get("function", kernel_id))
    if capability["function"] != function:
        raise RuntimeError(
            f"HARD CODEGEN CAPABILITY FAULT: kernel {kernel_id!r} advertises function "
            f"{capability['function']!r}, but its implementation is {function!r}."
        )
    resolved = copy.deepcopy(capability)
    resolved["kernel_id"] = kernel_id
    return resolved

def _dtype_size_bytes(dtype: str) -> int:
    return {
        "u8": 1,
        "fp64": 8,
        "fp32": 4,
        "f32": 4,
        "bf16": 2,
        "fp16": 2,
        "f16": 2,
        "i32": 4,
        "int32": 4,
        "q8_0": 1,
        "q8_0_block": 34,
        "q8_k": 1,
        "q8_k_block": 292,
    }.get(str(dtype or "").strip().lower(), 4)


def _template_sequence(template: Dict[str, Any]) -> List[str]:
    sequence = template.get("sequence", [])
    if not isinstance(sequence, list):
        return []
    return [str(name) for name in sequence if str(name).strip()]


def _template_block_def(template: Dict[str, Any], block_name: str) -> Dict[str, Any]:
    block_types = template.get("block_types", {})
    if not isinstance(block_types, dict):
        return {}
    block_def = block_types.get(block_name, {})
    return block_def if isinstance(block_def, dict) else {}


def _recurrent_state_shape(config: Dict[str, Any]) -> Tuple[int, int, int]:
    """
    Derive the per-layer recurrent core state shape from config, not model-family
    branches.

    The recurrent_core op contract owns this shape. Templates or inspectors may
    declare explicit recurrent_state_{heads,rows,cols} keys; otherwise we fall
    back to the common DeltaNet/KDA layout [num_heads, head_dim, head_dim].
    Mamba2-style states must set cols explicitly because their state shape is
    [num_heads, head_dim, state_dim], not square.
    """
    heads = int(
        config.get(
            "recurrent_state_heads",
            config.get("recurrent_num_heads", config.get("gate_dim", 0)),
        ) or 0
    )
    rows = int(
        config.get(
            "recurrent_state_rows",
            config.get("recurrent_head_dim", config.get("ssm_state_size", 0)),
        ) or 0
    )
    cols = int(config.get("recurrent_state_cols", rows) or 0)
    return heads, rows, cols


def _template_activation_bindings(template: Dict[str, Any]) -> Dict[str, str]:
    """Return circuit-owned logical-slot to layout-buffer bindings.

    This is deliberately a generic graph ABI.  It contains no model, operation,
    or layer semantics: the circuit names a logical edge and the reusable memory
    planner binds that edge to an existing activation region.
    """
    raw = template.get("activation_bindings") if isinstance(template, dict) else None
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise RuntimeError("HARD CIRCUIT BINDING FAULT: activation_bindings must be an object")
    result: Dict[str, str] = {}
    for slot, buffer_name in raw.items():
        slot_name = str(slot or "").strip()
        target_name = str(buffer_name or "").strip()
        if not slot_name or not target_name:
            raise RuntimeError(
                "HARD CIRCUIT BINDING FAULT: activation_bindings keys and values "
                "must be non-empty strings"
            )
        result[slot_name] = target_name
    return result
