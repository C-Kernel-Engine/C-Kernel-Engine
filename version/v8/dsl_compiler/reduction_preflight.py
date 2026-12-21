"""Check circuit arithmetic declarations before provider selection and lowering."""

from collections import Counter
from pathlib import Path
import warnings

from strict_json_v8 import load_unique_json
from template_operation_normalization_v8 import _template_item_is_active

V8 = Path(__file__).resolve().parents[1]


def operation_sites(circuit, config=None):
    """Walk both dense and hybrid operation lists without inspecting model identities."""
    for block_name, block in circuit.get("block_types", {}).items():
        for section in ("header", "body", "footer", "ops"):
            value = block.get(section, [])
            sections = {section: value}
            if isinstance(value, dict):
                sections = {section: value.get("ops", [])}
                sections.update(
                    {f"{section}.{kind}": ops for kind, ops in value.get("ops_by_kind", {}).items()}
                )
            for location, nodes in sections.items():
                for node in nodes or []:
                    item = {"op": node} if isinstance(node, str) else node
                    if isinstance(item, dict) and item.get("op") and _template_item_is_active(item, config):
                        yield block_name, location, item


def missing_reductions(circuit, providers, *, phase=None, config=None):
    from .configuration import _contract_selector_matches
    from .kernel_maps import TEMPLATE_TO_KERNEL_OP, provider_operations

    contracts = load_unique_json(V8 / "contracts/numerical_execution.json")["contracts"]
    families = set()
    by_id = {}
    for provider in providers:
        by_id[provider["id"]] = provider["op"]
        caps = provider.get("numerical_capabilities")
        if provider.get("supported_reductions") or (
            isinstance(caps, list)
            and any(contracts[cap["contract_id"]]["reduction"]["kind"] != "none" for cap in caps)
        ):
            families.add(provider["op"])
    covered = {
        op
        for key in ("required_contracts", "required_numerical_contracts")
        for name, rule in circuit.get(key, {}).items()
        if rule.get("phases") and (phase is None or phase in rule["phases"])
        if phase is None or config is None or _contract_selector_matches(rule.get("selector"), config, name)
        for op in rule["template_ops"]
    }
    missing = Counter()
    bindings = circuit.get("kernels", {})
    # Hydration copies each component block, not its circuit-wide arithmetic
    # rules. Resolve the copied block in its original declaration namespace.
    components = circuit.get("components", {})
    for block, ref in components.items():
        from .configuration import _load_builtin_template_doc, _expand_numerical_operations

        child = _load_builtin_template_doc(ref["circuit"])
        source = (child or {}).get("block_types", {}).get(ref["block"])
        if not source or source != circuit.get("block_types", {}).get(block):
            raise RuntimeError(f"HARD CIRCUIT REDUCTION FAULT: component block drift: {block}")
        scoped = {**child, "block_types": {block: source}}
        child_config = (config or {}).get("component_configs", {}).get(block)
        missing.update(missing_reductions(
            _expand_numerical_operations(scoped, child_config), providers,
            phase=phase, config=child_config,
        ))
    for block, section, item in operation_sites(circuit, config):
        if block in components:
            continue
        op = item["op"]
        kernel = item.get("kernel") or bindings.get(op)
        family = by_id.get(kernel) if isinstance(kernel, str) else None
        concrete = provider_operations(TEMPLATE_TO_KERNEL_OP.get(op, op), phase)
        if op in covered or not ({op, family, *concrete} & families):
            continue
        missing[f"{block}.{section} {op} {kernel or '-'}"] += 1
    return dict(sorted(missing.items()))


def check_circuit_reductions(circuit, providers, *, embedded=False, phase=None, config=None, parents=()):
    """Legacy entries are ceilings. New bindings must declare their arithmetic."""
    name = circuit.get("name", "<embedded>")
    from .configuration import _load_builtin_template_doc, _expand_numerical_operations

    if name in parents:
        raise RuntimeError(f"HARD CIRCUIT REDUCTION FAULT: cyclic component {name}")
    for child in component_references(circuit):
        doc = _load_builtin_template_doc(child)
        if not doc:
            raise RuntimeError(f"HARD CIRCUIT REDUCTION FAULT: {name} missing child {child}")
        doc = _expand_numerical_operations(doc)
        if not (
            doc.get("required_contracts")
            or doc.get("required_numerical_contracts")
            or component_references(doc)
        ):
            raise RuntimeError(
                f"HARD CIRCUIT REDUCTION FAULT: {name} child {child} has no phase requirements"
            )
        check_circuit_reductions(doc, providers, parents=(*parents, name))
    missing = missing_reductions(circuit, providers, phase=phase, config=config)
    legacy = load_unique_json(V8 / "contracts/legacy_reduction_sites.json").get(name, {})
    new = [site for site, count in missing.items() if count > legacy.get(site, 0)]
    if new:
        message = (
            f"HARD CIRCUIT REDUCTION FAULT: {name}: {', '.join(new)}. "
            "Declare required_numerical_contracts with template_ops, phase, exact contract_id, "
            "operation_interface and checkpoint, or use a shared numerical operation. "
            "Register matching arithmetic in the kernel map before lowering."
        )
        if embedded:
            warnings.warn(
                message.replace("HARD CIRCUIT REDUCTION FAULT", "BRING-UP REDUCTION GAP"),
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            raise RuntimeError(message)


def component_references(circuit):
    """Collect child circuits without flattening their separate phase namespaces."""
    names = {ref["circuit"] for ref in circuit.get("components", {}).values()}
    for block in circuit.get("block_types", {}).values():
        if block.get("type") == "composite_ref":
            names.add(block["template"])
        elif block.get("type") == "composite_sequence":
            names.update(row["template"] for row in block["ops"] if "template" in row)
    return sorted(names)
