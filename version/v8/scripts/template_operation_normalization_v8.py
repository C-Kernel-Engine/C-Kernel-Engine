"""Normalize ordered circuit operations and evaluate their declared conditions."""

import copy
from typing import Any, Dict, List, Optional


def _template_item_is_active(
    item: Dict[str, Any], config: Optional[Dict[str, Any]] = None
) -> bool:
    lowering = item.get("lowering", {})
    if not isinstance(lowering, dict) or not isinstance(lowering.get("enabled", True), bool):
        raise RuntimeError("HARD CIRCUIT OP FAULT: lowering.enabled must be boolean")
    status = str(item.get("status", "active")).strip().lower()
    active = lowering.get("enabled", True) and status not in {"planned", "disabled", "metadata_only"}
    if "when" not in item:
        return active

    # Validate the declaration even during inventory or when the operation is disabled.
    condition = item["when"]
    key = condition.get("config_key") if isinstance(condition, dict) else None
    if not isinstance(key, str) or any(not part or part.strip() != part for part in key.split(".")):
        raise RuntimeError("HARD CIRCUIT CONDITION FAULT: expected a nonempty dotted config_key")
    predicates = [name for name in ("equals", "not_equals", "in", "not_in") if name in condition]
    if len(predicates) != 1 or len(condition) != 2:
        raise RuntimeError(
            "HARD CIRCUIT CONDITION FAULT: template op 'when' requires exactly one "
            "of equals/not_equals/in/not_in."
        )
    predicate = predicates[0]
    operand = condition[predicate]
    if predicate in {"in", "not_in"} and (not isinstance(operand, list) or not operand):
        raise RuntimeError("HARD CIRCUIT CONDITION FAULT: in/not_in requires a nonempty list")
    if not active or config is None:
        return active
    current: Any = config
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            current = None
            break
        current = current[part]
    if predicate in {"in", "not_in"}:
        return current in operand if predicate == "in" else current not in operand
    return current == operand if predicate == "equals" else current != operand


def _normalize_template_op_items(
    section: Any,
    include_inactive: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(section, list):
        raise RuntimeError("HARD CIRCUIT OP FAULT: expected an ordered operation list")
    ids = set()
    for index, item in enumerate(section):
        candidate = {"op": item} if isinstance(item, str) else copy.deepcopy(item)
        op = candidate.get("op") if isinstance(candidate, dict) else None
        if not isinstance(op, str) or not op.strip() or op != op.strip():
            raise RuntimeError(f"HARD CIRCUIT OP FAULT: invalid op at index {index}")
        try:
            active = _template_item_is_active(candidate, config)
        except RuntimeError as exc:
            raise RuntimeError(f"{exc} (op={op!r} at index {index})") from exc
        if "id" in candidate:
            op_id = candidate["id"]
            if not isinstance(op_id, str) or not op_id.strip() or op_id != op_id.strip():
                raise RuntimeError(f"HARD CIRCUIT OP FAULT: invalid id for {op!r} at index {index}")
            if op_id in ids:
                raise RuntimeError(f"HARD CIRCUIT OP FAULT: duplicate id {op_id!r} at index {index}")
            ids.add(op_id)
        if include_inactive or active:
            out.append(candidate)
    return out


def _extract_template_ops(
    section: Any,
    include_inactive: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> List[str]:
    # Template sections are the graph contract. The lowerer should consume the
    # declared operations exactly as written here; future branching/routing
    # support should surface as explicit template ops/subgraphs rather than
    # family-specific conditionals in the lowerer.
    return [
        item["op"]
        for item in _normalize_template_op_items(
            section, include_inactive=include_inactive, config=config
        )
    ]
