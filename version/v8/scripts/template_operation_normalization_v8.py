"""Normalize ordered circuit operations and evaluate their declared conditions."""

import copy
from typing import Any, Dict, List, Optional


def _template_item_is_active(
    item: Dict[str, Any], config: Optional[Dict[str, Any]] = None
) -> bool:
    lowering = item.get("lowering") if isinstance(item.get("lowering"), dict) else {}
    enabled = lowering.get("enabled")
    if enabled is False:
        return False
    status = str(item.get("status", "active") or "active").strip().lower()
    if status in {"planned", "disabled", "metadata_only"}:
        return False
    condition = item.get("when")
    if condition is None or config is None:
        return True
    if not isinstance(condition, dict) or not isinstance(condition.get("config_key"), str):
        raise RuntimeError(
            "HARD CIRCUIT CONDITION FAULT: template op 'when' requires config_key "
            "and exactly one of equals/not_equals/in/not_in."
        )
    predicates = [
        name for name in ("equals", "not_equals", "in", "not_in")
        if name in condition
    ]
    if len(predicates) != 1:
        raise RuntimeError(
            "HARD CIRCUIT CONDITION FAULT: template op 'when' requires exactly one "
            "of equals/not_equals/in/not_in."
        )
    current: Any = config
    for part in condition["config_key"].split("."):
        if not isinstance(current, dict) or part not in current:
            current = None
            break
        current = current[part]
    predicate = predicates[0]
    if predicate in {"in", "not_in"}:
        choices = condition[predicate]
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(
                "HARD CIRCUIT CONDITION FAULT: template op 'when' in/not_in "
                "requires a nonempty list."
            )
        matched = current in choices
        return matched if predicate == "in" else not matched
    return current == condition[predicate] if predicate == "equals" else current != condition[predicate]


def _normalize_template_op_items(
    section: Any,
    include_inactive: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(section, list):
        return out
    for item in section:
        if isinstance(item, str):
            candidate = {"op": item}
        elif isinstance(item, dict):
            candidate = copy.deepcopy(item)
        else:
            continue
        op = candidate.get("op")
        if not isinstance(op, str) or not op:
            continue
        if include_inactive or _template_item_is_active(candidate, config):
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
