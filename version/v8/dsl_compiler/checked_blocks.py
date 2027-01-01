"""Traversal for static checked circuits shared by composition and training."""

from version.v8.scripts.template_operation_normalization_v8 import _template_item_is_active

STAGES = ("header", "body", "footer")


def ordered_blocks(circuit):
    """Follow declared order, never JSON object insertion order."""
    blocks = circuit["block_types"]
    sequence = circuit["sequence"]
    if (not isinstance(blocks, dict) or not isinstance(sequence, list) or not sequence
            or not all(isinstance(name, str) and name for name in sequence)
            or len(sequence) != len(blocks) or set(sequence) != set(blocks)):
        raise ValueError("checked sequence must name every block exactly once")
    for name in sequence:
        block = blocks[name]
        if not isinstance(block, dict) or block.get("sequence", list(STAGES)) != list(STAGES):
            raise ValueError(f"{name}: expected header, body, footer in execution order")
        body = block.get("body", {})
        if (not isinstance(body, dict) or body.get("type", "dense") != "dense"
                or body.get("ops_by_kind") or block.get("layers_from_config")):
            raise ValueError(f"{name}: expected static dense block")
        phases = (block.get("header", []), body.get("ops", []), block.get("footer", []))
        if any(not isinstance(ops, list) for ops in phases) or not any(phases):
            raise ValueError(f"{name}: invalid or empty checked block")
        # The training adapter has no runtime dispatch or configuration pass.
        # Never silently train a path that the inference compiler could skip.
        for item in (block, body, *(op for stage in phases for op in stage)):
            if not isinstance(item, dict) or "when" in item or not _template_item_is_active(item):
                raise ValueError(f"{name}: expected unconditional active operations")
        yield name, phases
