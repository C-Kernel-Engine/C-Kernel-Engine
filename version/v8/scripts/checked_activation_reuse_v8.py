"""Assign shared storage to dead intermediates in a checked straight-line entry."""

from collections import defaultdict
import heapq
import re


def _aligned(size):
    return (size + 63) & ~63


def compact_activations(layout, call_ir, graph, preserve):
    """Compact a region arena using resolved native argument lifetimes.

    Only opt-in callers may forgo inspection of dead intermediates. An output
    and an input to the same call always interfere, even at last use.
    """
    entry = graph["native_entry"]
    memory = layout["memory"]
    if (graph.get("checked_native_entry") is not True
            or set(entry) != {"function", "params", "arena"}
            or [p["c_type"] for p in entry["params"]] != ["uint8_t *", "size_t"]
            or graph.get("execution_exports") or memory["arena"]["mode"] != "region"
            or any((call_ir.get("runtime_extent_contract") or {}).values())):
        raise ValueError("activation reuse requires one fixed checked arena entry")
    activations = memory["activations"]
    slots = {row["name"]: row for row in activations["buffers"]}
    if set(preserve) - slots.keys():
        raise ValueError("unknown preserved activation")
    names_by_macro = {row["define"]: name for name, row in slots.items()}
    if len(names_by_macro) != len(slots):
        raise ValueError("ambiguous activation macros")
    reads, writes = defaultdict(set), defaultdict(set)
    excluded = set(preserve)
    for i, op in enumerate(call_ir["operations"]):
        if not op.get("returns_status") or not op.get("template_op_id"):
            raise ValueError("activation reuse requires checked operations with declared provenance")
        for arg in op["args"]:
            name = arg.get("buffer_ref")
            macros = re.findall(r"\bA_[A-Z0-9_]+\b", arg["expr"])
            bound = {names_by_macro[macro] for macro in macros if macro in names_by_macro}
            if bound and bound != {name}:
                raise ValueError("activation reuse requires traceable buffer bindings")
            if name not in slots:
                if "model->bump" in arg["expr"] and "weight_ref" not in arg:
                    raise ValueError("activation reuse cannot relocate this arena argument")
                continue
            source = arg["source"].partition(":")[0]
            if source not in {"activation", "output"} or macros != [slots[name]["define"]]:
                excluded.add(name)
            elif not re.fullmatch(r"\([^()]*\)\(model->bump \+ " + slots[name]["define"] + r"\)", arg["expr"]):
                excluded.add(name)
            access = writes if source == "output" else reads
            access[name].add(i)

    intervals = {}
    for name in graph["activation_buffers"]:
        slot = slots[name]
        if (name in excluded or slot["lifetime"] != "call" or slot.get("layer_stride_bytes")
                or len(writes[name]) != 1 or not reads[name]):
            continue
        first = min(writes[name])
        if first < min(reads[name]):
            intervals[name] = (first, max(reads[name]))

    arena = memory["arena"]
    before = arena["total_size"]
    base = arena["activations_base"]
    cursor = 0

    def place(name, offset):
        slots[name]["offset"] = offset
        slots[name]["abs_offset"] = base + offset

    for name in slots:
        if name not in intervals:
            place(name, cursor)
            cursor += _aligned(slots[name]["size"])

    active, free = [], []
    for name in sorted(intervals, key=lambda name: (*intervals[name], name)):
        first, last = intervals[name]
        required = _aligned(slots[name]["size"])
        while active and active[0][0] < first:
            _, capacity, offset = heapq.heappop(active)
            free.append((capacity, offset))
        block = min((block for block in free if block[0] >= required), default=None)
        if block is None:
            capacity, offset = required, cursor
            cursor += required
        else:
            capacity, offset = block
            free.remove(block)
        place(name, offset)
        heapq.heappush(active, (last, capacity, offset))

    activations["size"] = cursor
    arena["total_size"] = base + cursor
    memory["activation_reuse"] = {
        "original_arena_bytes": before,
        "ephemeral": sorted(intervals),
    }
