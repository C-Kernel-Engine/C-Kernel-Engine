"""Independent checks for the two allocation paths used by checkpoint replays."""

import hashlib


def extent(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid byte extent {value!r}")
    return value


def audit_regions(layout, actual_bytes=None):
    """These decoders declare disjoint, fixed regions without lifetime aliasing."""
    memory = layout["memory"]
    arena = memory["arena"]
    total = extent(arena["total_size"])
    base = extent(arena["weights_base"])
    activations = extent(arena["activations_base"])
    if arena["mode"] != "region" or memory["weights"]["base_offset"] != base:
        raise ValueError("unexpected arena layout")
    if actual_bytes is not None and total != actual_bytes:
        raise ValueError("arena allocation differs from the plan")
    evidence = {"arena_bytes": total}
    for key, entries, start, end in (
        ("weights", "entries", base, activations),
        ("activations", "buffers", activations, total),
    ):
        region = memory[key]
        size = extent(region["size"])
        if not region[entries] or start + size > end:
            raise ValueError(f"empty or oversized {key} region")
        cursor = 0
        for row in sorted(region[entries], key=lambda r: extent(r["offset"])):
            offset = row["offset"]
            length = extent(row["size"])
            if (
                not length
                or offset < cursor
                or offset + length > size
                or extent(row["abs_offset"]) != start + offset
            ):
                raise ValueError(
                    f"invalid or overlapping {key} range for {row['name']}"
                )
            cursor = offset + length
        evidence[key] = {"count": len(region[entries]), "bytes": size}
    validation = layout.get("validation", {})
    if "activation_memory" in validation:
        audit_writes(memory["activations"], validation["activation_memory"])
    return evidence


def audit_writes(region, plan):
    """Recompute available capacity from the allocation, independently of write metadata."""
    buffers = {row["name"]: row["size"] for row in region["buffers"]}
    if (
        plan["status"] != "PASS"
        or not plan["writes"]
        or len(buffers) != len(region["buffers"])
        or extent(plan["activation_buffer_count"]) != len(buffers)
        or extent(plan["arena_bytes"]) != region["size"]
    ):
        raise ValueError("inconsistent activation plan")
    for write in plan["writes"]:
        name = write["buffer"]
        required = extent(write["required_bytes"])
        available = extent(write["available_bytes"])
        start = extent(write["relative_offset"])
        if not 0 < required <= available or start + available != buffers.get(name):
            raise ValueError(f"write disagrees with allocation for {name}")


class Guarded:
    """Guard a caller-owned C buffer without filling its potentially large payload."""

    def __init__(self, size):
        import numpy as np

        self.storage = np.empty(size + 128, dtype=np.uint8)
        self.storage[:64] = 0xA5
        self.storage[-64:] = 0x5A
        self.data = self.storage[64:-64]

    def check(self):
        if (
            not (self.storage[:64] == 0xA5).all()
            or not (self.storage[-64:] == 0x5A).all()
        ):
            raise ValueError("generated C crossed caller buffer boundary")


class SavedLayers:
    """Hash each complete saved layer when produced and immediately before its reverse call."""

    def __init__(self, tape, layers, stride):
        if not 0 < layers * stride <= len(tape):
            raise ValueError("invalid saved activation extent")
        self.tape = memoryview(tape).cast("B")
        self.layers, self.stride = layers, stride
        self.saved = {}
        self.verified = 0

    def event(self, layer, slot):
        if slot not in (-1, -4) or (slot == -4 and layer == self.layers):
            return
        if not 0 <= layer < self.layers:
            raise ValueError("invalid saved layer")
        start = layer * self.stride
        digest = hashlib.sha256(self.tape[start : start + self.stride]).digest()
        if slot == -1:
            if layer != len(self.saved) or self.verified:
                raise ValueError("unexpected forward order")
            self.saved[layer] = digest
        else:
            if (
                layer != self.layers - self.verified - 1
                or self.saved.pop(layer, None) != digest
            ):
                raise ValueError(
                    f"missing, overwritten or out-of-order activation at layer {layer}"
                )
            self.verified += 1

    def finish(self):
        if self.saved or self.verified != self.layers:
            raise ValueError("incomplete activation lifetime evidence")
        return {
            "verified_layers": self.verified,
            "bytes_per_layer": self.stride,
            "saved_bytes": self.stride * self.layers,
        }
