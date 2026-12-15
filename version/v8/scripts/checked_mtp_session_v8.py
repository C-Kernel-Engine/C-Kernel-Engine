"""Bind generated draft and prefix entries through authenticated execution ports."""
import ctypes as C

from version.v8.scripts.build_markov_mtp_v8 import prefix_graph
from version.v8.scripts.checked_execution_exports_v8 import load_exports
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


class _State(C.Structure):
    # ck_mtp_session_v1 in include/ck_mtp_session.h
    _fields_ = [(name, C.c_void_p) for name in ("draft", "block", "verify")] + [
        (name, C.c_size_t) for name in (
            "block_bytes", "verify_bytes", "width", "vocab", "capacity", "steps",
            "anchor", "predecessor", "feedback", "candidate", "target", "packet", "accepted", "bonus",
            "position", "pending", "verified",
        )
    ]


def bridge_offsets(draft, verifier, width, vocab, steps):
    """The feedback edge is FP32. Only candidate IDs cross to the BF16 target verifier."""
    arena = [dict(c_type="uint8_t *", name="arena"), dict(c_type="size_t", name="arena_bytes")]
    if (draft["entry_parameters"] != arena + [dict(c_type="size_t", name="position")]
            or verifier["entry_parameters"] != arena or verifier["entries"]["verify"] != "ck_greedy_prefix"):
        raise ValueError("incompatible MTP entry signature")
    offsets = {}
    for entry, role, dtype, shape, written in (
        (draft, "anchor", "i32", [1], False),
        (draft, "predecessor", "fp32", [1, width], False),
        (draft, "feedback", "fp32", [1, width], True),
        (draft, "candidate", "i32", [1], True),
        (verifier, "target", "bf16", [steps + 1, vocab], False),
        (verifier, "packet", "i32", [steps + 1], False),
        (verifier, "accepted", "i32", [1], True),
        (verifier, "bonus", "i32", [1], True),
    ):
        port = entry["ports"][role]
        function = entry["entries"]["draft" if entry is draft else "verify"]
        if (port["shape"] != shape or port["dtype"] != dtype or
                (port["buffer"] in entry["entry_writes"][function]) != written):
            raise ValueError(f"incompatible MTP bridge port {role}")
        offsets[role] = port["offset"]
    return offsets


def _native_array(values):
    """Keep aligned contiguous input storage alive for a synchronous native call."""
    if values.flags.c_contiguous and values.flags.aligned:
        return values
    return values.copy(order="C")


class NativeDraftSession:
    """One session per arena pair. The host serializes access and supplies target states."""

    def __init__(self, directory, block_lib, block_arena, width, vocab, capacity, steps):
        folder = directory / "verify"
        folder.mkdir()
        graph = prefix_graph(vocab, steps)
        calls = {
            "capabilities": (C.c_uint, []),
            "advance": (C.c_int, [C.c_int32, C.c_void_p, C.c_size_t]),
            "propose": (C.c_int, [C.c_int32, C.c_void_p, C.c_size_t, C.c_size_t]),
            "verify": (C.c_int, [C.c_void_p, C.c_size_t]),
            "commit": (C.c_int, [C.c_size_t, C.c_void_p, C.c_size_t]),
            "cancel": (None, []),
        }
        _, arena, self.view, lib = compile_checked_weight_graph(
            folder, graph.circuit, {}, {}, source_config=graph.config,
            runtime_sources=("src/runtime/checked_mtp_session.c",),
            extra_exports=tuple(f"ck_mtp_{op}_v1" for op in calls))
        draft = load_exports(directory / "block", block_lib)
        verifier = load_exports(folder, lib)
        if draft["arena_bytes"] != len(block_arena) or verifier["arena_bytes"] != len(arena):
            raise ValueError("MTP arena size disagreement")
        self._owners = block_lib, block_arena, lib, arena
        self.state = _State(
            draft=C.cast(getattr(block_lib, draft["entries"]["draft"]), C.c_void_p),
            block=C.addressof(block_arena), verify=C.addressof(arena),
            block_bytes=len(block_arena), verify_bytes=len(arena),
            width=width, vocab=vocab, capacity=capacity, steps=steps,
            **bridge_offsets(draft, verifier, width, vocab, steps))
        self._calls = {}
        for name, (result, args) in calls.items():
            fn = getattr(lib, f"ck_mtp_{name}_v1")
            fn.argtypes = [C.POINTER(_State), *args]
            fn.restype = result
            self._calls[name] = fn
        if len(self.capabilities()) != 3:
            raise ValueError("invalid native MTP bindings")
        self._candidate = C.c_int32.from_buffer(block_arena, self.state.candidate)

    def capabilities(self):
        mask = self._calls["capabilities"](self.state)
        return tuple(name for bit, name in enumerate(("draft", "greedy_verify", "draft_transaction"))
                     if mask & (1 << bit))

    def _call(self, name, *args):
        if self._calls[name](self.state, *args):
            raise ValueError(f"native MTP {name} failed")

    def _input(self, name, token, hidden, *extra):
        if (type(token) is not int or not 0 <= token < self.state.vocab
                or hidden.shape != (self.state.width,) or hidden.dtype != "float32"):
            raise ValueError("invalid token or predecessor")
        x = _native_array(hidden)
        self._call(name, token, x.ctypes.data, x.size, *extra)

    def advance(self, token, hidden):
        self._input("advance", token, hidden)
        return self._candidate.value

    def propose(self, anchor, hidden, count):
        if type(count) is not int or not 1 <= count <= self.state.steps:
            raise ValueError("invalid draft count")
        self._input("propose", anchor, hidden, count)
        return tuple(self.view("packet", "int32")[1:count+1].tolist())

    def verify(self, target):
        if target.dtype != "uint16" or target.shape != (self.state.pending+1, self.state.vocab):
            raise ValueError("expected one BF16 target row per candidate plus one")
        x = _native_array(target)
        self._call("verify", x.ctypes.data, x.size)
        return tuple(self.view("packet", "int32")[:self.state.verified].tolist())

    def commit(self, consumed, rows):
        if (type(consumed) is not int or not 1 <= consumed <= self.state.steps+1
                or rows.dtype != "float32" or rows.shape != (consumed-1, self.state.width)):
            raise ValueError("invalid consumed count or target predecessors")
        x = _native_array(rows)
        self._call("commit", consumed, x.ctypes.data, x.size)

    def cancel(self):
        self._call("cancel")
