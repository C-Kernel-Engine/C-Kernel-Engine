"""Byte-budgeted checkpoint cache for serialized HTTP execution.

Only exact rendered token prefixes are reusable. Snapshots contain native
sequence state, not logits or request sampling state. A prepared entry becomes
visible only after its request succeeds; cancellation discards it.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from math import lcm
from threading import Lock
from uuid import uuid4
from time import monotonic
from typing import Any, Callable

from .session_v8 import (
    CK_SESSION_REQUEST_CONTINUE_STATE,
    CK_SESSION_REQUEST_RAW_PROMPT,
    CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION,
    SessionError,
    SequenceCheckpointV8,
)


@dataclass(frozen=True)
class PreparedPrefix:
    prompt: str
    flags: int
    input_tokens: int
    reused_tokens: int
    suffix_tokens: int
    save_seconds: float
    restore_seconds: float
    candidate: tuple[tuple[int, ...], SequenceCheckpointV8] | None = None
    prompt_ids: tuple[int, ...] | None = None
    owner_key: str = "anonymous"
    request_id: str = ""


class ExactPrefixCheckpointCache:
    """One checkpoint per owner; caller serializes it with native work."""

    def __init__(self, session: Any, *, max_bytes: int, identity: str) -> None:
        if type(max_bytes) is not int or max_bytes <= 0 or not identity:
            raise ValueError("prefix cache requires a positive byte budget and identity")
        minimum, alignment, group = session.prefill_contract()
        size, snapshot_alignment = session.checkpoint_requirements()
        allocation_bytes = size + snapshot_alignment
        if allocation_bytes > max_bytes:
            raise ValueError(f"prefix checkpoint needs {allocation_bytes} bytes; budget is {max_bytes}")
        self.session = session
        self.identity = identity
        self.minimum = minimum
        self.step = lcm(alignment, group)
        self.size = size
        self.allocation_bytes = allocation_bytes
        self.snapshot_alignment = snapshot_alignment
        self.max_bytes = max_bytes
        self._entries: OrderedDict[
            str, tuple[tuple[int, ...], SequenceCheckpointV8]
        ] = OrderedDict()
        self._entry_request_ids: dict[str, str] = {}
        self._reserved_bytes = 0
        self.hits = 0
        self.misses = 0

    @property
    def bytes_used(self) -> int:
        return self.allocation_bytes * len(self._entries) + self._reserved_bytes

    def clear(self) -> None:
        self._entries.clear()
        self._entry_request_ids.clear()

    def discard(self, owner_key: str, *, request_id: str | None = None) -> None:
        """Drop an entry when delivery later observes cancellation."""
        if request_id is not None and self._entry_request_ids.get(owner_key) != request_id:
            return
        self._entries.pop(owner_key, None)
        self._entry_request_ids.pop(owner_key, None)

    def prepare(self, prompt: str, *, output_tokens: int, flags: int,
                owner_key: str = "anonymous",
                request_id: str = "",
                cancelled: Callable[[], bool] | None = None) -> PreparedPrefix:
        if not owner_key:
            raise ValueError("prefix cache owner key is empty")
        ids = self.session.encode_ids(prompt)
        if cancelled is not None and cancelled():
            raise SessionError(-9, "request cancelled before prefix preparation")
        ordinary = PreparedPrefix(prompt, flags, len(ids), 0, len(ids), 0.0, 0.0,
                                  owner_key=owner_key, request_id=request_id)
        if (not flags & CK_SESSION_REQUEST_RAW_PROMPT or output_tokens < 1 or
                len(ids) + output_tokens > self.session.context_length):
            self.misses += 1
            return ordinary
        # Leave a bounded suffix outside a snapshot. Harnesses may
        # revise trailing prompt items (for example, removing a first-turn
        # reminder) before appending a tool result. Exact ID comparison still
        # decides whether the checkpoint is reusable. Keep at least two IDs
        # for generation because snapshots contain no logits.
        latest = ((len(ids) - 2) // self.step) * self.step
        earliest = ((self.minimum + self.step - 1) // self.step) * self.step
        tail = min(1024, max(2, len(ids) // 4))
        target = ((len(ids) - tail) // self.step) * self.step
        cut = max(earliest, min(latest, target))
        reused = 0
        restore_seconds = 0.0
        snapshot = None
        entry = self._entries.get(owner_key)
        if entry is not None:
            prefix, snapshot = entry
            if len(ids) > len(prefix) and tuple(ids[:len(prefix)]) == prefix:
                suffix_ids = ids[len(prefix):]
                if cancelled is not None and cancelled():
                    raise SessionError(-9, "request cancelled before checkpoint restore")
                started = monotonic()
                try:
                    self.session.checkpoint_restore(snapshot)
                except SessionError as exc:
                    self.discard(owner_key)
                    if exc.status not in (-1, -5):
                        raise
                    self.misses += 1
                    return ordinary
                if cancelled is not None and cancelled():
                    raise SessionError(-9, "request cancelled after checkpoint restore")
                reused = len(prefix)
                restore_seconds = monotonic() - started
                # Amortize full-state copies. Small edits can continue from
                # the same snapshot until another bounded tail accumulates.
                if cut - reused < max(self.step, tail):
                    self.hits += 1
                    self._entries.move_to_end(owner_key)
                    return PreparedPrefix(
                        "", flags | CK_SESSION_REQUEST_CONTINUE_STATE |
                        CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION,
                        len(ids), reused, len(suffix_ids), 0.0,
                        restore_seconds, prompt_ids=tuple(suffix_ids),
                        owner_key=owner_key, request_id=request_id)
                # Transfer this allocation into the pending reservation.
                # A failed in-place save must never leave a published entry.
                self.discard(owner_key)
            else:
                snapshot = None
        entry = None
        if latest < earliest:
            self.misses += 1
            return ordinary
        suffix_ids = ids[cut:]
        # Evict before constructing the candidate. Counting only committed
        # entries permits two full snapshots to coexist at a one-entry budget.
        while self._entries and self.bytes_used + self.allocation_bytes > self.max_bytes:
            self.discard(next(iter(self._entries)))
        self._reserved_bytes += self.allocation_bytes
        try:
            if cancelled is not None and cancelled():
                raise SessionError(-9, "request cancelled before prefix prefill")
            reserve = len(suffix_ids) + output_tokens
            if reused:
                candidate = snapshot
                self.session.prefill_ids(ids[reused:cut], reserved_tokens=reserve,
                                         continue_state=True)
            else:
                candidate = SequenceCheckpointV8(self.size, self.snapshot_alignment)
                self.session.prefill_ids(ids[:cut], reserved_tokens=reserve)
            if cancelled is not None and cancelled():
                raise SessionError(-9, "request cancelled after prefix prefill")
            started = monotonic()
            self.session.checkpoint_save(candidate)
            if cancelled is not None and cancelled():
                raise SessionError(-9, "request cancelled after checkpoint save")
        except SessionError as exc:
            self._reserved_bytes -= self.allocation_bytes
            if exc.status == -9:
                raise
            if exc.status not in (-1, -5):
                raise
            self.misses += 1
            return ordinary
        except BaseException:
            self._reserved_bytes -= self.allocation_bytes
            raise
        save_seconds = monotonic() - started
        if reused:
            self.hits += 1
        else:
            self.misses += 1
        return PreparedPrefix(
            "", flags | CK_SESSION_REQUEST_CONTINUE_STATE |
            CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION,
            len(ids), reused, len(ids) - reused, save_seconds, restore_seconds,
            (tuple(ids[:cut]), candidate), tuple(suffix_ids), owner_key,
            request_id)

    def settle(self, prepared: PreparedPrefix | None, *, success: bool) -> None:
        if prepared is not None and prepared.candidate is not None:
            self._reserved_bytes -= self.allocation_bytes
        if not success:
            if prepared is not None:
                self.discard(prepared.owner_key)
        elif prepared is not None and prepared.candidate is not None:
            self.discard(prepared.owner_key)
            self._entries[prepared.owner_key] = prepared.candidate
            self._entry_request_ids[prepared.owner_key] = prepared.request_id


@dataclass(frozen=True)
class _ResidentState:
    session_id: str
    slot: int
    request_id: str
    generation: int
    tokens: tuple[int, ...]


class ResidentPrefix:
    """One serialized text session. Only the exact active boundary is restorable."""

    def __init__(self, session, slots=1, budget=0):
        if slots not in (1, 2, 3) or budget < 0:
            raise ValueError("invalid resident slots or budget")
        self.session = session
        if hasattr(session, "lib") and not hasattr(session.lib, "ck_session_v8_generate_resident_ids"):
            raise ValueError("resident state requires a rebuilt ck-session-v8")
        self.slots = slots
        self.extra_bytes = session.enable_resident_slots(slots, budget) if slots > 1 else 0
        self._states = OrderedDict()
        # Delivery cancellation can arrive after the inference lease was released.
        self._lock = Lock()

    def discard(self, owner_key, *, request_id=None):
        with self._lock:
            state = self._states.get(owner_key)
            if state and (request_id is None or request_id == state.request_id):
                del self._states[owner_key]

    def generate(self, prompt, *, owner_key, request_id, prompt_ids, flags, cancelled, **kwargs):
        if not owner_key or not request_id or not flags & CK_SESSION_REQUEST_RAW_PROMPT:
            raise SessionError(-1, "resident state requires an owner and rendered text")
        started = monotonic()
        ids = tuple(prompt_ids if prompt_ids is not None else self.session.encode_ids(prompt))
        if not ids or len(ids) + kwargs["max_tokens"] > self.session.context_length:
            raise SessionError(-1, "resident input outside context")
        if cancelled():
            raise SessionError(-9, "resident request cancelled")
        with self._lock:
            # Invalidate before mutation. The caller holds the native execution lease.
            prior = self._states.pop(owner_key, None)
            evicted = False
            if prior:
                slot = prior.slot
            elif len(self._states) == self.slots:
                slot = self._states.popitem(last=False)[1].slot
                evicted = True
            else:
                occupied = {s.slot for s in self._states.values()}
                slot = next(i for i in range(self.slots) if i not in occupied)
        session_id = prior.session_id if prior else uuid4().hex
        history = prior.tokens if prior else ()
        common = next((i for i, (a, b) in enumerate(zip(ids, history)) if a != b),
                      min(len(ids), len(history)))
        # No logits snapshot, no recurrent truncation, no speculative partial match.
        reused = len(history) if common == len(history) < len(ids) else 0
        suffix = ids[reused:]
        generation = prior.generation if reused else 0
        if reused:
            flags |= CK_SESSION_REQUEST_CONTINUE_STATE
        preparation_ms = (monotonic() - started) * 1000
        result = self.session.generate(
            None, "", flags=flags | CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION,
            prompt_ids=suffix, resident=(generation, reused, slot), **kwargs)
        receipt = result.pop("_resident", None)
        position = bridge = committed = 0
        if result["stop_reason"] in (1, 2, 4) and not cancelled():
            if receipt is None:
                raise SessionError(-6, "missing resident state receipt")
            epoch, position, bridge, evaluated = receipt
            committed = len(evaluated)
            if (not epoch or position != len(ids) + committed or not 0 <= bridge <= len(suffix) or
                    result["prompt_tokens"] != len(suffix) or
                    not 0 <= committed <= result["generated_tokens"]):
                raise SessionError(-6, "inconsistent resident state receipt")
            with self._lock:
                if not cancelled():
                    self._states[owner_key] = _ResidentState(
                        session_id, slot, request_id, epoch, ids + evaluated)
        result["prompt_tokens"] = len(ids)
        result["prefix_cache"] = {
            "mode": "resident", "request_id": request_id, "session_id": session_id,
            "decision": ("extend" if reused else "cold" if not prior else
                         "no_new_rows" if common == len(history) == len(ids) else "history_changed"),
            "previous_request_id": prior.request_id if prior else None,
            "slot": slot, "evicted": evicted,
            "previous_committed_tokens": len(history), "matching_tokens": common,
            "reused_tokens": reused, "suffix_tokens": len(suffix),
            "replayed_tokens": common - reused, "decode_prompt_rows": bridge,
            "committed_tokens": position, "committed_generated_tokens": committed,
            "preparation_ms": preparation_ms, "save_ms": 0.0, "restore_ms": 0.0,
        }
        return result
