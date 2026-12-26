"""Native v8 session boundary for ``server/``.

Ports the ``ctypes`` binding from ``version/v8/scripts/ck_serve_v8.py`` so the
HTTP layer can own one loaded CKE runtime without importing the scripts tree.

Duck-typed surface used by the live app factory (``server/live.py``):

  session.generate(system, user, *, max_tokens, temperature, top_p,
                   on_token, flags=0, stop_on_text=(), stop_at_eos=False) -> dict
  session.count_tokens(text) -> int
  session.cancel() -> None
  session.close() -> None

``SessionV8.open`` is the only constructor that touches the native library
(``build/libck_session_v8.so``, built via ``make ck-session-v8``). Most HTTP
tests inject a fake session; the batch binding test exercises this ctypes path
against a compiled fake generated model.

``enable_batch2`` is an opt-in token/logit boundary for a future coordinated
worker. It does not admit concurrent HTTP requests or perform sampling.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = PROJECT_ROOT / "build"
SESSION_LIB_PATH = BUILD_DIR / "libck_session_v8.so"

CK_SESSION_REQUEST_RAW_PROMPT = 1 << 0
CK_SESSION_REQUEST_CONTINUE_STATE = 1 << 3
CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION = 1 << 4

_STOP_REASON_NAMES = {
    0: "none",
    1: "eos",
    2: "token_limit",
    3: "cancelled",
    4: "callback",
    5: "runtime_error",
}

_SESSION_STATUS_NAMES: dict[int, str] = {
    0: "ok",
    -1: "invalid_argument",
    -2: "abi",
    -3: "load",
    -4: "init",
    -5: "capability",
    -6: "busy",
    -7: "runtime",
    -8: "buffer_too_small",
    -9: "cancelled",
}


class SessionError(RuntimeError):
    """Base exception for native ck_session_v8 errors."""

    def __init__(self, status: int, message: str):
        self.status = status
        self.status_name = _SESSION_STATUS_NAMES.get(status, f"unknown({status})")
        super().__init__(message)


class SessionBusyError(SessionError):
    """Native session already has an active generate request (status -6)."""


_SESSION_STATUS_EXCEPTIONS: dict[int, type[SessionError]] = {
    -6: SessionBusyError,
}


class _Config(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("model_library_path", ctypes.c_char_p),
        ("weights_path", ctypes.c_char_p),
        ("manifest_path", ctypes.c_char_p),
        ("context_length", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("required_capabilities", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 8),
    ]


class _GenerateRequest(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("system_text", ctypes.c_char_p),
        ("user_text", ctypes.c_char_p),
        ("max_tokens", ctypes.c_int32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64 * 8),
    ]


class _Resident(ctypes.Structure):
    _fields_ = [("generation", ctypes.c_uint64), ("position", ctypes.c_int32),
                ("decode_rows", ctypes.c_int32), ("slot", ctypes.c_uint32)]


class _GenerateResult(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("prompt_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("stop_reason", ctypes.c_int32),
        ("reserved0", ctypes.c_int32),
        ("prefill_time_ms", ctypes.c_double),
        ("decode_time_ms", ctypes.c_double),
        ("reserved", ctypes.c_uint64 * 8),
    ]


class _VisualInput(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
        ("tokens_before", ctypes.POINTER(ctypes.c_int32)),
        ("tokens_before_count", ctypes.c_int32),
        ("prefix", ctypes.POINTER(ctypes.c_float)),
        ("prefix_float_count", ctypes.c_uint64),
        ("prefix_tokens", ctypes.c_int32), ("prefix_width", ctypes.c_int32),
        ("grid_x", ctypes.c_int32), ("grid_y", ctypes.c_int32),
        ("text_position", ctypes.c_int32),
        ("tokens_after", ctypes.POINTER(ctypes.c_int32)),
        ("tokens_after_count", ctypes.c_int32),
    ]


class _Progress(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("request_serial", ctypes.c_uint64),
        ("phase", ctypes.c_int32),
        ("completed_layers", ctypes.c_int32),
        ("total_layers", ctypes.c_int32),
        ("chunk_tokens", ctypes.c_int32),
        ("chunk_start_position", ctypes.c_int32),
    ]


_PROGRESS_PHASES = {0: "idle", 1: "prefill", 2: "decode", 3: "complete"}


class _ModelDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint64), ("artifact_role", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32), ("context_length", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("encoder_memory_tokens", ctypes.c_int32),
        ("encoder_memory_dim", ctypes.c_int32),
        ("primary_input_tokens", ctypes.c_int32),
        ("primary_input_dim", ctypes.c_int32),
        ("reserved", ctypes.c_uint64 * 8),
    ]


_BATCH_ABI = {
    "ck_session_v8_get_model_descriptor": (
        [ctypes.c_void_p, ctypes.POINTER(_ModelDescriptor), ctypes.c_size_t],
        ctypes.c_int),
    "ck_session_v8_batch2_enable": (
        [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)],
        ctypes.c_int),
    "ck_session_v8_batch2_prefill": (
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32),
         ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
         ctypes.POINTER(ctypes.c_uint64)], ctypes.c_int),
    "ck_session_v8_batch2_step": (
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
         ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
         ctypes.POINTER(ctypes.c_uint32)], ctypes.c_int),
    "ck_session_v8_batch2_reset_slot": (
        [ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
    "ck_session_v8_batch2_position": (
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32)],
        ctypes.c_int),
    "ck_session_v8_batch2_request_cancel": (
        [ctypes.c_void_p, ctypes.c_uint64], None),
}

_STAGED_PREFILL_ABI = {
    "ck_session_v8_batch2_prefill_begin": (
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32,
         ctypes.POINTER(ctypes.c_uint64)], ctypes.c_int),
    "ck_session_v8_batch2_prefill_append": (
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
         ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
         ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32)], ctypes.c_int),
}

_MIXED_STEP_ABI = {
    "ck_session_v8_batch2_mixed_step": (
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
         ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32,
         ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
         ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32)],
        ctypes.c_int),
}


def _configure_batch_abi(lib: Any) -> None:
    try:
        for name, (argtypes, restype) in _BATCH_ABI.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
    except AttributeError as exc:
        raise SessionError(-5, "loaded session library lacks the batch2 ABI") from exc


def _configure_staged_prefill_abi(lib: Any) -> None:
    try:
        for name, (argtypes, restype) in _STAGED_PREFILL_ABI.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
    except AttributeError as exc:
        raise SessionError(-5, "loaded session library lacks staged prefill") from exc


def _configure_mixed_step_abi(lib: Any) -> None:
    try:
        for name, (argtypes, restype) in _MIXED_STEP_ABI.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
    except AttributeError as exc:
        raise SessionError(-5, "loaded session library lacks mixed batch2 step") from exc


_TOKEN_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_int32,
)


def _configure_abi(lib: Any, name: str) -> None:
    fn = getattr(lib, name)
    if name == "ck_session_v8_open":
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    elif name == "ck_session_v8_format_chat":
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
                       ctypes.POINTER(ctypes.c_char), ctypes.c_int32]
    elif name in ("ck_session_v8_encode", "ck_session_v8_encode_prompt_ids"):
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
    elif name == "ck_session_v8_decode":
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
                       ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32]
    elif name == "ck_session_v8_get_stop_token_ids":
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
    elif name == "ck_session_v8_generate":
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_GenerateResult),
        ]
    elif name == "ck_session_v8_generate_visual":
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.POINTER(_VisualInput), ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.POINTER(_GenerateResult)]
    elif name in ("ck_session_v8_generate_ids", "ck_session_v8_generate_resident_ids"):
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
                       ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.POINTER(_GenerateResult)]
        if name == "ck_session_v8_generate_resident_ids":
            fn.argtypes = [*fn.argtypes, ctypes.POINTER(_Resident)]
    elif name == "ck_session_v8_get_progress":
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Progress)]
    elif name == "ck_session_v8_prefill_ids":
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
                       ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32]
    elif name == "ck_session_v8_prefill_contract":
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
                       ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    elif name == "ck_session_v8_checkpoint_requirements":
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                       ctypes.POINTER(ctypes.c_size_t)]
    elif name in ("ck_session_v8_checkpoint_save", "ck_session_v8_checkpoint_restore"):
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    elif name in ("ck_session_v8_cancel", "ck_session_v8_close"):
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p]
    elif name == "ck_session_v8_last_error":
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_void_p]


def _last_error(lib: Any, session: Any) -> str:
    try:
        value = lib.ck_session_v8_last_error(session)
        return value.decode("utf-8", "replace") if value else "Unknown error occured"
    except Exception as e:
        return f"Unknown error occured during session. Error -> {e}"


def _configure_lib(lib: Any) -> None:
    for name in (
        "ck_session_v8_open",
        "ck_session_v8_encode",
        "ck_session_v8_decode",
        "ck_session_v8_generate",
        "ck_session_v8_get_progress",
        "ck_session_v8_cancel",
        "ck_session_v8_close",
        "ck_session_v8_last_error",
    ):
        _configure_abi(lib, name)
    if hasattr(lib, "ck_session_v8_format_chat"):
        _configure_abi(lib, "ck_session_v8_format_chat")
    if hasattr(lib, "ck_session_v8_encode_prompt_ids"):
        _configure_abi(lib, "ck_session_v8_encode_prompt_ids")


def _raise_native_error(lib: Any, session: Any, operation: str, status: int) -> None:
    if status == 0:
        return
    label = _SESSION_STATUS_NAMES.get(status, f"status={status}")
    detail = _last_error(lib, session)
    message = f"{operation} failed ({label})"
    if detail:
        message += f": {detail}"
    raise _SESSION_STATUS_EXCEPTIONS.get(status, SessionError)(status, message)


class Batch2SessionV8:
    """Serialized native two-slot operations; cancellation may run concurrently.

    This is a token/logit boundary. Logit arrays are reused and valid only
    until the next operation that writes that slot; copy them to retain a
    snapshot. The caller owns per-request sampling, stopping, output delivery,
    and worker lifetime. It must join in-flight cancellation calls before
    closing the parent session.
    """

    def __init__(self, parent: "SessionV8", vocab_size: int,
                 required_bytes: int, native_required_bytes: int):
        self.parent = parent
        self.vocab_size = vocab_size
        self.required_bytes = required_bytes
        self.native_required_bytes = native_required_bytes
        self._logits = ((ctypes.c_float * vocab_size)(),
                        (ctypes.c_float * vocab_size)())
        self._outputs = (ctypes.POINTER(ctypes.c_float) * 2)(*self._logits)

    def _call(self, name: str, *args: Any) -> None:
        with self.parent._lock:
            if self.parent.session is None:
                raise SessionError(-6, "batch2 session is closed")
            status = getattr(self.parent.lib, name)(self.parent.session, *args)
            _raise_native_error(self.parent.lib, self.parent.session, name, status)

    def _validate_tokens(self, tokens: Sequence[int], count: int) -> None:
        if len(tokens) != count or any(
            type(token) is not int or token < 0 or token >= self.vocab_size
            for token in tokens
        ):
            raise ValueError("batch2 token IDs must be integers in the loaded vocabulary")

    def prefill(self, slot: int, tokens: Sequence[int]) -> tuple[int, Any]:
        if type(slot) is not int or slot not in (0, 1) or not tokens:
            raise ValueError("prefill requires slot 0 or 1 and nonempty tokens")
        if len(tokens) > 0x7FFFFFFF:
            raise ValueError("prefill token count exceeds int32 capacity")
        self._validate_tokens(tokens, len(tokens))
        token_values = (ctypes.c_int32 * len(tokens))(*tokens)
        ticket = ctypes.c_uint64()
        self._call("ck_session_v8_batch2_prefill", slot, token_values,
                   len(tokens), self._logits[slot], ctypes.byref(ticket))
        return ticket.value, self._logits[slot]

    def begin_prefill(self, slot: int, total_tokens: int) -> int:
        if type(slot) is not int or slot not in (0, 1) or \
                type(total_tokens) is not int or not 0 < total_tokens <= 0x7FFFFFFF:
            raise ValueError("staged prefill requires a slot and positive int32 token count")
        ticket = ctypes.c_uint64()
        _configure_staged_prefill_abi(self.parent.lib)
        self._call("ck_session_v8_batch2_prefill_begin", slot, total_tokens,
                   ctypes.byref(ticket))
        return ticket.value

    def append_prefill(self, slot: int, ticket: int,
                       tokens: Sequence[int], *, prefill_phase: bool = False) -> int:
        if type(slot) is not int or slot not in (0, 1) or \
                type(ticket) is not int or ticket <= 0 or not tokens or \
                len(tokens) > 0x7FFFFFFF or type(prefill_phase) is not bool:
            raise ValueError("staged prefill requires a slot, ticket, and nonempty chunk")
        self._validate_tokens(tokens, len(tokens))
        token_values = (ctypes.c_int32 * len(tokens))(*tokens)
        consumed = ctypes.c_int32()
        _configure_staged_prefill_abi(self.parent.lib)
        name = "ck_session_v8_batch2_prefill_append"
        if prefill_phase:
            name += "_phase"
            function = getattr(self.parent.lib, name, None)
            if function is None:
                raise SessionError(-5, "loaded session library lacks phase-aware staged append")
            function.argtypes, function.restype = _STAGED_PREFILL_ABI[
                "ck_session_v8_batch2_prefill_append"]
        self._call(name, slot, ticket,
                   token_values, len(tokens), self._logits[slot], ctypes.byref(consumed))
        return consumed.value

    def staged_logits(self, slot: int) -> Any:
        """Return logits after the final staged append, until the next slot write."""
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("slot must be 0 or 1")
        return self._logits[slot]

    def step(self, tokens: tuple[int, int]) -> tuple[int, tuple[Any, Any]]:
        if len(tokens) != 2:
            raise ValueError("batch2 step requires exactly two token IDs")
        self._validate_tokens(tokens, 2)
        inputs = (ctypes.c_int32 * 2)(*tokens)
        advanced = ctypes.c_uint32()
        self._call("ck_session_v8_batch2_step", inputs, self._outputs,
                   ctypes.byref(advanced))
        return advanced.value, self._logits

    def mixed_step(self, tokens: tuple[int, int], tickets: tuple[int, int],
                   prefill_slot: int, *, prefill_phase: bool = False
                   ) -> tuple[int, int, tuple[Any, Any]]:
        """Advance two rows; optionally select the staged row's prefill phase."""
        if len(tokens) != 2 or len(tickets) != 2 or \
                type(prefill_slot) is not int or prefill_slot not in (0, 1) or \
                any(type(ticket) is not int or ticket <= 0 for ticket in tickets) or \
                type(prefill_phase) is not bool:
            raise ValueError("mixed step requires two tokens, live tickets and a prefill slot")
        self._validate_tokens(tokens, 2)
        inputs = (ctypes.c_int32 * 2)(*tokens)
        ticket_values = (ctypes.c_uint64 * 2)(*tickets)
        advanced = ctypes.c_uint32()
        consumed = ctypes.c_int32()
        name = "ck_session_v8_batch2_mixed_step"
        if prefill_phase:
            name += "_prefill_phase"
            function = getattr(self.parent.lib, name, None)
            if function is None:
                raise SessionError(-5, "loaded session library lacks phase-aware mixed step")
            function.argtypes, function.restype = _MIXED_STEP_ABI[
                "ck_session_v8_batch2_mixed_step"]
        else:
            _configure_mixed_step_abi(self.parent.lib)
        self._call(name, inputs, ticket_values,
                   prefill_slot, self._outputs, ctypes.byref(advanced),
                   ctypes.byref(consumed))
        return advanced.value, consumed.value, self._logits

    def reset_slot(self, slot: int) -> None:
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("slot must be 0 or 1")
        self._call("ck_session_v8_batch2_reset_slot", slot)

    def position(self, slot: int) -> int:
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("slot must be 0 or 1")
        position = ctypes.c_int32()
        self._call("ck_session_v8_batch2_position", slot, ctypes.byref(position))
        return position.value

    def request_cancel(self, ticket: int) -> None:
        if type(ticket) is not int or not 0 < ticket <= (1 << 63) - 1:
            raise ValueError("ticket must be a positive batch2 ticket")
        # Native cancellation is atomic and may run during a generated step.
        # Session close remains the caller's responsibility after worker join.
        if self.parent.session is None:
            raise SessionError(-6, "batch2 session is closed")
        self.parent.lib.ck_session_v8_batch2_request_cancel(
            self.parent.session, ticket)


def _detect_threads() -> int:
    try:
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
    except OSError:
        pass
    return max(1, os.cpu_count() or 1)


def _resolve_num_threads(explicit: int | None = None) -> int:
    if explicit is not None:
        if explicit < 1:
            raise ValueError("num_threads must be a positive integer")
        return explicit
    configured = os.environ.get("CK_NUM_THREADS")
    if configured is not None:
        try:
            value = int(configured)
        except ValueError as exc:
            raise ValueError("CK_NUM_THREADS must be a positive integer") from exc
        if value < 1:
            raise ValueError("CK_NUM_THREADS must be a positive integer")
        return value
    return _detect_threads()


def truncate_stop_markers(text: str, markers: Sequence[str]) -> str:
    active = [str(m) for m in (markers or ()) if str(m)]
    if not active or not text:
        return text
    lowered = text.lower()
    hits = [lowered.find(str(m).lower()) for m in active]
    hits = [i for i in hits if i != -1]
    if not hits:
        return text
    return text[: min(hits)]


# Backward-compat alias (mirrors the ck_serve_v8.py helper name).
_truncate_stop_markers = truncate_stop_markers


def _longest_marker_prefix_len(text: str, markers: Sequence[str]) -> int:
    if not markers or not text:
        return 0
    low = text.lower()
    best = 0
    for raw in markers:
        m = str(raw).lower()
        if not m:
            continue
        upper = min(len(m) - 1, len(low))
        for k in range(1, upper + 1):
            if low.endswith(m[:k]) and k > best:
                best = k
    return best


def stop_reason_name(value: Any) -> str:
    try:
        return _STOP_REASON_NAMES.get(int(value), "unknown")
    except (TypeError, ValueError):
        return "unknown"


# Legacy name (mirrors the ck_serve_v8.py helper).
_stop_reason_name = stop_reason_name


class SequenceCheckpointV8:
    """Caller-owned aligned native snapshot; no logits or sampling state."""

    __slots__ = ("storage", "address", "nbytes", "alignment")

    def __init__(self, nbytes: int, alignment: int) -> None:
        if nbytes <= 0 or alignment < 1 or alignment & (alignment - 1):
            raise ValueError("invalid checkpoint size or alignment")
        self.storage = ctypes.create_string_buffer(nbytes + alignment)
        self.address = ((ctypes.addressof(self.storage) + alignment - 1)
                        & ~(alignment - 1))
        self.nbytes = nbytes
        self.alignment = alignment


class SessionV8:
    """ctypes binding for the session ABI (one process-local model load)."""

    CK_ABI_VERSION = 1
    CK_OK = 0

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        # A progress read can overlap generate, but must never overlap close.
        # Keep this separate from the lock used by tokenizer and batch calls.
        self._lifecycle_lock = threading.Lock()
        self.lib: Any = None
        self.session: Any = None
        self._batch2: Batch2SessionV8 | None = None
        self.context_length: int | None = None

    @classmethod
    def open(
        cls,
        work_dir: Path,
        *,
        context_length: int | None = None,
        num_threads: int | None = None,
    ) -> "SessionV8":
        work_dir = work_dir.resolve()
        for name in ("libmodel.so", "weights.bump", "weights_manifest.map"):
            if not (work_dir / name).is_file():
                raise FileNotFoundError(f"missing runtime artifact {name} in {work_dir}")
        if not SESSION_LIB_PATH.is_file():
            raise RuntimeError(
                f"missing native session library {SESSION_LIB_PATH}; run `make ck-session-v8`"
            )

        lib = ctypes.CDLL(str(SESSION_LIB_PATH))
        _configure_lib(lib)

        cfg = _Config(
            struct_size=ctypes.sizeof(_Config),
            abi_version=cls.CK_ABI_VERSION,
            model_library_path=str(work_dir / "libmodel.so").encode(),
            weights_path=str(work_dir / "weights.bump").encode(),
            manifest_path=str(work_dir / "weights_manifest.map").encode(),
            context_length=int(context_length or 2048),
            num_threads=_resolve_num_threads(num_threads),
        )
        session = ctypes.c_void_p()
        status = lib.ck_session_v8_open(ctypes.byref(cfg), ctypes.byref(session))
        if status != cls.CK_OK or not session:
            msg = f"ck_session_v8_open failed ({_SESSION_STATUS_NAMES.get(status, f'status={status}')})"
            native_msg = _last_error(lib, session)
            if native_msg:
                msg += f": {native_msg}"
            exc_cls = _SESSION_STATUS_EXCEPTIONS.get(status, SessionError)
            raise exc_cls(status, msg)

        self = cls.__new__(cls)
        import threading

        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self.lib = lib
        self.session = session
        self._batch2 = None
        self.context_length = cfg.context_length
        return self

    def generated_stop_ids(self) -> tuple[int, ...]:
        """Read the generated model's declared stop IDs from its loaded library."""
        if self.session is None:
            raise SessionError(-6, "session has no loaded model")
        with self._lock:
            try:
                _configure_abi(self.lib, "ck_session_v8_get_stop_token_ids")
            except AttributeError as exc:
                raise SessionError(-5, "loaded session library lacks stop-token metadata ABI") from exc
            count = self.lib.ck_session_v8_get_stop_token_ids(self.session, None, 0)
            if count < 0:
                _raise_native_error(self.lib, self.session, "ck_session_v8_get_stop_token_ids", count)
            output = (ctypes.c_int32 * max(1, count))()
            written = self.lib.ck_session_v8_get_stop_token_ids(self.session, output, count)
            if written < 0:
                _raise_native_error(self.lib, self.session,
                                    "ck_session_v8_get_stop_token_ids", written)
            if written != count:
                raise SessionError(-7, "generated stop-token count changed")
            return tuple(int(output[i]) for i in range(count))

    def enable_resident_slots(self, slots: int, budget: int) -> int:
        if slots not in (2, 3) or not 0 <= budget <= ctypes.c_size_t(-1).value:
            raise ValueError("invalid resident slot count or byte budget")
        with self._lock:
            if not self.session:
                raise SessionError(-6, "closed native session")
            fn = self.lib.ck_session_v8_enable_resident_slots
            fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t,
                           ctypes.POINTER(ctypes.c_size_t)]
            fn.restype = ctypes.c_int
            needed = ctypes.c_size_t()
            status = fn(self.session, slots, budget, ctypes.byref(needed))
            if needed.value > budget:
                raise ValueError(f"resident slots need {needed.value} extra bytes")
            _raise_native_error(self.lib, self.session, "enable_resident_slots", status)
            return needed.value

    def checkpoint_requirements(self) -> tuple[int, int]:
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            try:
                _configure_abi(self.lib, "ck_session_v8_checkpoint_requirements")
            except AttributeError as exc:
                raise SessionError(-5, "native checkpoint ABI is unavailable") from exc
            size, alignment = ctypes.c_size_t(), ctypes.c_size_t()
            status = self.lib.ck_session_v8_checkpoint_requirements(
                self.session, ctypes.byref(size), ctypes.byref(alignment))
            _raise_native_error(self.lib, self.session,
                                "ck_session_v8_checkpoint_requirements", status)
            if not size.value or not alignment.value or alignment.value & (alignment.value - 1):
                raise SessionError(-5, "invalid native checkpoint requirements")
            return int(size.value), int(alignment.value)

    def checkpoint_save(self, snapshot: SequenceCheckpointV8) -> None:
        if not isinstance(snapshot, SequenceCheckpointV8):
            raise TypeError("snapshot must be a SequenceCheckpointV8")
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            try:
                _configure_abi(self.lib, "ck_session_v8_checkpoint_save")
            except AttributeError as exc:
                raise SessionError(-5, "native checkpoint save ABI is unavailable") from exc
            status = self.lib.ck_session_v8_checkpoint_save(
                self.session, ctypes.c_void_p(snapshot.address), snapshot.nbytes)
            _raise_native_error(self.lib, self.session, "ck_session_v8_checkpoint_save", status)

    def checkpoint_restore(self, snapshot: SequenceCheckpointV8) -> None:
        if not isinstance(snapshot, SequenceCheckpointV8):
            raise TypeError("snapshot must be a SequenceCheckpointV8")
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            try:
                _configure_abi(self.lib, "ck_session_v8_checkpoint_restore")
            except AttributeError as exc:
                raise SessionError(-5, "native checkpoint restore ABI is unavailable") from exc
            status = self.lib.ck_session_v8_checkpoint_restore(
                self.session, ctypes.c_void_p(snapshot.address), snapshot.nbytes)
            _raise_native_error(self.lib, self.session, "ck_session_v8_checkpoint_restore", status)

    def prefill_ids(self, tokens: Sequence[int], *, reserved_tokens: int,
                    continue_state: bool = False) -> None:
        if (not tokens or len(tokens) > 0x7FFFFFFF or
                type(reserved_tokens) is not int or not 0 <= reserved_tokens <= 0x7FFFFFFF or
                any(type(token) is not int or not 0 <= token <= 0x7FFFFFFF for token in tokens)):
            raise ValueError("invalid checkpoint prefill token or reserve count")
        values = (ctypes.c_int32 * len(tokens))(*tokens)
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            try:
                _configure_abi(self.lib, "ck_session_v8_prefill_ids")
            except AttributeError as exc:
                raise SessionError(-5, "native checkpoint prefill ABI is unavailable") from exc
            status = self.lib.ck_session_v8_prefill_ids(
                self.session, values, len(tokens), int(reserved_tokens),
                1 if continue_state else 0)
            _raise_native_error(self.lib, self.session, "ck_session_v8_prefill_ids", status)

    def prefill_contract(self) -> tuple[int, int, int]:
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            try:
                _configure_abi(self.lib, "ck_session_v8_prefill_contract")
            except AttributeError as exc:
                raise SessionError(-5, "native checkpoint prefill contract is unavailable") from exc
            minimum, alignment, group = (ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32())
            status = self.lib.ck_session_v8_prefill_contract(
                self.session, ctypes.byref(minimum), ctypes.byref(alignment),
                ctypes.byref(group))
            _raise_native_error(self.lib, self.session, "ck_session_v8_prefill_contract", status)
            if minimum.value < 1 or alignment.value < 2 or group.value < 1:
                raise SessionError(-5, "invalid native checkpoint prefill contract")
            return minimum.value, alignment.value, group.value

    def batch2_phase_capabilities(self) -> int:
        """Inspect opt-in staged-prefill support from the loaded native model."""
        if self.session is None:
            raise SessionError(-6, "session is closed")
        with self._lock:
            function = getattr(self.lib, "ck_session_v8_batch2_phase_capabilities", None)
            if function is None:
                raise SessionError(-5, "loaded session library lacks batch2 phase capability query")
            function.argtypes = [ctypes.c_void_p]
            function.restype = ctypes.c_int
            result = function(self.session)
            if result < 0:
                _raise_native_error(self.lib, self.session,
                                    "ck_session_v8_batch2_phase_capabilities", result)
            return result

    def count_tokens(self, text: str) -> int:
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            count = self.lib.ck_session_v8_encode(self.session, (text or "").encode(), None, 0)
            if count < 0:
                msg = "ck_session_v8_encode failed while validating request capacity"
                native_msg = _last_error(self.lib, self.session)
                if native_msg:
                    msg += f": {native_msg}"
                exc_cls = _SESSION_STATUS_EXCEPTIONS.get(count, SessionError)
                raise exc_cls(count, msg)
            return int(count)

    def encode_prompt_once(self, text: str, capacity: int) -> list[int] | None:
        """Encode into a request-owned buffer bounded by the loaded context.

        Return None when the buffer is too small or this session library
        needs the compatibility text path.
        """
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            if not 1 <= capacity <= (self.context_length or 0):
                raise ValueError("prompt buffer exceeds the loaded context")
            encode = getattr(self.lib, "ck_session_v8_encode_prompt_ids", None)
            if encode is None:
                return None
            output = (ctypes.c_int32 * capacity)()
            written = encode(self.session, (text or "").encode(), output, capacity)
            if written in (-5, -8):  # Capability or buffer too small.
                return None
            if written < 0:
                _raise_native_error(self.lib, self.session, "ck_session_v8_encode_prompt_ids", written)
            if written > capacity:
                raise SessionError(-7, "native tokenizer exceeded the prompt buffer")
            return output[:written]

    def format_chat(self, system: str | None, user: str) -> str:
        """Render with the same generated model formatter used by native generation."""
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            render = getattr(self.lib, "ck_session_v8_format_chat", None)
            if render is None:
                raise SessionError(-5, "native chat formatting unavailable")
            inputs = ((system or "").encode(), user.encode())
            if any(b"\0" in value for value in inputs):
                raise ValueError("embedded NUL in chat message")
            count = render(self.session, *inputs, None, 0)
            if count < 0:
                _raise_native_error(self.lib, self.session, "ck_session_v8_format_chat", count)
            output = ctypes.create_string_buffer(count + 1)
            if render(self.session, *inputs, output, len(output)) != count:
                raise SessionError(-7, "native chat format length changed")
            return output.value.decode()

    def encode_ids(self, text: str) -> list[int]:
        """Return exact native token IDs for a fully rendered prompt."""
        payload = (text or "").encode()
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            count = self.lib.ck_session_v8_encode(self.session, payload, None, 0)
            if count < 0:
                _raise_native_error(self.lib, self.session, "ck_session_v8_encode", count)
            if count == 0:
                return []
            output = (ctypes.c_int32 * count)()
            written = self.lib.ck_session_v8_encode(self.session, payload, output, count)
            if written < 0:
                _raise_native_error(self.lib, self.session, "ck_session_v8_encode", written)
            if written != count:
                raise SessionError(-7, "native tokenizer count changed during encoding")
            return list(output)

    def decode_ids(self, tokens: Sequence[int]) -> bytes:
        """Decode one request's token sequence without sharing detokenizer state."""
        if not tokens:
            return b""
        if len(tokens) > 0x7FFFFFFF:
            raise ValueError("token count exceeds int32 capacity")
        values = (ctypes.c_int32 * len(tokens))(*tokens)
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            count = self.lib.ck_session_v8_decode(self.session, values, len(tokens), None, 0)
            if count < 0:
                _raise_native_error(self.lib, self.session, "ck_session_v8_decode", count)
            output = ctypes.create_string_buffer(count + 1)
            written = self.lib.ck_session_v8_decode(
                self.session, values, len(tokens), output, count + 1)
            if written < 0:
                _raise_native_error(self.lib, self.session, "ck_session_v8_decode", written)
            if written != count:
                raise SessionError(-7, "native tokenizer decode length changed")
            return output.raw[:written]

    def enable_batch2(self, max_extra_bytes: int) -> Batch2SessionV8:
        """Reserve two native slots and reusable host logits within one budget.

        Enabling batch mode is irreversible for this loaded session and
        excludes whole-request generate. HTTP batching is opt-in.
        """
        if type(max_extra_bytes) is not int or not 0 <= max_extra_bytes <= ctypes.c_size_t(-1).value:
            raise ValueError("max_extra_bytes must fit size_t and be nonnegative")
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            if self._batch2 is not None:
                if max_extra_bytes < self._batch2.required_bytes:
                    raise SessionError(-8, f"batch2 requires {self._batch2.required_bytes} extra bytes; budget is {max_extra_bytes}")
                return self._batch2
            _configure_batch_abi(self.lib)
            descriptor = _ModelDescriptor()
            status = self.lib.ck_session_v8_get_model_descriptor(
                self.session, ctypes.byref(descriptor), ctypes.sizeof(descriptor))
            _raise_native_error(self.lib, self.session, "ck_session_v8_get_model_descriptor", status)
            if descriptor.vocab_size <= 0:
                raise SessionError(-5, "batch2 requires a positive loaded vocabulary size")
            needed = ctypes.c_size_t()
            status = self.lib.ck_session_v8_batch2_enable(
                self.session, 0, ctypes.byref(needed))
            if status == 0:
                raise SessionError(-6, "batch2 is already enabled outside this host owner")
            if status != -8:
                _raise_native_error(self.lib, self.session, "ck_session_v8_batch2_enable", status)
            host_bytes = 2 * descriptor.vocab_size * ctypes.sizeof(ctypes.c_float)
            total_bytes = needed.value + host_bytes
            if total_bytes > max_extra_bytes:
                raise SessionError(-8, f"batch2 requires {total_bytes} extra bytes "
                                   f"({needed.value} native + {host_bytes} logits); "
                                   f"budget is {max_extra_bytes}")
            # Allocate host outputs before enabling native mode, so a Python
            # allocation failure cannot strand an enabled session.
            batch = Batch2SessionV8(self, descriptor.vocab_size,
                                    total_bytes, needed.value)
            status = self.lib.ck_session_v8_batch2_enable(
                self.session, max_extra_bytes - host_bytes, ctypes.byref(needed))
            _raise_native_error(self.lib, self.session, "ck_session_v8_batch2_enable", status)
            self._batch2 = batch
            return self._batch2

    def generate_visual(self, tokens_before: Sequence[int], prefix,
                        tokens_after: Sequence[int], *, prefix_tokens: int,
                        prefix_width: int, grid_x: int, grid_y: int,
                        text_position: int, max_tokens: int,
                        on_token: Callable[[int, str], int],
                        stop_on_text: Sequence[str] = ()) -> dict[str, Any]:
        """Generate from one encoder block; no image decoding or HTTP admission.

        The exact rendered IDs, grid and position policy come from the pinned
        artifact adapter. No text checkpoint/cache reuse is permitted. Holding
        the session lock retains all caller-owned buffers and protects close.
        This first entry uses deterministic greedy generation.
        """
        from array import array
        counts = (prefix_tokens, prefix_width, grid_x, grid_y, text_position, max_tokens)
        if any(type(n) is not int or not 0 <= n <= 0x7fffffff for n in counts):
            raise ValueError("invalid visual dimensions or budget")
        if min(prefix_tokens, prefix_width, max_tokens) <= 0:
            raise ValueError("visual dimensions and budget must be positive")
        if (grid_x or grid_y) and grid_x * grid_y != prefix_tokens:
            raise ValueError("visual grid does not match token count")
        if not isinstance(prefix, array) or prefix.typecode != 'f' or prefix.itemsize != 4:
            raise TypeError("prefix must be an array of native float32 values")
        if len(prefix) != prefix_tokens * prefix_width:
            raise ValueError("visual prefix extent mismatch")
        for ids in (tokens_before, tokens_after):
            if len(ids) > 0x7fffffff or any(type(i) is not int or not 0 <= i <= 0x7fffffff for i in ids):
                raise ValueError("invalid visual prompt token IDs")
        before = (ctypes.c_int32 * len(tokens_before))(*tokens_before)
        after = (ctypes.c_int32 * len(tokens_after))(*tokens_after)
        # Copy so another Python thread cannot alter the encoder array in flight.
        owned_prefix = (ctypes.c_float * len(prefix)).from_buffer_copy(prefix)
        visual = _VisualInput(ctypes.sizeof(_VisualInput), self.CK_ABI_VERSION,
            before, len(before), owned_prefix, len(prefix), prefix_tokens,
            prefix_width, grid_x, grid_y, text_position, after, len(after))
        with self._lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            try:
                _configure_abi(self.lib, "ck_session_v8_generate_visual")
            except AttributeError as exc:
                raise SessionError(-5, "native visual session ABI is unavailable") from exc
            return self.generate(None, "", max_tokens=max_tokens, temperature=0.0,
                top_p=1.0, on_token=on_token, stop_on_text=stop_on_text,
                flags=CK_SESSION_REQUEST_RAW_PROMPT | CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION,
                _visual_input=visual)

    def generate(
        self,
        system: str | None,
        user: str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        on_token: Callable[[int, str], int],
        flags: int = 0,
        stop_on_text: Sequence[str] = (),
        stop_at_eos: bool = False,
        prompt_ids: Sequence[int] | None = None,
        _visual_input: _VisualInput | None = None,
        resident: tuple[int, int, int] | None = None,
    ) -> dict[str, Any]:
        request = _GenerateRequest(
            struct_size=ctypes.sizeof(_GenerateRequest),
            abi_version=self.CK_ABI_VERSION,
            system_text=(system or "").encode(),
            user_text=(user or "").encode(),
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            flags=int(flags),
        )
        result = _GenerateResult()
        result.struct_size = ctypes.sizeof(_GenerateResult)
        result.abi_version = self.CK_ABI_VERSION

        stop_markers = [str(m) for m in (stop_on_text or ()) if str(m)]
        if stop_at_eos:
            stop_markers.append("<eos>")

        receipt = _Resident(resident[0], resident[1], 0, resident[2]) if resident is not None else None
        if receipt is not None and (prompt_ids is None or _visual_input is not None):
            raise ValueError("resident execution requires exact text token IDs")
        sampled: list[int] = []
        emitted: list[str] = []
        visible_len = 0
        buffered = ""
        callback_stopped = False
        last_token_id = -1

        @_TOKEN_CALLBACK
        def callback(_user_data, token_id, text_bytes, text_len, _sequence_index):
            nonlocal buffered, callback_stopped, last_token_id, visible_len
            last_token_id = int(token_id)
            if receipt is not None:
                sampled.append(last_token_id)
            text = ctypes.string_at(text_bytes, text_len).decode("utf-8", "replace")
            emitted.append(text)
            # Retain only a possible stop-marker prefix between callbacks.
            # Joining every emitted token here made long streams quadratic.
            buffered += text
            truncated = truncate_stop_markers(buffered, stop_markers) if stop_markers else buffered
            hit = len(truncated) < len(buffered)
            if hit:
                delta = truncated
                buffered = ""
            else:
                hold = _longest_marker_prefix_len(buffered, stop_markers) if stop_markers else 0
                target = len(buffered) - hold
                delta = buffered[:target]
                buffered = buffered[target:]
            rc = 0
            if delta:
                try:
                    rc = int(on_token(int(token_id), delta) or 0)
                except Exception:
                    rc = 0
            else:
                try:
                    rc = int(on_token(int(token_id), "") or 0)
                except Exception:
                    rc = 0
                if rc == 0 and hit:
                    return 1
            visible_len += len(delta)
            if rc != 0:
                callback_stopped = True
                return rc
            if hit:
                return 1
            return 0

        if _visual_input is not None:
            if prompt_ids is not None:
                raise ValueError("visual and ordinary prompt IDs are mutually exclusive")
            status = self.lib.ck_session_v8_generate_visual(
                self.session, ctypes.byref(request), ctypes.byref(_visual_input),
                callback, None, ctypes.byref(result))
        elif prompt_ids is None:
            status = self.lib.ck_session_v8_generate(
                self.session, ctypes.byref(request), callback, None,
                ctypes.byref(result))
        else:
            if (not prompt_ids or len(prompt_ids) > 0x7FFFFFFF or
                    any(type(token) is not int or not 0 <= token <= 0x7FFFFFFF
                        for token in prompt_ids)):
                raise ValueError("invalid exact prompt token IDs")
            symbol = ("ck_session_v8_generate_resident_ids" if receipt is not None
                      else "ck_session_v8_generate_ids")
            try:
                _configure_abi(self.lib, symbol)
            except AttributeError as exc:
                raise SessionError(-5, "native exact-token generation is unavailable") from exc
            values = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
            extra = (ctypes.byref(receipt),) if receipt is not None else ()
            status = getattr(self.lib, symbol)(
                self.session, ctypes.byref(request), values, len(prompt_ids),
                callback, None, ctypes.byref(result), *extra)
        if status == self.CK_OK and not callback_stopped:
            final_text = truncate_stop_markers("".join(emitted), stop_markers)
            pending = final_text[visible_len:]
            if pending:
                try:
                    on_token(last_token_id, pending)
                except Exception:
                    pass
        if status != self.CK_OK:
            msg = f"ck_session_v8_generate failed ({_SESSION_STATUS_NAMES.get(status, f'status={status}')})"
            native_msg = _last_error(self.lib, self.session)
            if native_msg:
                msg += f": {native_msg}"
            exc_cls = _SESSION_STATUS_EXCEPTIONS.get(status, SessionError)
            raise exc_cls(status, msg)
        data = {
            "prompt_tokens": int(result.prompt_tokens),
            "generated_tokens": int(result.generated_tokens),
            "stop_reason": int(result.stop_reason),
            "prefill_time_ms": float(result.prefill_time_ms),
            "decode_time_ms": float(result.decode_time_ms),
        }

        if receipt is not None and receipt.generation:
            committed = receipt.position - resident[1] - len(prompt_ids)
            if not 0 <= committed <= len(sampled) or len(sampled) != result.generated_tokens:
                raise SessionError(-6, "resident token accounting mismatch")
            # Private data, consumed by the lease owner before response assembly.
            data["_resident"] = (receipt.generation, receipt.position,
                                 receipt.decode_rows, tuple(sampled[:committed]))
        return data

    def cancel(self) -> None:
        self.lib.ck_session_v8_cancel(self.session)

    def progress(self) -> dict[str, int | str]:
        """Read native completed-layer progress without waiting for generate."""
        snapshot = _Progress()
        snapshot.struct_size = ctypes.sizeof(_Progress)
        snapshot.abi_version = self.CK_ABI_VERSION
        with self._lifecycle_lock:
            if self.session is None:
                raise SessionError(-6, "session is closed")
            status = self.lib.ck_session_v8_get_progress(self.session, ctypes.byref(snapshot))
            _raise_native_error(self.lib, self.session, "ck_session_v8_get_progress", status)
        return {
            "request_serial": int(snapshot.request_serial),
            "phase": _PROGRESS_PHASES.get(int(snapshot.phase), "unknown"),
            "completed_layers": int(snapshot.completed_layers),
            "total_layers": int(snapshot.total_layers),
            "chunk_tokens": int(snapshot.chunk_tokens),
            "chunk_start_position": int(snapshot.chunk_start_position),
        }

    def close(self) -> None:
        with self._lock:
            # Lock order is _lock, then _lifecycle_lock. A progress reader only
            # takes the latter, so it cannot keep a freed native handle alive.
            with self._lifecycle_lock:
                if self.session is not None:
                    self.lib.ck_session_v8_close(self.session)
                    self.session = None
