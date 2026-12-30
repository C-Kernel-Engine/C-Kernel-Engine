#!/usr/bin/env python3
"""
C-Kernel-Engine Chat Interface

Uses the embedded C tokenizer when available, otherwise CK true_bpe/HF/GGUF tokenizer
fallbacks and calls the compiled C model library.

Features:
- Auto-validation: When gibberish is detected, automatically runs staged validation
  to pinpoint kernel issues. Enable with --validate flag.
"""
from __future__ import annotations  # Python 3.9 compatibility

import argparse
import ctypes
import json
import os
import re
import struct
import sys
import time
import codecs
import unicodedata
from pathlib import Path
from typing import Callable, Optional, List

import numpy as np


class SpeculativeConfig:
    """Greedy speculation. A null draft model selects prefix lookup."""

    def __init__(self, draft_model: "CKModel | None", draft_tokens: int = 4):
        self.draft_model = draft_model
        self.draft_tokens = max(1, int(draft_tokens))


class PromptLookup:
    """Draft from earlier occurrences of the last three committed tokens."""

    def __init__(self):
        self.index = {}
        self.cursor = 3

    def propose(self, tokens, limit):
        while self.cursor < len(tokens):
            end = self.cursor
            self.index[tuple(tokens[end-3:end])] = end
            self.cursor += 1
        start = self.index.get(tuple(tokens[-3:]))
        return [] if start is None else tokens[start:start + limit]


# Auto-validation support
AUTO_VALIDATE_AVAILABLE = False
try:
    PROJECT_ROOT = Path(__file__).parent.parent
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(PROJECT_ROOT / "unittest"))
    from validation.gibberish_detector import detect_gibberish, quick_check
    from validation.auto_validate import AutoValidator
    AUTO_VALIDATE_AVAILABLE = True
except ImportError:
    pass

# Try to import tokenizers (HuggingFace or our GGUF tokenizer)
HF_TOKENIZER_AVAILABLE = False
try:
    from tokenizers import Tokenizer
    HF_TOKENIZER_AVAILABLE = True
except ImportError:
    pass

# Always have GGUF tokenizer available
if __package__:
    from .chat_contract import build_chat_contract, hydrate_chat_contract, normalize_chat_contract, resolve_chat_template_mode
    from .gguf_tokenizer import GGUFTokenizer, Tokenizer as GGUFTokenizerWrapper
else:
    from chat_contract import build_chat_contract, hydrate_chat_contract, normalize_chat_contract, resolve_chat_template_mode
    from gguf_tokenizer import GGUFTokenizer, Tokenizer as GGUFTokenizerWrapper


class _SimpleEncoding:
    """Minimal tokenizers.Encoding-compatible container."""

    def __init__(self, ids: List[int]):
        self.ids = ids


def _normalize_tokenizer_input(text: str, tokenizer_model: str) -> str:
    """Apply normalization only when the exported tokenizer capability requires it."""
    if str(tokenizer_model or "").strip().lower() == "gpt2":
        return unicodedata.normalize("NFC", text)
    return text


def _ensure_interactive_stdin() -> Optional[object]:
    """Best-effort reattach stdin to the controlling TTY for interactive chat."""
    stdin = sys.stdin
    try:
        if stdin is not None and not stdin.closed and stdin.isatty():
            return None
    except Exception:
        pass

    try:
        tty_stream = open("/dev/tty", "r", encoding=getattr(stdin, "encoding", None) or "utf-8", errors="replace")
    except OSError:
        return None

    sys.stdin = tty_stream
    return tty_stream


def _iter_true_bpe_special_tokens(tokenizer_json: Path | None) -> List[tuple[str, int]]:
    if tokenizer_json is None or not tokenizer_json.exists():
        return []
    try:
        doc = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    except Exception:
        return []
    added = doc.get("added_tokens") if isinstance(doc, dict) else None
    if not isinstance(added, list):
        return []
    out: List[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for row in added:
        if not isinstance(row, dict):
            continue
        if row.get("special") is not True:
            continue
        content = str(row.get("content") or "")
        tid = row.get("id")
        if not content or not isinstance(tid, int) or tid < 0:
            continue
        item = (content, int(tid))
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


class CKTrueBPETokenizer:
    """Python wrapper around CK true_bpe runtime using binary tokenizer artifacts."""

    def __init__(self, lib_path: Path, bin_dir: Path, tokenizer_json: Path | None = None):
        self.lib_path = Path(lib_path)
        self.bin_dir = Path(bin_dir)
        self.tokenizer_json = Path(tokenizer_json) if tokenizer_json else None
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bpe = None
        self._vocab_size = 0
        self._num_merges = 0
        self.add_bos = False
        self.add_eos = False
        self.add_space_prefix = False
        self.bos_id = -1
        self.eos_id = -1
        self.unk_id = 0
        self.pad_id = -1
        self.model_type = "bpe"
        self.special_ids: set[int] = set()
        self._special_token_text_by_id: dict[int, str] = {}
        self._setup_api()
        self._load_from_binary_artifacts()

    def _setup_api(self) -> None:
        self._lib.ck_true_bpe_create.restype = ctypes.c_void_p
        self._lib.ck_true_bpe_free.argtypes = [ctypes.c_void_p]
        self._lib.ck_true_bpe_load_binary.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.ck_true_bpe_load_binary.restype = ctypes.c_int
        self._lib.ck_true_bpe_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
        ]
        self._lib.ck_true_bpe_encode.restype = ctypes.c_int
        self._lib.ck_true_bpe_decode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.ck_true_bpe_decode.restype = ctypes.c_int
        self._lib.ck_true_bpe_lookup.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.ck_true_bpe_lookup.restype = ctypes.c_int32
        self._lib.ck_true_bpe_id_to_token.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self._lib.ck_true_bpe_id_to_token.restype = ctypes.c_char_p
        self._lib.ck_true_bpe_add_special_token.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        self._lib.ck_true_bpe_add_special_token.restype = ctypes.c_int

    def _load_from_binary_artifacts(self) -> None:
        meta_path = self.bin_dir / "tokenizer_meta.json"
        offsets_path = self.bin_dir / "vocab_offsets.bin"
        strings_path = self.bin_dir / "vocab_strings.bin"
        merges_path = self.bin_dir / "vocab_merges.bin"
        required = [meta_path, offsets_path, strings_path, merges_path]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise RuntimeError("missing tokenizer artifacts: " + ", ".join(missing))

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vocab_size = int(meta.get("vocab_size") or 0)
        num_merges = int(meta.get("num_merges") or 0)
        if vocab_size <= 0 or num_merges < 0:
            raise RuntimeError(f"invalid tokenizer_meta.json values: vocab_size={vocab_size}, num_merges={num_merges}")

        offsets_b = offsets_path.read_bytes()
        merges_b = merges_path.read_bytes()
        strings_b = strings_path.read_bytes()

        expected_offsets = vocab_size * 4
        expected_merges = num_merges * 3 * 4
        if len(offsets_b) != expected_offsets:
            raise RuntimeError(f"bad offsets size: {len(offsets_b)} != {expected_offsets}")
        if len(merges_b) != expected_merges:
            raise RuntimeError(f"bad merges size: {len(merges_b)} != {expected_merges}")

        offsets = list(struct.unpack("<" + ("i" * vocab_size), offsets_b))
        merges = list(struct.unpack("<" + ("i" * (num_merges * 3)), merges_b)) if num_merges > 0 else []

        self._offsets_arr = (ctypes.c_int32 * vocab_size)(*offsets)
        self._merges_arr = (ctypes.c_int32 * (num_merges * 3))(*merges)
        self._strings_buf = ctypes.create_string_buffer(strings_b + b"\x00")

        self._bpe = self._lib.ck_true_bpe_create()
        if not self._bpe:
            raise RuntimeError("ck_true_bpe_create failed")

        rc = self._lib.ck_true_bpe_load_binary(
            self._bpe,
            vocab_size,
            self._offsets_arr,
            ctypes.cast(self._strings_buf, ctypes.c_char_p),
            num_merges,
            self._merges_arr,
        )
        if rc != 0:
            self._lib.ck_true_bpe_free(self._bpe)
            self._bpe = None
            raise RuntimeError(f"ck_true_bpe_load_binary failed rc={rc}")

        for content, tid in _iter_true_bpe_special_tokens(self.tokenizer_json):
            rc = int(self._lib.ck_true_bpe_add_special_token(self._bpe, content.encode("utf-8"), tid))
            if rc != 0:
                self._lib.ck_true_bpe_free(self._bpe)
                self._bpe = None
                raise RuntimeError(f"ck_true_bpe_add_special_token failed rc={rc} token={content!r}")
            self.special_ids.add(int(tid))
            self._special_token_text_by_id[int(tid)] = content

        self._vocab_size = vocab_size
        self._num_merges = num_merges

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def apply_contract(self, special: dict) -> None:
        if "add_bos_token" in special:
            self.add_bos = bool(special["add_bos_token"])
        if "add_eos_token" in special:
            self.add_eos = bool(special["add_eos_token"])
        if "add_space_prefix" in special:
            self.add_space_prefix = bool(special["add_space_prefix"])
        if "bos_token_id" in special:
            self.bos_id = int(special["bos_token_id"])
            self.special_ids.add(self.bos_id)
        if "eos_token_id" in special:
            self.eos_id = int(special["eos_token_id"])
            self.special_ids.add(self.eos_id)
        if "unk_token_id" in special:
            self.unk_id = int(special["unk_token_id"])
            self.special_ids.add(self.unk_id)
        if "pad_token_id" in special:
            self.pad_id = int(special["pad_token_id"])
            self.special_ids.add(self.pad_id)
        if "tokenizer_model" in special:
            self.model_type = str(special["tokenizer_model"])

    def encode(self, text: str, add_special_tokens: bool = True) -> _SimpleEncoding:
        if not self._bpe:
            return _SimpleEncoding([])
        text = _normalize_tokenizer_input(text, self.model_type)
        text_bytes = text.encode("utf-8")
        max_ids = max(256, len(text_bytes) * 8)
        out = (ctypes.c_int32 * max_ids)()
        n = int(self._lib.ck_true_bpe_encode(self._bpe, text_bytes, -1, out, max_ids))
        if n <= 0:
            return _SimpleEncoding([])
        ids = [int(out[i]) for i in range(n)]
        if add_special_tokens:
            if self.add_bos and self.bos_id >= 0:
                ids.insert(0, int(self.bos_id))
            if self.add_eos and self.eos_id >= 0:
                ids.append(int(self.eos_id))
        return _SimpleEncoding(ids)

    def _decode_ids_raw(self, ids: List[int]) -> str:
        if not self._bpe or not ids:
            return ""
        arr = (ctypes.c_int32 * len(ids))(*[int(x) for x in ids])
        cap = max(256, len(ids) * 32)
        out = ctypes.create_string_buffer(cap)
        n = int(self._lib.ck_true_bpe_decode(self._bpe, arr, len(ids), out, cap))
        if n <= 0:
            return ""
        if n >= cap - 1:
            cap = max(cap * 4, 4096)
            out = ctypes.create_string_buffer(cap)
            n = int(self._lib.ck_true_bpe_decode(self._bpe, arr, len(ids), out, cap))
            if n <= 0:
                return ""
        return out.raw[:n].decode("utf-8", errors="replace")

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        if not self._bpe or not ids:
            return ""

        parts: List[str] = []
        chunk: List[int] = []

        def _flush_chunk() -> None:
            nonlocal chunk
            if not chunk:
                return
            parts.append(self._decode_ids_raw(chunk))
            chunk = []

        for raw_id in ids:
            token_id = int(raw_id)
            if token_id in self.special_ids:
                _flush_chunk()
                if skip_special_tokens:
                    continue
                token_text = self._special_token_text_by_id.get(token_id)
                if token_text is None:
                    token_text = self.id_to_token(token_id) or ""
                parts.append(token_text)
                continue
            chunk.append(token_id)

        _flush_chunk()
        return "".join(parts)

    def id_to_token(self, token_id: int) -> Optional[str]:
        if not self._bpe:
            return None
        p = self._lib.ck_true_bpe_id_to_token(self._bpe, ctypes.c_int32(int(token_id)))
        if not p:
            return None
        return p.decode("utf-8", errors="replace")

    def lookup_token_id(self, token: str) -> int:
        if not self._bpe:
            return -1
        return int(self._lib.ck_true_bpe_lookup(self._bpe, token.encode("utf-8")))

    def free(self) -> None:
        if self._bpe:
            self._lib.ck_true_bpe_free(self._bpe)
            self._bpe = None


def _is_true_bpe_bin_dir(path: Path) -> bool:
    required = ("tokenizer_meta.json", "vocab_offsets.bin", "vocab_strings.bin", "vocab_merges.bin")
    return path.is_dir() and all((path / name).exists() for name in required)


def _model_root_for_runtime(model_dir: Path) -> Path:
    """Return the source model root for standard generated runtime directories."""
    return (
        model_dir.parent
        if re.fullmatch(r"\.ck_build(?:_v[0-9]+)?", model_dir.name)
        else model_dir
    )


def load_hf_tokenizer(path: Path, *, expected_sha256: str | None = None):
    """Use the chat host's HF tokenizer, optionally checking pinned bytes."""
    import hashlib

    if not HF_TOKENIZER_AVAILABLE:
        raise RuntimeError("Install tokenizers to load the requested tokenizer.json")
    if expected_sha256 is None:
        return Tokenizer.from_file(str(path))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("tokenizer digest mismatch")
    return Tokenizer.from_str(raw.decode())


def _load_transformers_auto_tokenizer():
    """Load the heavyweight custom-tokenizer fallback only when it is needed."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    return AutoTokenizer


def _find_true_bpe_bin_dir(model_dir: Path) -> Optional[Path]:
    model_root = _model_root_for_runtime(model_dir)

    # Prefer artifacts colocated with the loaded model first.
    preferred = (
        model_dir / "tokenizer_bin",
        model_root / "tokenizer_bin",
        model_dir / "bpe_bin",
        model_root / "bpe_bin",
    )
    for p in preferred:
        if _is_true_bpe_bin_dir(p):
            return p

    # Fallback: latest pipeline artifact if no colocated tokenizer exists.
    pipe_dir = model_root / ".ck_pipeline"
    candidates: List[Path] = []
    if pipe_dir.exists():
        for patt in ("*/tokenizer_bin", "*/bpe_bin"):
            for p in pipe_dir.glob(patt):
                if _is_true_bpe_bin_dir(p):
                    candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _find_true_bpe_lib(model_dir: Path) -> Optional[Path]:
    model_root = _model_root_for_runtime(model_dir)
    project_root = Path(__file__).resolve().parents[1]
    candidates = (
        model_dir / "libckernel_tokenizer.so",
        model_root / "libckernel_tokenizer.so",
        project_root / "build" / "libckernel_tokenizer.so",
    )
    for p in candidates:
        if p.exists():
            return p
    return None


class CKModel:
    """Wrapper for the C model library."""

    # Common EOS token names across different model families
    EOS_TOKEN_NAMES = [
        "<|endoftext|>",      # Qwen, GPT-2
        "<|im_end|>",         # Qwen chat format
        "</s>",               # Llama, Mistral
        "<|eot_id|>",         # Llama 3
        "<eos>",              # Gemma
        "[EOS]",              # Some models
        "<|end|>",            # Phi
    ]

    def __init__(self, model_dir: str, parity_dir: str = None):
        self.model_dir = Path(model_dir)
        self.parity_dir = Path(parity_dir) if parity_dir else None
        self.lib = None
        self.tokenizer = None  # Python tokenizer (fallback)
        self.use_c_tokenizer = False  # Use C tokenizer if available
        self.vocab_size = 0
        self.context_window = 0
        self.has_kv_decode = False
        self.has_parity = False
        self.has_named_activations = False
        self.eos_tokens = set()  # Will be populated during load
        self.logits_stride = None  # Optional: logits stride in floats (0 = last-only)
        self.use_chat_template = True
        self.chat_template_mode = "auto"
        self.chat_contract = None
        self._cached_chat_contract = None
        self._chat_contract_loaded = False
        self.tokenizer_sidecar: dict[str, object] = {}
        self.special_token_ids: set[int] = set()
        self.visible_special_token_ids: set[int] = set()
        self.special_token_text_by_id: dict[int, str] = {}
        self.default_system_prompt = "You are a helpful assistant."
        self.prefill_policy = "batched"
        self.thinking_mode = "auto"

    def _setup_named_activation_api(self) -> None:
        """Bind optional v8 named-activation lookup symbols."""
        self.has_named_activations = False
        if self.lib is None:
            return
        try:
            self.lib.ck_model_get_named_activation_ptr.argtypes = [ctypes.c_char_p]
            self.lib.ck_model_get_named_activation_ptr.restype = ctypes.c_void_p
            self.lib.ck_model_get_named_activation_nbytes.argtypes = [ctypes.c_char_p]
            self.lib.ck_model_get_named_activation_nbytes.restype = ctypes.c_ssize_t
            self.lib.ck_model_get_named_activation_runtime_offset.argtypes = [ctypes.c_char_p]
            self.lib.ck_model_get_named_activation_runtime_offset.restype = ctypes.c_ssize_t
            self.has_named_activations = True
        except AttributeError:
            self.has_named_activations = False

    def named_activation_nbytes(self, name: str) -> int:
        """Return byte size for a generated runtime activation, or -1 if absent."""
        if not self.has_named_activations or self.lib is None:
            return -1
        return int(self.lib.ck_model_get_named_activation_nbytes(str(name).encode()))

    def named_activation_runtime_offset(self, name: str) -> int:
        """Return runtime byte offset for a generated activation, or -1 if absent."""
        if not self.has_named_activations or self.lib is None:
            return -1
        return int(self.lib.ck_model_get_named_activation_runtime_offset(str(name).encode()))

    def named_activation_ptr(self, name: str) -> int:
        """Return raw pointer for a generated runtime activation, or 0 if absent."""
        if not self.has_named_activations or self.lib is None:
            return 0
        ptr = self.lib.ck_model_get_named_activation_ptr(str(name).encode())
        return int(ptr or 0)

    def read_named_activation_f32(self, name: str, max_floats: Optional[int] = None) -> Optional[np.ndarray]:
        """Copy a named activation as float32.

        v8 codegen emits this API for external bridge hosts. It gives the Python
        runtime a deterministic way to inspect buffers such as main_stream,
        backbone_stream, vision_output, or future target_hidden_stream without
        hard-coding memory offsets.
        """
        nbytes = self.named_activation_nbytes(name)
        ptr = self.named_activation_ptr(name)
        if nbytes <= 0 or ptr == 0:
            return None
        count = nbytes // ctypes.sizeof(ctypes.c_float)
        if max_floats is not None:
            count = min(count, max(0, int(max_floats)))
        if count <= 0:
            return np.zeros((0,), dtype=np.float32)
        c_arr = (ctypes.c_float * count).from_address(ptr)
        return np.ctypeslib.as_array(c_arr).copy()

    def _load_chat_contract(self) -> Optional[dict]:
        if self._chat_contract_loaded:
            return self._cached_chat_contract

        template_data = None
        explicit_contract = None
        explicit_contract_names: set[str] = set()

        def _record_contract(candidate: object) -> None:
            nonlocal explicit_contract
            normalized = normalize_chat_contract(candidate)
            if normalized is None:
                return
            name = str(normalized.get("name") or "").strip().lower()
            if name:
                explicit_contract_names.add(name)
            if explicit_contract is None:
                # Preserve sparse legacy sidecars so hydrate_chat_contract()
                # can fill fields from the named circuit contract.
                explicit_contract = candidate

        for data in self._iter_runtime_json_docs():
            _record_contract(data.get("chat_contract"))

            cfg = data.get("config")
            if isinstance(cfg, dict):
                _record_contract(cfg.get("chat_contract"))

            contract = data.get("contract")
            if isinstance(contract, dict):
                _record_contract(contract.get("chat_contract"))
                if template_data is None:
                    template_data = data

            template = data.get("template")
            if isinstance(template, dict):
                template_contract = template.get("contract")
                if isinstance(template_contract, dict):
                    _record_contract(template_contract.get("chat_contract"))
                if template_data is None:
                    template_data = template

        if len(explicit_contract_names) > 1:
            names = ", ".join(sorted(explicit_contract_names))
            raise RuntimeError(
                "conflicting chat contracts in runtime artifacts: "
                f"{names}; regenerate config and manifest together"
            )

        if explicit_contract is None:
            meta = self._load_model_meta()
            explicit_contract = build_chat_contract(
                template_data=template_data,
                chat_template=meta.get("chat_template"),
                finetune=meta.get("finetune"),
                model_name=meta.get("model_name") or meta.get("name"),
                model_type=meta.get("model_type") or meta.get("model") or meta.get("arch"),
            )

        self._cached_chat_contract = hydrate_chat_contract(explicit_contract)
        self._chat_contract_loaded = True
        return self._cached_chat_contract

    def _runtime_artifact_staleness_errors(self, lib_path: Path) -> List[str]:
        """Return fatal staleness diagnostics for an out-of-date compiled runtime."""
        model_c_path = self.model_dir / "model_v7.c"
        fatal_targets = [
            self.model_dir / "weights.bump",
            self.model_dir / "weights_manifest.json",
            self.model_dir / "lowered_decode_call.json",
            self.model_dir / "lowered_prefill_call.json",
        ]
        errors: List[str] = []
        try:
            runtime_mtime = lib_path.stat().st_mtime
            config_path = self.model_dir / "config.json"
            if config_path.exists() and config_path.stat().st_mtime > runtime_mtime:
                print(
                    "Warning: config.json is newer than the compiled runtime. "
                    "Prompt-format metadata may have changed; rerun the matching ck_run pipeline if this run dir was regenerated."
                )
            existing_targets = [p for p in fatal_targets if p.exists()]
            stale_inputs = [p for p in existing_targets if p.stat().st_mtime > runtime_mtime]
            if stale_inputs:
                newest = max(stale_inputs, key=lambda p: p.stat().st_mtime)
                errors.append(
                    "runtime artifacts look stale; "
                    f"{newest.name} is newer than {lib_path.name}. "
                    "Rebuild this run dir with the matching compiler and --force-convert --force-compile "
                    "before retrying inference."
                )
            if model_c_path.exists() and model_c_path.stat().st_mtime > runtime_mtime:
                errors.append(
                    "model_v7.c is newer than libmodel.so. "
                    "Recompile this run dir before retrying inference."
                )
        except OSError:
            return []
        return errors

    def load(self, gguf_path: str = None, force_python_tokenizer: bool = False,
             chat_template: str = "auto", allow_raw_prompt: bool = False,
             gemm_schedule: str = "auto") -> bool:
        """Load model library and tokenizer.

        Tokenizer priority (unless force_python_tokenizer=True):
        1. C tokenizer (BPE built into the model library) - fastest, preferred
        2. CK true_bpe via libckernel_tokenizer + tokenizer_bin artifacts
        3. Python HuggingFace tokenizer - compatibility fallback
        4. Python GGUF tokenizer - fallback

        Args:
            gguf_path: Path to GGUF file for tokenizer extraction
            force_python_tokenizer: If True, skip C tokenizer even if available
            chat_template: "auto", "none", or a specific template name (e.g., "qwen")
        """
        # Load C library first (needed to check for C tokenizer)
        lib_path = self.model_dir / "ck-kernel-inference.so"
        if not lib_path.exists():
            lib_path = self.model_dir / "ck-kernel-decode.so"
        if not lib_path.exists():
            lib_path = self.model_dir / "libmodel.so"
        if not lib_path.exists():
            print(f"Error: Model library not found in: {self.model_dir}")
            return False

        stale_errors = self._runtime_artifact_staleness_errors(lib_path)
        if stale_errors:
            for msg in stale_errors:
                print(f"Error: {msg}")
            return False
        self.lib = ctypes.CDLL(str(lib_path))

        try:
            self.lib.ck_set_gemm_schedule.argtypes = [ctypes.c_int]
            self.lib.ck_set_gemm_schedule.restype = ctypes.c_int
            schedule_id = {"auto": 0, "static": 1, "dynamic": 2}[gemm_schedule]
            if self.lib.ck_set_gemm_schedule(schedule_id) != 0:
                print(f"Error: runtime rejected GEMM schedule {gemm_schedule}")
                return False
        except (AttributeError, KeyError):
            print("Error: runtime does not expose the typed GEMM scheduling ABI")
            return False

        # Setup function signatures
        self.lib.ck_model_init.argtypes = [ctypes.c_char_p]
        self.lib.ck_model_init.restype = ctypes.c_int

        self.lib.ck_model_embed_tokens.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        self.lib.ck_model_embed_tokens.restype = ctypes.c_int

        self.lib.ck_model_forward.argtypes = [ctypes.POINTER(ctypes.c_float)]
        self.lib.ck_model_forward.restype = ctypes.c_int

        self.lib.ck_model_get_logits.argtypes = []
        self.lib.ck_model_get_logits.restype = ctypes.POINTER(ctypes.c_float)

        self.lib.ck_model_get_vocab_size.argtypes = []
        self.lib.ck_model_get_vocab_size.restype = ctypes.c_int

        self.lib.ck_model_get_context_window.argtypes = []
        self.lib.ck_model_get_context_window.restype = ctypes.c_int

        self.lib.ck_model_get_active_tokens.argtypes = []
        self.lib.ck_model_get_active_tokens.restype = ctypes.c_int
        self._setup_named_activation_api()
        # Optional logits stride API (newer v6.6 models)
        try:
            self.lib.ck_model_get_logits_stride.argtypes = []
            self.lib.ck_model_get_logits_stride.restype = ctypes.c_int
            self._has_logits_stride = True
        except AttributeError:
            self._has_logits_stride = False

        self.lib.ck_model_free.argtypes = []
        self.lib.ck_model_free.restype = None

        # Optional KV-cache decode API (newer generated runtimes).
        try:
            self.lib.ck_model_kv_cache_enable.argtypes = [ctypes.c_int]
            self.lib.ck_model_kv_cache_enable.restype = ctypes.c_int
            self.lib.ck_model_kv_cache_reset.argtypes = []
            self.lib.ck_model_kv_cache_reset.restype = None
            self.lib.ck_model_decode.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_float)]
            self.lib.ck_model_decode.restype = ctypes.c_int
            self.has_kv_decode = True
        except AttributeError:
            self.has_kv_decode = False

        # Optional parity dump API (generated with --parity flag).
        try:
            self.lib.parity_set_output_dir.argtypes = [ctypes.c_char_p]
            self.lib.parity_set_output_dir.restype = None
            self.lib.parity_set_token_index.argtypes = [ctypes.c_int]
            self.lib.parity_set_token_index.restype = None
            self.has_parity = True
        except AttributeError:
            self.has_parity = False

        # Optional C tokenizer API (BPE tokenizer built into the model).
        # If available, we use it instead of Python tokenizers for better performance.
        try:
            self.lib.ck_model_has_tokenizer.argtypes = []
            self.lib.ck_model_has_tokenizer.restype = ctypes.c_int
            self.lib.ck_model_encode_text.argtypes = [ctypes.c_char_p, ctypes.c_int]
            self.lib.ck_model_encode_text.restype = ctypes.c_int
            self.lib.ck_model_decode_tokens.argtypes = [
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.c_char_p, ctypes.c_int
            ]
            self.lib.ck_model_decode_tokens.restype = ctypes.c_int
            self.lib.ck_model_get_token_buffer.argtypes = []
            self.lib.ck_model_get_token_buffer.restype = ctypes.POINTER(ctypes.c_int32)
            self.lib.ck_model_lookup_token.argtypes = [ctypes.c_char_p]
            self.lib.ck_model_lookup_token.restype = ctypes.c_int32
            self._has_c_tokenizer_api = True
        except AttributeError:
            self._has_c_tokenizer_api = False

        # Optional Stop Tokens API (exported from GGUF metadata via codegen).
        # This is the cleanest way to get EOS/BOS tokens - model exports them directly.
        try:
            self.lib.ck_model_get_num_stop_tokens.argtypes = []
            self.lib.ck_model_get_num_stop_tokens.restype = ctypes.c_int
            self.lib.ck_model_get_stop_tokens.argtypes = []
            self.lib.ck_model_get_stop_tokens.restype = ctypes.POINTER(ctypes.c_int32)
            self.lib.ck_model_is_stop_token.argtypes = [ctypes.c_int32]
            self.lib.ck_model_is_stop_token.restype = ctypes.c_int
            self.lib.ck_model_get_eos_token_id.argtypes = []
            self.lib.ck_model_get_eos_token_id.restype = ctypes.c_int32
            self.lib.ck_model_get_bos_token_id.argtypes = []
            self.lib.ck_model_get_bos_token_id.restype = ctypes.c_int32
            self._has_stop_tokens_api = True
        except AttributeError:
            self._has_stop_tokens_api = False

        # Setup parity dir if requested
        if self.parity_dir and self.has_parity:
            self.parity_dir.mkdir(parents=True, exist_ok=True)
            # Keep reference to encoded string to prevent garbage collection
            self._parity_dir_bytes = str(self.parity_dir).encode()
            self.lib.parity_set_output_dir(self._parity_dir_bytes)

        # Initialize model
        weights_path = self.model_dir / "weights.bump"
        if not weights_path.exists():
            print(f"Error: Weights not found: {weights_path}")
            return False

        ret = self.lib.ck_model_init(str(weights_path).encode())
        if ret != 0:
            print(f"Error: Failed to initialize model (code {ret})")
            return False

        # Read logits stride if available (0 = last-only, >0 = full history)
        if self._has_logits_stride:
            try:
                self.logits_stride = int(self.lib.ck_model_get_logits_stride())
            except Exception:
                self.logits_stride = None

        self.vocab_size = self.lib.ck_model_get_vocab_size()
        self.context_window = self.lib.ck_model_get_context_window()

        # Check if C tokenizer is available (preferred - default path)
        if self._has_c_tokenizer_api and self.lib.ck_model_has_tokenizer() and not force_python_tokenizer:
            self.use_c_tokenizer = True
            print(f"Using built-in {self._describe_c_tokenizer()}")
        else:
            if force_python_tokenizer:
                print(f"Forcing Python tokenizer (--python-tokenizer flag)")
            self.use_c_tokenizer = False
            if not self._load_python_tokenizer(gguf_path=gguf_path):
                return False

        # Configure chat template usage first (needed for marker support checks).
        self._configure_chat_template(chat_template)
        self.prefill_policy = str(self._load_runtime_contract().get("prefill_policy") or "batched")

        raw_prompt_risk = self._raw_prompt_mode_risk(chat_template)
        if raw_prompt_risk:
            if not allow_raw_prompt:
                print(f"Error: {raw_prompt_risk}")
                return False
            print(f"Warning: {raw_prompt_risk}")

        # Fall back to the Python tokenizer when the built-in tokenizer cannot
        # roundtrip template markers faithfully. Otherwise the model can end up
        # seeing literal role markers like "assistant" instead of the intended
        # chat contract.
        if self.use_c_tokenizer and self.use_chat_template and not self._chat_template_markers_supported():
            python_ready = False
            if not force_python_tokenizer:
                try:
                    python_ready = self._load_python_tokenizer(gguf_path=gguf_path)
                except Exception as exc:
                    print(f"Warning: failed to load Python tokenizer ({exc})")
            if python_ready:
                self.use_c_tokenizer = False
                print(
                    "Switched to Python tokenizer: built-in C tokenizer does not "
                    "roundtrip chat template markers cleanly."
                )
            else:
                print(
                    "Warning: built-in C tokenizer may not roundtrip chat template markers "
                    "perfectly; continuing with C tokenizer. Use --python-tokenizer to "
                    "force the Python/HF path."
                )

        self._load_visible_special_token_ids()

        # Detect EOS/stop tokens from active tokenizer + template mode.
        self._detect_eos_tokens()

        return True

    def _raw_prompt_mode_risk(self, requested_mode: str) -> Optional[str]:
        """Return a diagnostic when raw prompt mode is unsafe for a chat/instruct model."""
        mode = str(requested_mode or "auto").strip().lower()
        if mode != "none":
            return None
        contract = self._load_chat_contract()
        if not isinstance(contract, dict):
            return None
        if bool(contract.get("raw_prompt_allowed", False)):
            return None
        return (
            "chat-template=none disables the exported conversation contract for an instruction/chat model. "
            "Use --chat-template=auto (recommended) or pass --allow-raw-prompt if you intentionally want raw continuation mode."
        )

    def _load_python_tokenizer(self, gguf_path: Optional[str] = None) -> bool:
        """Load Python tokenizer stack (true_bpe / HF / GGUF wrapper)."""
        # Tokenizer files may live either in model root or .ck_build output dir.
        model_root = _model_root_for_runtime(self.model_dir)
        tokenizer_candidates = self._tokenizer_json_candidates(model_root)
        vocab_candidates = [self.model_dir / "vocab.json", model_root / "vocab.json"]

        tokenizer_json = next((p for p in tokenizer_candidates if p.exists()), tokenizer_candidates[0])
        vocab_json = next((p for p in vocab_candidates if p.exists()), vocab_candidates[0])

        true_bpe_bin = _find_true_bpe_bin_dir(self.model_dir)
        true_bpe_lib = _find_true_bpe_lib(self.model_dir)
        if true_bpe_bin and true_bpe_lib:
            try:
                self.tokenizer = CKTrueBPETokenizer(
                    true_bpe_lib,
                    true_bpe_bin,
                    tokenizer_json if tokenizer_json.exists() else None,
                )
                print(f"Loaded CK true_bpe tokenizer from {true_bpe_bin}")
            except Exception as e:
                print(f"Warning: failed to load CK true_bpe tokenizer ({e})")
                self.tokenizer = None

        if self.tokenizer is not None:
            self._apply_python_tokenizer_contract()
            return True
        if tokenizer_json.exists() and HF_TOKENIZER_AVAILABLE:
            # Use HuggingFace tokenizer if available
            self.tokenizer = load_hf_tokenizer(tokenizer_json)
            self._apply_python_tokenizer_contract()
            print(f"Loaded HuggingFace tokenizer from {tokenizer_json}")
            return True
        if vocab_json.exists():
            # Use GGUF-compatible wrapper (now supports plain vocab maps too)
            self.tokenizer = GGUFTokenizerWrapper.from_file(str(vocab_json))
            self._apply_python_tokenizer_contract()
            print(f"Loaded GGUF tokenizer from {vocab_json}")
            return True
        if tokenizer_json.exists():
            # Fallback: parse tokenizer.json via GGUF wrapper if tokenizers package is missing.
            self.tokenizer = GGUFTokenizerWrapper.from_file(str(tokenizer_json))
            self._apply_python_tokenizer_contract()
            print(f"Loaded tokenizer via GGUF wrapper from {tokenizer_json}")
            return True
        auto_tokenizer = _load_transformers_auto_tokenizer()
        if auto_tokenizer is not None:
            tokenizer_roots = [
                self.model_dir / "tokenizer_source",
                model_root / "tokenizer_source",
                self.model_dir,
                model_root,
            ]
            for tokenizer_root in tokenizer_roots:
                if not (tokenizer_root / "tokenizer_config.json").exists():
                    continue
                if not any(
                    (tokenizer_root / name).exists()
                    for name in ("tiktoken.model", "tokenizer.model")
                ):
                    continue
                try:
                    self.tokenizer = auto_tokenizer.from_pretrained(
                        str(tokenizer_root),
                        trust_remote_code=True,
                        local_files_only=True,
                    )
                except Exception as exc:
                    print(f"Warning: failed to load local Transformers tokenizer ({exc})")
                    self.tokenizer = None
                    continue
                self._apply_python_tokenizer_contract()
                print(f"Loaded local Transformers tokenizer from {tokenizer_root}")
                return True
        if gguf_path and Path(gguf_path).exists():
            # Extract directly from GGUF
            print(f"Extracting tokenizer from GGUF: {gguf_path}")
            self.tokenizer = GGUFTokenizerWrapper(GGUFTokenizer.from_gguf(gguf_path))
            self._apply_python_tokenizer_contract()
            # Save for next time
            self.tokenizer._tokenizer.save(str(vocab_json))
            print(f"Saved vocab to {vocab_json}")
            return True

        print(f"Error: No tokenizer found. Tried:")
        print(f"  - {tokenizer_json}")
        print(f"  - {vocab_json}")
        if gguf_path:
            print(f"  - {gguf_path}")
        return False

    def _runtime_json_candidates(self) -> List[Path]:
        model_root = _model_root_for_runtime(self.model_dir)
        candidates = [
            self.model_dir / "weights_manifest.json",
            self.model_dir / "config.json",
            self.model_dir / "template_train.json",
            self.model_dir / "train_init_config.json",
            model_root / "weights_manifest.json",
            model_root / "config.json",
            model_root / "template_train.json",
            model_root / "train_init_config.json",
        ]
        out: List[Path] = []
        seen: set[Path] = set()
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            out.append(path)
        return out

    def _iter_runtime_json_docs(self) -> List[dict]:
        docs: List[dict] = []
        for path in self._runtime_json_candidates():
            if not path.exists():
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if isinstance(data, dict):
                docs.append(data)
        return docs

    def _runtime_sidecar_candidates(self, filename: str) -> List[Path]:
        model_root = _model_root_for_runtime(self.model_dir)
        candidates = [
            self.model_dir / filename,
            model_root / filename,
        ]
        out: List[Path] = []
        seen: set[Path] = set()
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            out.append(path)
        return out

    def _load_tokenizer_sidecar(self) -> dict[str, Any]:
        for path in self._runtime_sidecar_candidates("tokenizer_sidecar.json"):
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict):
                return data
        return {}

    def _load_tokenizer_runtime_contract(self) -> dict:
        """Read tokenizer runtime contract saved next to the generated runtime."""
        for data in self._iter_runtime_json_docs():
            tok_contract = data.get("tokenizer_contract")
            if isinstance(tok_contract, dict):
                return tok_contract
            cfg = data.get("config")
            if isinstance(cfg, dict):
                nested = cfg.get("tokenizer_contract")
                if isinstance(nested, dict):
                    return nested
        return {}

    def _tokenizer_json_candidates(self, model_root: Path) -> List[Path]:
        candidates = [self.model_dir / "tokenizer.json", model_root / "tokenizer.json"]
        sidecar = self._load_tokenizer_sidecar()
        raw_tokenizer_json = sidecar.get("tokenizer_json") if isinstance(sidecar, dict) else None
        if isinstance(raw_tokenizer_json, str) and raw_tokenizer_json.strip():
            sidecar_candidates = self._runtime_sidecar_candidates(raw_tokenizer_json.strip())
            candidates.extend(sidecar_candidates)
        tok_contract = self._load_tokenizer_runtime_contract()
        contract_path = tok_contract.get("path") if isinstance(tok_contract, dict) else None
        if isinstance(contract_path, str) and contract_path.strip():
            path = Path(contract_path).expanduser()
            if path.suffix.lower() == ".json":
                candidates.append(path)

        out: List[Path] = []
        seen: set[Path] = set()
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            out.append(path)
        return out

    def _load_tokenizer_contract(self) -> dict:
        """Read tokenizer-special metadata saved next to the generated runtime."""
        for data in self._iter_runtime_json_docs():
            special = data.get("special_tokens")
            if isinstance(special, dict):
                return special
            cfg = data.get("config")
            if isinstance(cfg, dict):
                nested = cfg.get("special_tokens")
                if isinstance(nested, dict):
                    return nested
        return {}

    def _load_visible_special_token_ids(self) -> None:
        """Load tokenizer-sidecar visibility rules for user-visible decode.

        IMPORTANT:
        No model-family-specific special-token heuristics belong in ck_chat.py.
        If a runtime wants visible control tokens in decoded output, that policy
        must be staged through tokenizer/template sidecars in the run directory.
        """
        self.tokenizer_sidecar = self._load_tokenizer_sidecar()
        self.special_token_ids = set()
        self.visible_special_token_ids = set()
        self.special_token_text_by_id = {}

        visible_tokens = {
            str(token).strip()
            for token in list(self.tokenizer_sidecar.get("visible_special_tokens") or [])
            if str(token).strip()
        }

        model_root = _model_root_for_runtime(self.model_dir)
        for tokenizer_json in self._tokenizer_json_candidates(model_root):
            if not tokenizer_json.exists():
                continue
            for token_text, token_id in _iter_true_bpe_special_tokens(tokenizer_json):
                tid = int(token_id)
                self.special_token_ids.add(tid)
                self.special_token_text_by_id[tid] = token_text
                if token_text in visible_tokens:
                    self.visible_special_token_ids.add(tid)
            if self.special_token_text_by_id:
                break

        special = self._load_tokenizer_contract()
        for key in ("bos_token_id", "eos_token_id", "unk_token_id", "pad_token_id"):
            value = special.get(key)
            if value is None:
                continue
            try:
                self.special_token_ids.add(int(value))
            except Exception:
                pass

        target = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        tokenizer_special_ids = getattr(target, "special_ids", None)
        if isinstance(tokenizer_special_ids, set):
            self.special_token_ids.update(int(token_id) for token_id in tokenizer_special_ids)
        tokenizer_special_map = getattr(target, "_special_token_text_by_id", None)
        if isinstance(tokenizer_special_map, dict):
            for token_id, token_text in tokenizer_special_map.items():
                try:
                    tid = int(token_id)
                except Exception:
                    continue
                text = str(token_text or "")
                if not text:
                    continue
                self.special_token_text_by_id.setdefault(tid, text)
                if text in visible_tokens:
                    self.visible_special_token_ids.add(tid)

    def _describe_c_tokenizer(self) -> str:
        """Human-readable description for the built-in generated tokenizer."""
        special = self._load_tokenizer_contract()
        tokenizer_model = str(special.get("tokenizer_model") or "").strip().lower()
        if tokenizer_model:
            return f"C tokenizer ({tokenizer_model})"
        return "C tokenizer"

    def _apply_python_tokenizer_contract(self) -> None:
        """Align GGUF fallback tokenizer behavior with manifest/ GGUF tokenizer flags."""
        if self.tokenizer is None:
            return
        target = getattr(self.tokenizer, "_tokenizer", self.tokenizer)

        # tokenizer.json may carry training/batch padding or truncation policy.
        # CKE schedules one logical prompt and owns its context bound, so those
        # policies must not materialize padding tokens or silently trim input.
        no_padding = getattr(target, "no_padding", None)
        if callable(no_padding):
            no_padding()
        no_truncation = getattr(target, "no_truncation", None)
        if callable(no_truncation):
            no_truncation()

        special = self._load_tokenizer_contract()
        if not special:
            return

        apply_contract = getattr(target, "apply_contract", None)
        if callable(apply_contract):
            apply_contract(special)
            return

        if hasattr(target, "add_bos") and "add_bos_token" in special:
            target.add_bos = bool(special["add_bos_token"])
        if hasattr(target, "add_eos") and "add_eos_token" in special:
            target.add_eos = bool(special["add_eos_token"])
        if hasattr(target, "add_space_prefix") and "add_space_prefix" in special:
            target.add_space_prefix = bool(special["add_space_prefix"])
        if hasattr(target, "bos_id") and "bos_token_id" in special:
            target.bos_id = int(special["bos_token_id"])
        if hasattr(target, "eos_id") and "eos_token_id" in special:
            target.eos_id = int(special["eos_token_id"])
        if hasattr(target, "unk_id") and "unk_token_id" in special:
            target.unk_id = int(special["unk_token_id"])
        if hasattr(target, "pad_id") and "pad_token_id" in special:
            target.pad_id = int(special["pad_token_id"])
        if hasattr(target, "model_type") and "tokenizer_model" in special:
            target.model_type = str(special["tokenizer_model"])

    def _chat_template_markers_supported(self) -> bool:
        """Return True if the active C tokenizer can faithfully roundtrip template markers.

        Markers do not have to own a single vocabulary entry.  Families whose
        markers are ordinary text (RWKV's ``User:``/``Assistant:``/``<think>``,
        for example) tokenize into several byte/merge tokens.  The real
        condition is that decoding the encoded marker reproduces the exact
        marker text, so a prompt is never silently rewritten.
        """
        if not self.use_c_tokenizer or not self.use_chat_template:
            return True

        contract = normalize_chat_contract(self.chat_contract) or self._load_chat_contract()
        markers = list((contract or {}).get("template_markers") or [])
        special = self._load_tokenizer_contract()

        for marker in markers:
            try:
                token_ids = [int(token) for token in self.encode(marker)]
                if bool(special.get("add_bos_token", False)):
                    bos_id = special.get("bos_token_id")
                    if token_ids and bos_id is not None and token_ids[0] == int(bos_id):
                        token_ids = token_ids[1:]
                if bool(special.get("add_eos_token", False)):
                    eos_id = special.get("eos_token_id")
                    if token_ids and eos_id is not None and token_ids[-1] == int(eos_id):
                        token_ids = token_ids[:-1]
                if not token_ids:
                    return False
                # Atomic special-token markers: some decode paths intentionally
                # hide special tokens, so encode parity is the condition there.
                try:
                    atomic_id = int(self.lib.ck_model_lookup_token(marker.encode("utf-8")))
                except Exception:
                    atomic_id = -1
                if atomic_id >= 0 and len(token_ids) == 1 and token_ids[0] == atomic_id:
                    continue
                # Multi-token text markers must survive a decode roundtrip.
                if self.decode(token_ids, skip_special_tokens=False) != marker:
                    return False
            except Exception:
                return False
        return True

    def _load_model_meta(self) -> dict:
        """Load chat-related metadata from config/manifest if present."""
        meta = {}

        def _merge_non_null(src: dict) -> None:
            for key in ("chat_template", "finetune", "model_name", "name", "model_type", "default_system_prompt"):
                value = src.get(key)
                if value is not None:
                    meta[key] = value

        config_path = self.model_dir / "config.json"
        if config_path.exists():
            try:
                with open(config_path, "r") as f:
                    cfg = json.load(f)
                if isinstance(cfg, dict):
                    _merge_non_null(cfg)
            except Exception:
                pass
        manifest_path = self.model_dir / "weights_manifest.json"
        if manifest_path.exists():
            try:
                with open(manifest_path, "r") as f:
                    manifest = json.load(f)
                cfg = manifest.get("config", {})
                if isinstance(cfg, dict):
                    _merge_non_null(cfg)
            except Exception:
                pass
        return meta

    def _load_runtime_contract(self) -> dict:
        """Load generic runtime behavior flags from config/manifest/template."""
        contract = {"prefill_policy": "batched"}
        certified_batched_prefill = False

        def _merge_sampler_defaults(src: object) -> None:
            if not isinstance(src, dict):
                return
            defaults = src.get("sampler_defaults")
            if not isinstance(defaults, dict):
                return
            clean: dict = {}
            if "repeat_penalty" in defaults:
                try:
                    clean["repeat_penalty"] = float(defaults["repeat_penalty"])
                except (TypeError, ValueError):
                    pass
            if "repeat_last_n" in defaults:
                try:
                    clean["repeat_last_n"] = int(defaults["repeat_last_n"])
                except (TypeError, ValueError):
                    pass
            if "no_repeat_ngram_size" in defaults:
                try:
                    clean["no_repeat_ngram_size"] = int(defaults["no_repeat_ngram_size"])
                except (TypeError, ValueError):
                    pass
            if clean:
                merged = dict(contract.get("sampler_defaults") or {})
                merged.update(clean)
                contract["sampler_defaults"] = merged

        candidates = [
            self.model_dir / "config.json",
            self.model_dir / "weights_manifest.json",
            _model_root_for_runtime(self.model_dir) / "config.json",
            _model_root_for_runtime(self.model_dir) / "weights_manifest.json",
        ]
        for path in candidates:
            if path is None or not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue

            cfg = data.get("config") if isinstance(data.get("config"), dict) else data
            if isinstance(cfg, dict):
                explicit_prefill = cfg.get("prefill_policy")
                if isinstance(explicit_prefill, str) and explicit_prefill.strip():
                    contract["prefill_policy"] = explicit_prefill.strip()
                    certified_batched_prefill = certified_batched_prefill or (
                        explicit_prefill.strip().lower() == "batched"
                        and (
                            cfg.get("prefill_policy_source") == "converter"
                            or str(cfg.get("recurrent_qkv_weight_dtype") or "").strip().lower() == "bf16"
                        )
                    )

                layer_kinds = cfg.get("layer_kinds")
                if (
                    contract["prefill_policy"] == "batched"
                    and not certified_batched_prefill
                    and isinstance(layer_kinds, list)
                    and any(str(kind).strip().lower() not in {"full_attention", "attention", "dense_attention"} for kind in layer_kinds)
                ):
                    contract["prefill_policy"] = "sequential_decode"
                _merge_sampler_defaults(cfg)

            template = data.get("template")
            if isinstance(template, dict):
                _merge_sampler_defaults(template)
                template_contract = template.get("contract")
                if isinstance(template_contract, dict):
                    _merge_sampler_defaults(template_contract)
                flags = template.get("flags")
                if isinstance(flags, dict):
                    template_prefill = flags.get("prefill_policy")
                    if (
                        not certified_batched_prefill
                        and isinstance(template_prefill, str)
                        and template_prefill.strip()
                    ):
                        template_prefill = template_prefill.strip()
                        # A model conversion may demote batched prefill after
                        # inspecting its concrete storage/layout contract.  A
                        # generic template default must not promote it again.
                        # Converter-selected batched prefill and the legacy
                        # BF16 contract take precedence over template defaults.
                        if (
                            template_prefill.lower() == "sequential_decode"
                            or str(contract.get("prefill_policy") or "").strip().lower()
                            != "sequential_decode"
                        ):
                            contract["prefill_policy"] = template_prefill

        # Certification/benchmark override for hybrid models whose packaged
        # template still defaults to sequential decode.  This is deliberately
        # opt-in until batched prefill is numerically certified for the model.
        force_batched = os.environ.get("CK_V8_FORCE_BATCHED_PREFILL", "")
        if force_batched and force_batched != "0":
            contract["prefill_policy"] = "batched"
        return contract

    def _configure_chat_template(self, mode: str) -> None:
        """Select chat template based on metadata or explicit override."""
        requested_mode = str(mode or "auto").strip().lower()
        fallback_contract = self._load_chat_contract()
        resolved_contract = resolve_chat_template_mode(requested_mode, fallback_contract)
        self.chat_contract = normalize_chat_contract(resolved_contract)

        if self.chat_contract is None:
            tokenizer_template = getattr(self.tokenizer, "chat_template", None)
            apply_template = getattr(self.tokenizer, "apply_chat_template", None)
            if (
                requested_mode in {"", "auto"}
                and isinstance(tokenizer_template, str)
                and tokenizer_template.strip()
                and callable(apply_template)
            ):
                self.use_chat_template = True
                self.chat_template_mode = "tokenizer"
                self.default_system_prompt = ""
                return
            self.use_chat_template = False
            self.chat_template_mode = "none"
            self.default_system_prompt = ""
            return

        self.use_chat_template = True
        if requested_mode in {"", "auto"}:
            resolved_name = str(self.chat_contract.get("name") or "auto").strip().lower()
            self.chat_template_mode = resolved_name or "auto"
        else:
            self.chat_template_mode = requested_mode
        self.default_system_prompt = str(self.chat_contract.get("default_system_prompt") or "")

    def _detect_eos_tokens(self):
        """Detect EOS (End-Of-Sequence) token IDs from tokenizer vocabulary.

        WHY THIS MATTERS:
        =================
        When generating text, we need to know when to STOP. EOS tokens signal
        "generation is complete." Without proper EOS detection:

        - Model generates forever (until max_tokens)
        - Or worse: stops immediately on common tokens

        BUG WE HAD (2025-01):
        =====================
        We assumed tokens 0,1,2 are always special (PAD, BOS, EOS) like in GPT-2.
        But in Qwen tokenizer:
            Token 0 = "!"
            Token 1 = '"'
            Token 2 = "#"

        So if model generated "Hello!" -> token "!" (ID=0) -> treated as EOS -> STOP
        Result: Only generated one token before stopping.

        FIX (2026-01): Model now exports stop tokens directly from GGUF metadata!
        Flow: GGUF -> manifest -> IR -> generated code -> ck_model_get_stop_tokens()
        This is the cleanest approach - no guessing, model tells us its stop tokens.

        Fallback: Only use low token IDs as fallback if NO model-specific EOS tokens found.
        """
        self.eos_tokens = set()

        # PREFERRED: Use model's exported stop tokens API (from GGUF metadata)
        # This is the cleanest approach - model tells us its EOS tokens directly.
        if hasattr(self, '_has_stop_tokens_api') and self._has_stop_tokens_api:
            try:
                num_stop = self.lib.ck_model_get_num_stop_tokens()
                if num_stop > 0:
                    stop_tokens_ptr = self.lib.ck_model_get_stop_tokens()
                    for i in range(num_stop):
                        self.eos_tokens.add(stop_tokens_ptr[i])

                # Also get explicit EOS/BOS IDs
                eos_id = self.lib.ck_model_get_eos_token_id()
                if eos_id >= 0:
                    self.eos_tokens.add(eos_id)

                # Chat templates may require turn-end markers as generation stops.
                self._add_chat_template_stop_tokens()

                # If we got stop tokens from the model, we're done
                if self.eos_tokens:
                    return
            except Exception:
                pass  # Fall through to tokenizer lookup

        # FALLBACK: Use tokenizer lookup (original method)
        if self.use_c_tokenizer:
            # For C tokenizer, use ck_model_lookup_token to find EOS IDs
            for name in self.EOS_TOKEN_NAMES:
                try:
                    text_bytes = name.encode('utf-8')
                    token_id = self.lib.ck_model_lookup_token(text_bytes)
                    if token_id >= 0:  # Valid token found
                        self.eos_tokens.add(token_id)
                except Exception:
                    pass
        else:
            # Try to get vocab from Python tokenizer
            vocab = None
            try:
                # HuggingFace tokenizer
                if hasattr(self.tokenizer, 'get_vocab'):
                    vocab = self.tokenizer.get_vocab()
                # Our GGUF tokenizer wrapper
                elif hasattr(self.tokenizer, '_tokenizer') and hasattr(self.tokenizer._tokenizer, 'vocab'):
                    vocab = self.tokenizer._tokenizer.vocab
            except Exception:
                pass

            if vocab:
                # Look for known EOS token names (model-specific)
                for name in self.EOS_TOKEN_NAMES:
                    if name in vocab:
                        self.eos_tokens.add(vocab[name])
            else:
                lookup = getattr(self.tokenizer, "lookup_token_id", None)
                if callable(lookup):
                    for name in self.EOS_TOKEN_NAMES:
                        try:
                            token_id = int(lookup(name))
                        except Exception:
                            token_id = -1
                        if token_id >= 0:
                            self.eos_tokens.add(token_id)

        # Prefer explicit exported special-token metadata before falling back to
        # generic lookup. Runtime chat policy should come from the exported
        # sidecar contract, not family-specific heuristics in ck_chat.py.
        special = self._load_tokenizer_contract()
        explicit_eos_id = special.get("eos_token_id")
        if explicit_eos_id is not None:
            try:
                self.eos_tokens.add(int(explicit_eos_id))
            except Exception:
                pass

        # Chat template specific turn-end stops (fallback path).
        self._add_chat_template_stop_tokens()

        # IMPORTANT: Only use low token IDs as fallback if we found NOTHING
        # Different tokenizers assign different meanings to low IDs!
        if not self.eos_tokens:
            self.eos_tokens.update([0, 1, 2])

    def _lookup_single_token_id(self, text: str) -> int:
        """Best-effort lookup for a token string that should map to one ID."""
        if not text:
            return -1

        # Direct C tokenizer lookup when available.
        if self.use_c_tokenizer:
            try:
                token_id = int(self.lib.ck_model_lookup_token(text.encode("utf-8")))
                if token_id >= 0:
                    return token_id
            except Exception:
                pass

        # Python tokenizer vocab lookup.
        vocab = None
        try:
            if hasattr(self.tokenizer, "get_vocab"):
                vocab = self.tokenizer.get_vocab()
            elif hasattr(self.tokenizer, "_tokenizer") and hasattr(self.tokenizer._tokenizer, "vocab"):
                vocab = self.tokenizer._tokenizer.vocab
        except Exception:
            vocab = None
        if isinstance(vocab, dict) and text in vocab:
            try:
                return int(vocab[text])
            except Exception:
                pass

        # Final fallback: only accept if the string encodes to exactly one token.
        try:
            token_ids = self.encode(text)
            if len(token_ids) == 1:
                return int(token_ids[0])
        except Exception:
            pass

        return -1

    def _add_chat_template_stop_tokens(self):
        """Add template-specific turn delimiters to stop token set."""
        contract = normalize_chat_contract(self.chat_contract) or self._load_chat_contract()
        for marker in list((contract or {}).get("token_stop_markers") or []):
            token_id = self._lookup_single_token_id(str(marker or ""))
            if token_id >= 0:
                self.eos_tokens.add(token_id)

    def is_eos_token(self, token_id: int) -> bool:
        """Check if token is an EOS token."""
        return token_id in self.eos_tokens

    def kv_cache_enable(self, capacity: Optional[int] = None) -> bool:
        if not self.has_kv_decode:
            return False
        if capacity is None:
            capacity = self.context_window
        ret = self.lib.ck_model_kv_cache_enable(int(capacity))
        return ret == 0

    def kv_cache_reset(self):
        if self.has_kv_decode:
            self.lib.ck_model_kv_cache_reset()

    def set_parity_token_index(self, idx: int):
        """Set current token index for parity dumps."""
        if self.has_parity and self.parity_dir:
            self.lib.parity_set_token_index(idx)

    def encode(self, text: str) -> list:
        """Tokenize text.

        Uses C tokenizer if available (faster), otherwise Python tokenizer.
        """
        if self.use_c_tokenizer:
            tokenizer_model = self._load_tokenizer_contract().get("tokenizer_model")
            text = _normalize_tokenizer_input(text, str(tokenizer_model or ""))
            # Use C tokenizer - encode directly into model's token buffer
            text_bytes = text.encode('utf-8')
            num_tokens = self.lib.ck_model_encode_text(text_bytes, len(text_bytes))
            # Read tokens back from model's internal buffer
            token_buf_ptr = self.lib.ck_model_get_token_buffer()
            if token_buf_ptr and num_tokens > 0:
                return [token_buf_ptr[i] for i in range(num_tokens)]
            return []
        else:
            encoded = self.tokenizer.encode(text)
            return list(encoded.ids if hasattr(encoded, "ids") else encoded)

    def encode_to_buffer(self, text: str) -> int:
        """Encode text directly into model's token buffer (C tokenizer only).

        Returns: number of tokens encoded
        """
        if self.use_c_tokenizer:
            tokenizer_model = self._load_tokenizer_contract().get("tokenizer_model")
            text = _normalize_tokenizer_input(text, str(tokenizer_model or ""))
            text_bytes = text.encode('utf-8')
            return self.lib.ck_model_encode_text(text_bytes, len(text_bytes))
        else:
            # Fallback: encode with Python, then we'd need to copy to buffer
            # This path shouldn't be hit in normal usage
            encoded = self.tokenizer.encode(text)
            token_ids = list(encoded.ids if hasattr(encoded, "ids") else encoded)
            return len(token_ids)

    def decode(self, token_ids: list, skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text.

        User-visible control tokens are not hardcoded here. If a run wants some
        special tokens to remain visible, they must be declared in the staged
        tokenizer sidecar/template artifacts for that run.
        """
        def _decode_chunk(chunk_ids: list[int]) -> str:
            if not chunk_ids:
                return ""
            if self.use_c_tokenizer:
                num_ids = len(chunk_ids)
                ids_array = (ctypes.c_int32 * num_ids)(*chunk_ids)
                out_buf = ctypes.create_string_buffer(num_ids * 16)
                out_len = self.lib.ck_model_decode_tokens(ids_array, num_ids, out_buf, len(out_buf))
                return out_buf.value[:out_len].decode("utf-8", errors="replace")
            decode_fn = getattr(self.tokenizer, "decode")
            try:
                return decode_fn(chunk_ids, skip_special_tokens=False)
            except TypeError:
                return decode_fn(chunk_ids)

        def _special_token_text(token_id: int) -> str:
            token_text = self.special_token_text_by_id.get(int(token_id))
            if token_text:
                return token_text
            piece = self.token_piece(token_id)
            if piece:
                return piece
            return _decode_chunk([int(token_id)])

        if not token_ids:
            return ""
        if not self.special_token_ids:
            return _decode_chunk([int(token_id) for token_id in token_ids])

        parts: List[str] = []
        chunk: List[int] = []

        def _flush_chunk() -> None:
            nonlocal chunk
            if not chunk:
                return
            parts.append(_decode_chunk(chunk))
            chunk = []

        for raw_token_id in token_ids:
            token_id = int(raw_token_id)
            if token_id in self.special_token_ids:
                _flush_chunk()
                if skip_special_tokens and token_id not in self.visible_special_token_ids:
                    continue
                parts.append(_special_token_text(token_id))
                continue
            chunk.append(token_id)

        _flush_chunk()
        return "".join(parts)

    def token_piece(self, token_id: int) -> Optional[str]:
        """Return raw vocabulary piece for a token ID when Python tokenizer is active."""
        if self.use_c_tokenizer or self.tokenizer is None:
            return None
        tid = int(token_id)

        # HuggingFace tokenizers.Tokenizer API
        id_to_token = getattr(self.tokenizer, "id_to_token", None)
        if callable(id_to_token):
            try:
                piece = id_to_token(tid)
                if isinstance(piece, str):
                    return piece
            except Exception:
                pass

        convert_ids_to_tokens = getattr(self.tokenizer, "convert_ids_to_tokens", None)
        if callable(convert_ids_to_tokens):
            try:
                piece = convert_ids_to_tokens(tid)
                if isinstance(piece, str):
                    return piece
            except Exception:
                pass

        # GGUF wrapper fallback (scripts/gguf_tokenizer.py)
        inner = getattr(self.tokenizer, "_tokenizer", None)
        toks = getattr(inner, "tokens", None)
        if isinstance(toks, list) and 0 <= tid < len(toks):
            piece = toks[tid]
            if isinstance(piece, str):
                return piece
        return None

    def format_chat_prompt(self, user_message: str, system_prompt: str = None) -> str:
        """Format user message with chat template for instruction models.

        WHY THIS IS NEEDED:
        ===================
        Language models predict "what comes next" - they don't inherently know
        they should answer questions. Without a chat template:

            Input:  "hello"
            Output: Random continuation (could be anything from training data)

        Instruction-tuned models (Qwen-Instruct, Llama-Instruct, etc.) are trained
        on conversations with specific markers. The model learns:
        - <|im_start|>user means "human is talking"
        - <|im_start|>assistant means "I should respond helpfully"

        With chat template:
            Input:  "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
            Output: "Hello! How can I help you today?"

        The weights don't "know" to be helpful - they learned patterns from
        training data that used this exact format.

        FORMAT (ChatML - used by Qwen, and many others):
        ================================================
        <|im_start|>system
        {system_prompt}<|im_end|>
        <|im_start|>user
        {user_message}<|im_end|>
        <|im_start|>assistant
        {model generates response here...}
        """
        return self.format_chat_conversation([("user", user_message)], system_prompt=system_prompt)

    def _resolve_contract_thinking_overrides(self, contract: dict) -> tuple[str, str, str]:
        """Resolve contract-driven prefixes for the active thinking mode."""
        thinking_mode = str(getattr(self, "thinking_mode", "auto") or "auto").strip().lower()
        default_mode = str(contract.get("thinking_mode_default") or "").strip().lower()
        resolved_mode = default_mode if thinking_mode in {"", "auto"} else thinking_mode

        def resolve(field: str) -> str:
            by_mode = contract.get(f"{field}_by_thinking_mode")
            override = by_mode.get(resolved_mode) if isinstance(by_mode, dict) else None
            return override if isinstance(override, str) else str(contract.get(field) or "")

        return resolve("conversation_prefix"), resolve("assistant_generation_prefix"), resolve("last_user_prefix")

    def format_chat_conversation(
        self,
        messages: List[tuple[str, str]],
        system_prompt: str = None,
    ) -> str:
        """Format a user/assistant conversation with the active chat template."""
        if not self.use_chat_template:
            if not messages:
                return ""
            return messages[-1][1]

        if self.chat_template_mode == "tokenizer":
            tokenizer_messages = []
            if system_prompt:
                tokenizer_messages.append({"role": "system", "content": str(system_prompt)})
            tokenizer_messages.extend(
                {"role": str(role), "content": str(content)}
                for role, content in messages
                if str(role) in {"system", "user", "assistant"}
            )
            return str(
                self.tokenizer.apply_chat_template(
                    tokenizer_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        contract = normalize_chat_contract(self.chat_contract) or self._load_chat_contract() or {}
        role_labels = contract.get("role_labels") if isinstance(contract.get("role_labels"), dict) else {}
        turn_prefix = str(contract.get("turn_prefix") or "")
        turn_suffix = str(contract.get("turn_suffix") or "")
        turn_prefix_by_role = (
            contract.get("turn_prefix_by_role")
            if isinstance(contract.get("turn_prefix_by_role"), dict)
            else {}
        )
        turn_suffix_by_role = (
            contract.get("turn_suffix_by_role")
            if isinstance(contract.get("turn_suffix_by_role"), dict)
            else {}
        )
        conversation_prefix, assistant_generation_prefix, last_user_prefix = self._resolve_contract_thinking_overrides(contract)
        system_prompt_mode = str(contract.get("system_prompt_mode") or "disabled").strip().lower()
        system_prompt_separator = str(contract.get("system_prompt_separator") or "\n\n")
        default_system_prompt = str(contract.get("default_system_prompt") or "")
        inject_default_system_prompt = bool(contract.get("inject_default_system_prompt"))
        render_empty_system_turn = bool(contract.get("render_empty_system_turn"))
        suppression_markers = [
            str(marker).lower()
            for marker in list(contract.get("last_user_prefix_suppression_markers") or [])
            if str(marker or "").strip()
        ]
        bos_prefix = str(contract.get("force_bos_text_if_tokenizer_add_bos_false") or "")

        system_messages: List[str] = []
        clean_messages: List[tuple[str, str]] = []
        for role, content in messages:
            role = str(role or "").strip().lower()
            if role == "system":
                text = str(content or "")
                if text:
                    system_messages.append(text)
                continue
            if role not in {"user", "assistant"}:
                continue
            clean_messages.append((role, str(content or "")))

        if system_prompt is None:
            if system_messages:
                system_prompt = system_prompt_separator.join(system_messages)
            elif inject_default_system_prompt:
                system_prompt = default_system_prompt
            else:
                system_prompt = ""
        else:
            system_prompt = str(system_prompt or "")
            if system_messages:
                if system_prompt:
                    system_prompt = system_prompt_separator.join([system_prompt] + system_messages)
                else:
                    system_prompt = system_prompt_separator.join(system_messages)

        if last_user_prefix:
            for idx in range(len(clean_messages) - 1, -1, -1):
                role, content = clean_messages[idx]
                if role != "user":
                    continue
                lowered = content.lower()
                if last_user_prefix.lower() not in lowered and not any(marker in lowered for marker in suppression_markers):
                    clean_messages[idx] = (role, f"{last_user_prefix}{content}")
                break

        if system_prompt and system_prompt_mode == "prepend_first_user":
            for idx, (role, content) in enumerate(clean_messages):
                if role != "user":
                    continue
                if content:
                    content = f"{system_prompt}{system_prompt_separator}{content}"
                else:
                    content = system_prompt
                clean_messages[idx] = (role, content)
                system_prompt = ""
                break

        def _render_turn(role: str, content: str) -> str:
            label = str(role_labels.get(role) or role)
            prefix = str(turn_prefix_by_role.get(role, turn_prefix)).replace("{role}", label)
            suffix = str(turn_suffix_by_role.get(role, turn_suffix))
            return f"{prefix}{content}{suffix}"

        prompt = ""
        if bos_prefix:
            special = self._load_tokenizer_contract()
            if not bool(special.get("add_bos_token", False)):
                prompt += bos_prefix
        prompt += conversation_prefix

        if (system_prompt or render_empty_system_turn) and system_prompt_mode == "dedicated_turn":
            prompt += _render_turn("system", system_prompt)

        for role, content in clean_messages:
            prompt += _render_turn(role, content)

        prompt += assistant_generation_prefix
        if prompt:
            return prompt

        if not clean_messages:
            return ""
        return clean_messages[-1][1]

    def default_stop_text_markers(self) -> List[str]:
        """Return decoded-text stop markers implied by the active chat template."""
        contract = normalize_chat_contract(self.chat_contract) or self._load_chat_contract()
        return [str(marker) for marker in list((contract or {}).get("stop_text_markers") or []) if str(marker or "")]

    def default_min_new_tokens(self) -> int:
        """Return the contract-driven minimum response length before allowing stop tokens."""
        contract = normalize_chat_contract(self.chat_contract) or self._load_chat_contract()
        try:
            return max(0, int((contract or {}).get("min_response_tokens") or 0))
        except Exception:
            return 0

    def forward(self, token_ids: list) -> np.ndarray:
        """Run forward pass and return logits for last position."""
        n = len(token_ids)
        tokens = (ctypes.c_int32 * n)(*token_ids)

        if self.lib.ck_model_embed_tokens(tokens, n) != 0:
            raise RuntimeError(f"ck_model_embed_tokens failed for {n} tokens")
        if self.lib.ck_model_forward(None) != 0:
            raise RuntimeError("ck_model_forward failed")

        # Get logits pointer
        logits_ptr = self.lib.ck_model_get_logits()
        active_tokens = self.lib.ck_model_get_active_tokens()
        stride = self.logits_stride if self.logits_stride is not None else self.vocab_size
        if stride <= 0:
            logits_array = np.ctypeslib.as_array(logits_ptr, shape=(self.vocab_size,))
            return logits_array.copy()

        # Get last position logits (stride-aware)
        active = max(int(active_tokens), 1)
        last_pos_offset = (active - 1) * stride
        logits_array = np.ctypeslib.as_array(logits_ptr, shape=(active * stride,))
        return logits_array[last_pos_offset:last_pos_offset + self.vocab_size].copy()

    def prefill(self, token_ids: list) -> np.ndarray:
        """Prefill KV cache by running a full forward once (returns last logits)."""
        return self.forward(token_ids)

    def decode_step(self, token_id: int) -> np.ndarray:
        """Decode one token using KV cache (returns logits for that token)."""
        ret = self.lib.ck_model_decode(ctypes.c_int32(int(token_id)), None)
        if ret != 0:
            raise RuntimeError(f"ck_model_decode failed (code {ret})")

        logits_ptr = self.lib.ck_model_get_logits()
        active_tokens = self.lib.ck_model_get_active_tokens()
        stride = self.logits_stride if self.logits_stride is not None else self.vocab_size
        if stride <= 0:
            logits_array = np.ctypeslib.as_array(logits_ptr, shape=(self.vocab_size,))
            return logits_array.copy()

        active = max(int(active_tokens), 1)
        last_pos_offset = (active - 1) * stride
        logits_array = np.ctypeslib.as_array(logits_ptr, shape=(active * stride,))
        return logits_array[last_pos_offset:last_pos_offset + self.vocab_size].copy()

    def free(self):
        """Free model resources."""
        tok_free = getattr(self.tokenizer, "free", None)
        if callable(tok_free):
            tok_free()
        if self.lib:
            self.lib.ck_model_free()


def sample_top_k(
    logits: np.ndarray,
    k: int = 40,
    temperature: float = 0.7,
    recent_tokens: Optional[List[int]] = None,
    repeat_penalty: float = 1.0,
    repeat_last_n: int = 64,
    no_repeat_ngram_size: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> int:
    """Sample with top-k plus optional repeat-penalty, top-p, and min-p filters."""
    scores = logits.astype(np.float64).copy()

    if repeat_penalty > 1.0 and recent_tokens:
        recent = recent_tokens[-max(1, int(repeat_last_n)):]
        for token_id in set(recent):
            if token_id < 0 or token_id >= scores.shape[0]:
                continue
            if scores[token_id] > 0:
                scores[token_id] /= repeat_penalty
            else:
                scores[token_id] *= repeat_penalty

    if no_repeat_ngram_size and recent_tokens:
        n = int(no_repeat_ngram_size)
        if n >= 2 and len(recent_tokens) >= n - 1:
            prefix = list(recent_tokens[-(n - 1):])
            banned: set[int] = set()
            for i in range(0, len(recent_tokens) - n + 1):
                if recent_tokens[i:i + n - 1] == prefix:
                    banned.add(int(recent_tokens[i + n - 1]))
            for token_id in banned:
                if 0 <= token_id < scores.shape[0]:
                    scores[token_id] = -np.inf

    if temperature <= 0:
        return int(np.argmax(scores))

    scores /= temperature
    k = max(1, min(int(k), scores.shape[0]))

    top_k_indices = np.argpartition(scores, -k)[-k:]
    top_k_scores = scores[top_k_indices]
    top_k_scores = top_k_scores - np.max(top_k_scores)
    probs = np.exp(top_k_scores)
    probs_sum = probs.sum()
    if probs_sum <= 0 or not np.isfinite(probs_sum):
        return int(top_k_indices[np.argmax(top_k_scores)])
    probs /= probs_sum

    if min_p > 0.0:
        max_prob = float(np.max(probs))
        keep = probs >= (max_prob * float(min_p))
        if np.any(keep):
            top_k_indices = top_k_indices[keep]
            probs = probs[keep]
            probs /= probs.sum()

    if top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cdf = np.cumsum(sorted_probs)
        cutoff = int(np.searchsorted(cdf, float(top_p), side="right")) + 1
        cutoff = max(1, min(cutoff, sorted_probs.shape[0]))
        keep_order = order[:cutoff]
        top_k_indices = top_k_indices[keep_order]
        probs = probs[keep_order]
        probs /= probs.sum()

    idx = np.random.choice(len(top_k_indices), p=probs)
    return int(top_k_indices[idx])


def _escape_text_for_display(text: str, ascii_only: bool = False, escape_newlines: bool = False) -> str:
    """Render text safely for terminal display (no control-char side effects)."""
    if not text:
        return ""
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "\n":
            if escape_newlines:
                out.append("\\n")
            else:
                out.append("\n")
            continue
        if ch == "\r":
            out.append("\\r")
            continue
        if ch == "\t":
            out.append("\\t")
            continue
        if code < 0x20 or code == 0x7F:
            out.append(f"\\x{code:02x}")
            continue
        if ch == "\ufffd":
            out.append("\\uFFFD")
            continue
        if ascii_only and code > 0x7E:
            if code <= 0xFFFF:
                out.append(f"\\u{code:04X}")
            else:
                out.append(f"\\U{code:08X}")
            continue
        out.append(ch)
    return "".join(out)


def _trim_repeated_suffix(text: str) -> Optional[tuple[str, str]]:
    """Trim one obviously repeated trailing line/paragraph block from generated text."""
    normalized = text.rstrip()
    if len(normalized) < 48:
        return None

    for sep, label in (("\n\n", "paragraph"), ("\n", "line")):
        parts = normalized.split(sep)
        if len(parts) < 3:
            continue
        last = str(parts[-1]).strip()
        if len(last) < 12:
            continue
        repeat_count = 1
        idx = len(parts) - 2
        while idx >= 0 and str(parts[idx]).strip() == last:
            repeat_count += 1
            idx -= 1
        if repeat_count < 3:
            continue
        trimmed = sep.join(parts[:-1]).rstrip()
        if not trimmed:
            continue
        return trimmed, f"{label} repetition"
    return None


def _detect_token_ngram_repetition(tokens: List[int],
                                   min_ngram: int = 3,
                                   max_ngram: int = 16,
                                   min_repeats: int = 4) -> Optional[str]:
    """Detect repeated token phrases that do not necessarily align to lines."""
    if len(tokens) < min_ngram * min_repeats:
        return None

    max_n = min(max_ngram, len(tokens) // min_repeats)
    for n in range(max_n, min_ngram - 1, -1):
        tail = tokens[-n:]
        repeats = 1
        start = len(tokens) - (2 * n)
        while start >= 0 and tokens[start:start + n] == tail:
            repeats += 1
            start -= n
        if repeats >= min_repeats:
            return f"token {n}-gram repetition"
    return None


def _normalize_visible_chat_markup(text: str) -> str:
    """Collapse obviously duplicated visible chat markers into a cleaner display form."""
    if not text or "<think>" not in text:
        return text

    normalized = text
    leading_think = re.match(r"^(?P<lead>\s*)(?:<think>\s*)+", normalized)
    if leading_think is not None:
        lead = str(leading_think.group("lead") or "")
        remainder = normalized[leading_think.end():].lstrip("\n")
        normalized = f"{lead}<think>\n{remainder}"

    normalized = re.sub(r"(?:\s*</think>\s*){2,}", "\n</think>\n\n", normalized)
    return normalized


def _strip_trailing_decode_artifacts(text: str) -> str:
    """Remove invalid UTF-8 replacement tails without hiding valid thinking text."""
    if not text:
        return text
    # The byte-fallback tokenizer can occasionally surface an invalid trailing
    # fragment as U+FFFD plus byte-mapped glyphs. Keep normal content intact.
    return re.sub(r"\s*\ufffd[\u0100-\u01ff\ufffd]*\s*$", "", text)


def _style_thinking_for_terminal(text: str, *, enabled: bool = True) -> str:
    """Dim visible <think> blocks while preserving the exact generated text."""
    if not enabled or not text or "<think>" not in text:
        return text

    dim = "\033[90m"
    reset = "\033[0m"
    out: List[str] = []
    pos = 0
    lower = text.lower()

    while pos < len(text):
        start = lower.find("<think>", pos)
        if start < 0:
            out.append(text[pos:])
            break
        out.append(text[pos:start])
        end = lower.find("</think>", start)
        if end < 0:
            out.append(dim)
            out.append(text[start:])
            out.append(reset)
            break
        end += len("</think>")
        out.append(dim)
        out.append(text[start:end])
        out.append(reset)
        pos = end

    return "".join(out)


def _piece_for_debug(piece: str) -> str:
    """Render raw vocab pieces in a byte/escape form for easier debugging."""
    if not piece:
        return ""
    out: List[str] = []
    for ch in piece:
        code = ord(ch)
        if ch == "\n":
            out.append("\\n")
            continue
        if ch == "\r":
            out.append("\\r")
            continue
        if ch == "\t":
            out.append("\\t")
            continue
        if 0x20 <= code <= 0x7E:
            out.append(ch)
            continue
        if code <= 0xFF:
            out.append(f"\\x{code:02X}")
            continue
        if code <= 0xFFFF:
            out.append(f"\\u{code:04X}")
        else:
            out.append(f"\\U{code:08X}")
    return "".join(out)


def generate(model: CKModel, prompt: str, max_tokens: int = 50,
             temperature: float = 0.7, verbose: bool = False,
             show_stats: bool = True,
             validator: Optional['AutoValidator'] = None,
             check_every_n: int = 20,
             no_prefill: bool = False,
             safe_display: bool = True,
             ascii_display: bool = False,
             escape_newlines: bool = False,
             show_token_ids: bool = False,
             show_token_pieces: bool = False,
             top_k: int = 40,
             top_p: float = 1.0,
             min_p: float = 0.0,
             repeat_penalty: float = 1.05,
             repeat_last_n: int = 64,
             no_repeat_ngram_size: int = 0,
             min_new_tokens: int = 0,
             stop_on_text: Optional[List[str]] = None,
             speculative: Optional[SpeculativeConfig] = None,
             trace: Optional[dict] = None) -> str:
    """Generate text from prompt.

    Args:
        validator: Optional AutoValidator for gibberish detection
        check_every_n: Check for gibberish every N tokens
    """
    # Tokenize prompt
    token_ids = model.encode(prompt)
    prompt_tokens = len(token_ids)

    # Track generated tokens for validation
    generated_tokens: List[int] = []
    generated_text: str = ""
    gibberish_detected: bool = False
    stop_markers = [m for m in (stop_on_text or []) if isinstance(m, str) and m]
    stopped_on_text: Optional[str] = None
    stop_reason: Optional[str] = None
    displayed_chars = 0
    display_decoder = codecs.getincrementaldecoder("utf-8")("strict")

    if verbose:
        print(f"[Prompt tokens: {prompt_tokens}]")

    generated = []
    sample_times = []
    decode_times = []
    draft_times = []
    speculative_stats = {
        "drafted": 0,
        "accepted": 0,
        "rejected": 0,
        "batches": 0,
    }
    prefill_time = 0.0
    start_time = time.time()

    lookup = PromptLookup() if speculative is not None and speculative.draft_model is None else None
    if speculative is not None:
        if temperature != 0:
            raise ValueError("speculative decoding currently requires greedy mode: set --temperature 0")
        if not model.has_kv_decode or (lookup is None and not speculative.draft_model.has_kv_decode):
            raise ValueError("speculative decoding requires KV decode support on both target and draft models")

    def _first_text_stop() -> Optional[tuple[int, str]]:
        hit_index: Optional[int] = None
        hit_marker: Optional[str] = None
        if not stop_markers:
            return None
        for marker in stop_markers:
            idx = generated_text.find(marker)
            if idx == -1:
                continue
            if hit_index is None or idx < hit_index or (idx == hit_index and hit_marker is not None and len(marker) > len(hit_marker)):
                hit_index = idx
                hit_marker = marker
        if hit_index is None or hit_marker is None:
            return None
        return hit_index, hit_marker

    def _response_text() -> str:
        hit = _first_text_stop()
        if hit is None:
            return _strip_trailing_decode_artifacts(_normalize_visible_chat_markup(generated_text))
        return _strip_trailing_decode_artifacts(_normalize_visible_chat_markup(generated_text[:hit[0]]))

    def _displayable_text(force: bool = False) -> str:
        hit = _first_text_stop()
        if hit is not None:
            return _normalize_visible_chat_markup(generated_text[:hit[0]])
        if force or not stop_markers:
            return _normalize_visible_chat_markup(generated_text)

        overlap = 0
        for marker in stop_markers:
            max_prefix = min(len(marker) - 1, len(generated_text))
            for prefix_len in range(max_prefix, 0, -1):
                if generated_text.endswith(marker[:prefix_len]):
                    overlap = max(overlap, prefix_len)
                    break
        if overlap:
            return _normalize_visible_chat_markup(generated_text[:-overlap])
        return _normalize_visible_chat_markup(generated_text)

    def _flush_text_output(force: bool = False) -> None:
        nonlocal displayed_chars, display_decoder
        if show_token_ids:
            return
        # Cumulative decoding can temporarily end in U+FFFD when one token
        # carries only the first bytes of a UTF-8 scalar. Do not advance the
        # display cursor past that unstable suffix; the next cumulative decode
        # may replace it with the completed character. At EOS the same rule
        # drops a permanently incomplete fragment.
        visible_text = _strip_trailing_decode_artifacts(_displayable_text(force=force))
        if displayed_chars > len(visible_text):
            displayed_chars = len(visible_text)
        chunk = visible_text[displayed_chars:]
        if not chunk:
            return
        if safe_display:
            try:
                pending = display_decoder.decode(chunk.encode("utf-8", errors="surrogatepass"), final=force)
            except UnicodeError:
                pending = chunk.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
                pending = _strip_trailing_decode_artifacts(pending) if force else pending.replace("\ufffd", "")
                display_decoder = codecs.getincrementaldecoder("utf-8")("strict")
            display_text = _escape_text_for_display(
                pending, ascii_only=ascii_display, escape_newlines=escape_newlines
            )
            display_text = _strip_trailing_decode_artifacts(display_text)
        else:
            display_text = chunk
        display_text = _style_thinking_for_terminal(
            display_text,
            enabled=safe_display and not ascii_display and not escape_newlines and sys.stdout.isatty(),
        )
        print(display_text, end='', flush=True)
        displayed_chars = len(visible_text)

    def _check_text_stop() -> bool:
        nonlocal stopped_on_text, stop_reason
        hit = _first_text_stop()
        if hit is None:
            return False
        stopped_on_text = hit[1]
        stop_reason = f"text marker {hit[1]!r}"
        return True

    def _check_repetition_stop() -> bool:
        nonlocal generated_text, stop_reason
        if show_token_ids:
            return False
        token_repeat = _detect_token_ngram_repetition(generated_tokens)
        if token_repeat is not None:
            stop_reason = token_repeat
            return True
        trimmed = _trim_repeated_suffix(generated_text)
        if trimmed is None:
            return False
        generated_text = trimmed[0]
        stop_reason = trimmed[1]
        return True

    def _sample_next_token(logits: np.ndarray, step_idx: int) -> int:
        next_token = sample_top_k(
            logits,
            k=top_k,
            temperature=temperature,
            recent_tokens=token_ids,
            repeat_penalty=repeat_penalty,
            repeat_last_n=repeat_last_n,
            no_repeat_ngram_size=no_repeat_ngram_size,
            top_p=top_p,
            min_p=min_p,
        )
        if step_idx >= int(min_new_tokens) or not model.eos_tokens or not model.is_eos_token(next_token):
            return next_token

        masked_logits = logits.copy()
        masked_any = False
        for token_id in model.eos_tokens:
            if 0 <= int(token_id) < masked_logits.shape[0]:
                masked_logits[int(token_id)] = -np.inf
                masked_any = True
        if not masked_any or not np.isfinite(masked_logits).any():
            return next_token
        return sample_top_k(
            masked_logits,
            k=top_k,
            temperature=temperature,
            recent_tokens=token_ids,
            repeat_penalty=repeat_penalty,
            repeat_last_n=repeat_last_n,
            no_repeat_ngram_size=no_repeat_ngram_size,
            top_p=top_p,
            min_p=min_p,
        )

    def _append_generated_token(next_token: int, step_idx: int) -> bool:
        nonlocal generated_text, stop_reason, gibberish_detected
        if model.is_eos_token(next_token):
            stop_reason = f"eos token {int(next_token)}"
            return True
        generated.append(next_token)
        generated_tokens.append(next_token)
        token_ids.append(next_token)
        token_text = model.decode([next_token])
        generated_text = model.decode(generated_tokens)
        if _check_repetition_stop():
            return True
        if show_token_ids:
            display_text = _escape_text_for_display(
                token_text, ascii_only=ascii_display, escape_newlines=escape_newlines
            ) if safe_display else token_text
            if show_token_pieces:
                piece = model.token_piece(next_token)
                piece_txt = _piece_for_debug(piece if piece is not None else "?")
                print(f"<{next_token}|{piece_txt}:{display_text}>", end='', flush=True)
            else:
                print(f"<{next_token}:{display_text}>", end='', flush=True)
        else:
            _flush_text_output(force=False)
        if _check_text_stop():
            return True

        if validator and (step_idx + 1) % check_every_n == 0 and len(generated_tokens) >= 10:
            if AUTO_VALIDATE_AVAILABLE and quick_check(generated_text):
                result = detect_gibberish(tokens=generated_tokens, text=generated_text,
                                         vocab_size=model.vocab_size)
                if result.is_gibberish and result.confidence > 0.5:
                    gibberish_detected = True
                    print(f"\n\033[91m[GIBBERISH DETECTED at token {step_idx+1}]\033[0m")
                    return True

        if len(token_ids) >= model.context_window - 1:
            stop_reason = "context window reached"
            return True
        return False

    def _draft_tokens_from_current_prefix(draft_model: CKModel, prefix_tokens: List[int], count: int) -> List[int]:
        """Return greedy draft tokens from a fresh draft KV state."""
        if not prefix_tokens:
            return []
        draft_model.kv_cache_reset()
        t0 = time.time()
        logits = draft_model.prefill(prefix_tokens)
        out: List[int] = []
        for _ in range(max(1, int(count))):
            token_id = int(np.argmax(logits))
            if draft_model.is_eos_token(token_id):
                break
            out.append(token_id)
            if len(prefix_tokens) + len(out) >= min(model.context_window, draft_model.context_window) - 1:
                break
            logits = draft_model.decode_step(token_id)
        draft_times.append(time.time() - t0)
        return out

    if model.has_kv_decode and model.kv_cache_enable():
        use_sequential_prefill = bool(
            no_prefill or str(getattr(model, "prefill_policy", "batched")).strip().lower() == "sequential_decode"
        )
        # Each generate() call is a fresh prompt pass.
        # Reset KV state so prior turns do not leak into the new prefill/decode.
        model.kv_cache_reset()
        # KV-cache path: prefill once, then decode token-by-token.
        t0 = time.time()
        if use_sequential_prefill:
            # Slow path: feed prompt tokens via decode to avoid prefill crashes
            logits = None
            for idx, tok in enumerate(token_ids):
                model.set_parity_token_index(idx)
                logits = model.decode_step(tok)
        else:
            model.set_parity_token_index(0)  # Token 0 for prefill output
            logits = model.prefill(token_ids)
        prefill_time = time.time() - t0

        if trace is not None:
            trace["prefill_tokens"] = model.lib.ck_model_get_active_tokens() if hasattr(model, "lib") else None
        i = 0
        while i < max_tokens:
            if speculative is not None:
                draft_count = min(speculative.draft_tokens, int(max_tokens) - i)
                speculative_stats["batches"] += 1
                if lookup is not None:
                    t_draft = time.perf_counter()
                    draft_tokens = lookup.propose(token_ids, draft_count)
                    draft_times.append(time.perf_counter() - t_draft)
                else:
                    draft_tokens = _draft_tokens_from_current_prefix(speculative.draft_model, list(token_ids), draft_count)
                speculative_stats["drafted"] += len(draft_tokens)
                rejected = False

                for draft_token in draft_tokens:
                    t_sample = time.time()
                    verifier_token = _sample_next_token(logits, i)
                    sample_times.append(time.time() - t_sample)
                    if int(draft_token) == int(verifier_token):
                        speculative_stats["accepted"] += 1
                        if _append_generated_token(int(draft_token), i):
                            rejected = True
                            break
                        model.set_parity_token_index(prompt_tokens + i)
                        t_decode = time.time()
                        logits = model.decode_step(int(draft_token))
                        decode_times.append(time.time() - t_decode)
                        i += 1
                        continue

                    speculative_stats["rejected"] += 1
                    rejected = True
                    if _append_generated_token(int(verifier_token), i):
                        i += 1
                        break
                    model.set_parity_token_index(prompt_tokens + i)
                    t_decode = time.time()
                    logits = model.decode_step(int(verifier_token))
                    decode_times.append(time.time() - t_decode)
                    i += 1
                    break

                if stop_reason is not None or gibberish_detected or len(token_ids) >= model.context_window - 1:
                    break

                # Empty proposals (including draft EOS) require a target step.

                if not rejected and i < max_tokens:
                    t_sample = time.time()
                    verifier_token = _sample_next_token(logits, i)
                    sample_times.append(time.time() - t_sample)
                    if _append_generated_token(int(verifier_token), i):
                        i += 1
                        break
                    model.set_parity_token_index(prompt_tokens + i)
                    t_decode = time.time()
                    logits = model.decode_step(int(verifier_token))
                    decode_times.append(time.time() - t_decode)
                    i += 1
                continue

            # Sample
            t_sample = time.time()
            next_token = _sample_next_token(logits, i)
            sample_times.append(time.time() - t_sample)

            if _append_generated_token(next_token, i):
                break

            # Set parity token index before decode
            model.set_parity_token_index(prompt_tokens + i)

            # Decode step
            t_decode = time.time()
            logits = model.decode_step(next_token)
            decode_times.append(time.time() - t_decode)
            i += 1
    else:
        for i in range(max_tokens):
            # Forward pass (first is prefill, rest are decode)
            t0 = time.time()
            logits = model.forward(token_ids)
            fwd_time = time.time() - t0

            if i == 0:
                prefill_time = fwd_time
            else:
                decode_times.append(fwd_time)

            # Sample next token
            t_sample = time.time()
            next_token = _sample_next_token(logits, i)
            sample_times.append(time.time() - t_sample)

            if _append_generated_token(next_token, i):
                break

    total_time = time.time() - start_time
    gen_count = len(generated)
    _flush_text_output(force=True)
    if stop_reason is None and gen_count >= int(max_tokens):
        stop_reason = "max_tokens reached"

    # Final gibberish check and validation
    if validator and not gibberish_detected and len(generated_tokens) >= 10:
        if AUTO_VALIDATE_AVAILABLE:
            result = detect_gibberish(tokens=generated_tokens, text=generated_text,
                                     vocab_size=model.vocab_size)
            if result.is_gibberish and result.confidence > 0.5:
                gibberish_detected = True
                print(f"\n\033[91m[GIBBERISH DETECTED in final output]\033[0m")

    # Run validation if gibberish was detected
    if gibberish_detected and validator and AUTO_VALIDATE_AVAILABLE:
        print()  # newline
        if not validator.check_output(tokens=generated_tokens, text=generated_text,
                                     vocab_size=model.vocab_size):
            validator.run_validation()
            validator.print_debug_instructions()

    # Print statistics (llama.cpp style)
    if show_stats and gen_count > 0:
        print()  # newline after generated text

        # Prefill stats
        prefill_ms = prefill_time * 1000
        prefill_ms_per_token = prefill_ms / prompt_tokens if prompt_tokens > 0 else 0
        prefill_tps = prompt_tokens / prefill_time if prefill_time > 0 else 0

        # Decode stats
        total_decode_time = sum(decode_times) if decode_times else 0
        decode_ms = total_decode_time * 1000
        decode_count = len(decode_times)
        decode_ms_per_token = decode_ms / decode_count if decode_count > 0 else 0
        decode_tps = decode_count / total_decode_time if total_decode_time > 0 else 0

        # Sample stats
        total_sample_time = sum(sample_times) if sample_times else 0
        sample_ms = total_sample_time * 1000
        sample_count = len(sample_times)
        sample_ms_per_token = sample_ms / sample_count if sample_count > 0 else 0
        draft_ms = sum(draft_times) * 1000
        draft_line = ""
        if speculative is not None:
            drafted = int(speculative_stats["drafted"])
            accepted = int(speculative_stats["accepted"])
            accept_rate = (accepted / drafted * 100.0) if drafted > 0 else 0.0
            draft_line = (
                f"\n speculative: {draft_ms:8.2f} ms / {int(speculative_stats['batches']):4d} batches "
                f"({accepted}/{drafted} accepted, {accept_rate:5.1f}%, {int(speculative_stats['rejected'])} rejected)"
            )

        # Total stats
        total_ms = total_time * 1000
        total_tokens = prompt_tokens + gen_count

        print(f"\n\033[90m" +
              f"prompt eval: {prefill_ms:8.2f} ms / {prompt_tokens:4d} tokens ({prefill_ms_per_token:7.2f} ms/tok, {prefill_tps:7.2f} tok/s)\n" +
              f"      decode: {decode_ms:8.2f} ms / {decode_count:4d} runs   ({decode_ms_per_token:7.2f} ms/tok, {decode_tps:7.2f} tok/s)\n" +
              f"      sample: {sample_ms:8.2f} ms / {sample_count:4d} runs   ({sample_ms_per_token:7.2f} ms/tok)\n" +
              f"       total: {total_ms:8.2f} ms / {total_tokens:4d} tokens" +
              draft_line +
              f"\033[0m")

    elif verbose:
        tokens_per_sec = gen_count / total_time if total_time > 0 else 0
        print(f"\n[Generated {gen_count} tokens in {total_time:.2f}s ({tokens_per_sec:.1f} tok/s)]")
    if verbose and stopped_on_text:
        print(f"[Stop marker hit: {stopped_on_text!r}]")
    if (verbose or show_stats) and stop_reason:
        print(f"\033[90mstop: {stop_reason}\033[0m")

    if trace is not None:
        trace.update(token_ids=list(generated_tokens), prompt_ids=list(token_ids[:prompt_tokens]),
                     stop_reason=stop_reason, prefill_seconds=prefill_time, draft_seconds=sum(draft_times),
                     target_decode_calls=len(decode_times), **speculative_stats)
    return _response_text()


_CHAT_REPL_COMMANDS = frozenset(
    {"/exit", "/quit", "exit", "quit", "/help", "/stats", "/validate"}
)


def _read_interactive_turn(
    *,
    multiline_input: bool,
    input_fn: Callable[[str], str] = input,
) -> str:
    """Read one complete REPL turn without splitting multiline paste input."""
    if not multiline_input:
        return input_fn("\033[92mYou: \033[0m").strip()

    lines: List[str] = []
    prompt = "\033[92mYou [multiline]: \033[0m"
    while True:
        line = input_fn(prompt if not lines else "\033[92m... \033[0m")
        stripped = line.strip()
        if not lines and stripped.lower() in _CHAT_REPL_COMMANDS:
            return stripped
        if stripped in {"/", "/send"}:
            return "\n".join(lines).strip()
        lines.append(line.rstrip("\r\n"))


def chat_loop(model: CKModel, temperature: float = 0.7, max_tokens: int = 100,
              show_stats: bool = True, validator: Optional['AutoValidator'] = None,
              no_prefill: bool = False, safe_display: bool = True,
              ascii_display: bool = False, escape_newlines: bool = False,
              show_token_ids: bool = False,
              show_token_pieces: bool = False,
              top_k: int = 40,
              top_p: float = 1.0,
              min_p: float = 0.0,
              repeat_penalty: float = 1.0,
              repeat_last_n: int = 64,
              no_repeat_ngram_size: int = 0,
              memory_enabled: bool = False,
              multiline_input: bool = False,
              stop_on_text: Optional[List[str]] = None,
              speculative: Optional[SpeculativeConfig] = None,
              input_fn: Callable[[str], str] = input,
              generate_fn: Optional[Callable] = None):
    """Interactive chat loop."""
    print("\n" + "=" * 60)
    print("  C-Kernel-Engine Chat")
    commands = "/exit, /help, /stats"
    if validator:
        commands += ", /validate"
    print(f"  Type your message and press Enter. Commands: {commands}")
    if memory_enabled:
        print("  Memory: ON (--memory keeps previous prompts)")
    else:
        print("  Memory: OFF (use --memory to keep previous prompts and full chat history)")
    if multiline_input:
        print("  Multiline input: ON (finish each turn with /send or / on its own line)")
    print("=" * 60 + "\n")

    conversation = []

    while True:
        try:
            user_input = _read_interactive_turn(
                multiline_input=multiline_input,
                input_fn=input_fn,
            )
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ['/exit', '/quit', 'exit', 'quit']:
            print("Goodbye!")
            break

        if user_input.lower() == '/help':
            print("  Commands:")
            print("    /exit, /quit  - Exit the chat")
            print("    /stats        - Toggle performance stats display")
            if validator:
                print("    /validate     - Run manual kernel validation")
            print("    /help         - Show this help")
            continue

        if user_input.lower() == '/stats':
            show_stats = not show_stats
            print(f"  Performance stats: {'ON' if show_stats else 'OFF'}")
            continue

        if user_input.lower() == '/validate' and validator:
            print("\n  \033[96mRunning manual validation...\033[0m")
            validator.run_validation()
            validator.print_debug_instructions()
            continue

        if memory_enabled:
            conversation.append(("user", user_input))
            prompt = model.format_chat_conversation(conversation)
        else:
            prompt = model.format_chat_prompt(user_input)

        # Generate response
        print("\033[94mAssistant: \033[0m", end='', flush=True)
        response = (generate_fn or generate)(model, prompt, max_tokens=max_tokens,
                          temperature=temperature, verbose=False,
                          show_stats=show_stats, validator=validator,
                          no_prefill=no_prefill,
                          safe_display=safe_display,
                          ascii_display=ascii_display,
                          escape_newlines=escape_newlines,
                          show_token_ids=show_token_ids,
                          show_token_pieces=show_token_pieces,
                          top_k=top_k,
                          top_p=top_p,
                          min_p=min_p,
                          repeat_penalty=repeat_penalty,
                          repeat_last_n=repeat_last_n,
                          no_repeat_ngram_size=no_repeat_ngram_size,
                          min_new_tokens=model.default_min_new_tokens() if model.use_chat_template else 0,
                          stop_on_text=stop_on_text,
                          speculative=speculative)
        print()
        if memory_enabled:
            conversation.append(("assistant", response))


def warn_legacy_repl() -> None:
    """Keep imports, one-shot prompts and machine-readable stdout unchanged."""
    print(
        "Warning: the Python text REPL is deprecated and scheduled for retirement. "
        "For a compiled v8 chat bundle, run make ck-cli-v8 then "
        "build/ck-cli-v8 --bundle MODEL_DIR (optional --memory and --multiline-input). "
        "Keep using Python for automatic validation and unsupported sampling options.",
        file=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(description="C-Kernel-Engine Chat Interface")
    parser.add_argument("--model-dir", required=True, help="Path to model directory")
    parser.add_argument("--gguf", help="Path to GGUF file (for tokenizer extraction)")
    parser.add_argument("--prompt", help="Single prompt (non-interactive mode)")
    parser.add_argument("--max-tokens", type=int, default=100, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling size (default: 40)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p nucleus sampling (default: 1.0)")
    parser.add_argument("--min-p", type=float, default=0.0, help="Min-p filter as fraction of max prob (default: 0.0)")
    parser.add_argument("--repeat-penalty", type=float, default=None, help="Repeat penalty >1.0 reduces looping (model default when omitted)")
    parser.add_argument("--repeat-last-n", type=int, default=None, help="Window size for repeat penalty (model default when omitted)")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=None, help="Block tokens that repeat an n-gram of this size (model default when omitted)")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--stats", action="store_true", default=True,
                       help="Show performance stats (default: on)")
    parser.add_argument("--no-stats", action="store_false", dest="stats",
                       help="Disable performance stats")
    parser.add_argument("--parity", action="store_true",
                       help="Save intermediate buffers for comparison (requires --parity in codegen)")
    parser.add_argument("--parity-dir",
                       help="Directory for parity dumps (default: model-dir/parity)")
    parser.add_argument("--validate", action="store_true",
                       help="Enable auto-validation: detect gibberish and run staged validation")
    parser.add_argument("--check-every", type=int, default=20,
                       help="Check for gibberish every N tokens (default: 20)")
    parser.add_argument("--no-prefill", action="store_true",
                       help="Disable prefill; feed prompt tokens via decode (slow)")
    parser.add_argument("--python-tokenizer", action="store_true",
                       help="Explicitly force the Python/HF tokenizer path instead of the built-in C tokenizer")
    parser.add_argument("--unsafe-display", action="store_true",
                       help="Print raw token text (may include control/invalid characters)")
    parser.add_argument("--ascii-display", action="store_true",
                       help="Escape all non-ASCII output as \\uXXXX sequences")
    parser.add_argument("--escape-newlines", action="store_true",
                       help="Render newline tokens as literal \\n instead of line breaks")
    parser.add_argument("--show-token-ids", action="store_true",
                       help="Print token IDs inline as <id:text>")
    parser.add_argument("--show-token-pieces", action="store_true",
                       help="With --show-token-ids, also show raw vocab piece as <id|piece:text>")
    parser.add_argument("--stop-at-eos", action="store_true",
                       help="Stop generation when '<eos>' appears in decoded text")
    parser.add_argument("--stop-on-text", action="append", default=[],
                       help="Stop generation when this decoded text marker appears (repeatable)")
    parser.add_argument("--chat-template", choices=["auto", "none", "qwen", "qwen3", "qwen35", "gemma", "gemma3", "gemma4", "glm4", "kimi_vl"], default="auto",
                       help="Chat template mode: auto (from GGUF), none, qwen, qwen3, qwen35, gemma, gemma4, or glm4")
    parser.add_argument("--no-chat-template", action="store_true",
                       help="Disable chat template formatting (same as --chat-template=none)")
    parser.add_argument("--allow-raw-prompt", action="store_true",
                       help="Allow --chat-template=none even when the model exports an instruction/chat template")
    parser.add_argument("--thinking-mode", choices=["auto", "visible", "suppressed"], default="auto",
                       help="Override contract thinking mode for chat-capable models (auto, visible, or suppressed)")
    parser.add_argument("--memory", action="store_true",
                       help="Keep previous prompts/responses in interactive chat (default: off)")
    parser.add_argument("-mli", "--multiline-input", action="store_true",
                       help="Accept pasted multiline turns; submit with /send or / on its own line")
    proposer = parser.add_mutually_exclusive_group()
    proposer.add_argument("--speculative-prompt-lookup", action="store_true",
                          help="Draft from matching token prefixes with sequential greedy verification")
    proposer.add_argument("--speculative-draft-model-dir",
                       help="Path to a compiled draft model directory for greedy speculative decoding")
    parser.add_argument("--speculative-draft-tokens", type=int, default=4,
                       help="Number of draft tokens to propose per speculative batch (default: 4)")
    parser.add_argument("--gemm-schedule", choices=["auto", "static", "dynamic"], default="auto",
                       help="Independent GEMM tile scheduling policy (default: auto/dynamic)")

    parser.add_argument("--min-new-tokens", type=int, help="Override the chat contract minimum before EOS")
    parser.add_argument("--token-trace-json", type=Path,
                        help="Save prompt and generated IDs and speculation counts for a single prompt")
    args = parser.parse_args()
    if not args.prompt:
        warn_legacy_repl()
    if args.min_new_tokens is not None and not 0 <= args.min_new_tokens <= args.max_tokens:
        parser.error("--min-new-tokens must be between zero and --max-tokens")
    if args.token_trace_json and not args.prompt:
        parser.error("--token-trace-json requires --prompt")

    # Determine parity directory
    parity_dir = None
    if args.parity:
        parity_dir = args.parity_dir or str(Path(args.model_dir) / "parity")
        print(f"Parity dumps will be saved to: {parity_dir}")

    # Setup validator for auto-validation
    validator = None
    if args.validate:
        if AUTO_VALIDATE_AVAILABLE:
            model_dir = Path(args.model_dir)
            gguf_path = args.gguf or ""
            bump_path = str(model_dir / "weights.bump")
            manifest_path = str(model_dir / "weights_manifest.json")
            validator = AutoValidator(
                gguf_path=gguf_path,
                bump_path=bump_path,
                manifest_path=manifest_path,
                work_dir=str(model_dir),
                verbose=args.verbose
            )
            print(f"\033[96mAuto-validation enabled (checking every {args.check_every} tokens)\033[0m")
        else:
            print("\033[93mWarning: Auto-validation requested but validation module not available\033[0m")

    # Load model
    print(f"Loading model from {args.model_dir}...")
    model = CKModel(args.model_dir, parity_dir=parity_dir)

    chat_template = "none" if args.no_chat_template else args.chat_template
    if not model.load(gguf_path=args.gguf, force_python_tokenizer=args.python_tokenizer,
                      chat_template=chat_template,
                      allow_raw_prompt=args.allow_raw_prompt,
                      gemm_schedule=args.gemm_schedule):
        sys.exit(1)
    model.thinking_mode = str(args.thinking_mode or "auto")

    draft_model = None
    speculative = None
    if args.speculative_prompt_lookup:
        if args.temperature != 0:
            parser.error("--speculative-prompt-lookup requires --temperature 0")
        speculative = SpeculativeConfig(None, draft_tokens=args.speculative_draft_tokens)
    if args.speculative_draft_model_dir:
        if args.temperature != 0:
            print("Error: speculative decoding currently requires --temperature 0")
            model.free()
            sys.exit(1)
        print(f"Loading speculative draft model from {args.speculative_draft_model_dir}...")
        draft_model = CKModel(args.speculative_draft_model_dir)
        if not draft_model.load(gguf_path=args.gguf, force_python_tokenizer=args.python_tokenizer,
                                chat_template=chat_template,
                                allow_raw_prompt=args.allow_raw_prompt,
                                gemm_schedule=args.gemm_schedule):
            model.free()
            sys.exit(1)
        draft_model.thinking_mode = model.thinking_mode
        if model.vocab_size != draft_model.vocab_size:
            print(
                "Error: speculative draft and target vocab sizes differ "
                f"({draft_model.vocab_size} != {model.vocab_size})"
            )
            draft_model.free()
            model.free()
            sys.exit(1)
        speculative = SpeculativeConfig(draft_model, draft_tokens=args.speculative_draft_tokens)

    runtime_contract = model._load_runtime_contract()
    sampler_defaults = runtime_contract.get("sampler_defaults") if isinstance(runtime_contract, dict) else None
    if not isinstance(sampler_defaults, dict):
        sampler_defaults = {}
    if args.repeat_penalty is None:
        args.repeat_penalty = float(sampler_defaults.get("repeat_penalty", 1.05))
    if args.repeat_last_n is None:
        args.repeat_last_n = int(sampler_defaults.get("repeat_last_n", 64))
    if args.no_repeat_ngram_size is None:
        args.no_repeat_ngram_size = int(sampler_defaults.get("no_repeat_ngram_size", 0))

    if args.min_new_tokens is not None:
        model.chat_contract = dict(model.chat_contract or {}, min_response_tokens=args.min_new_tokens)

    print(f"Model loaded! Vocab: {model.vocab_size}, Context: {model.context_window}")
    stop_markers = list(args.stop_on_text or [])
    for marker in model.default_stop_text_markers():
        if marker not in stop_markers:
            stop_markers.append(marker)
    if args.stop_at_eos:
        stop_markers.append("<eos>")

    tty_stdin = None
    try:
        if args.prompt:
            # Single prompt mode
            print(f"\nPrompt: {args.prompt}")
            print("Response: ", end='', flush=True)

            # Apply chat template in single-prompt mode when enabled.
            formatted_prompt = model.format_chat_prompt(args.prompt)
            if args.verbose and formatted_prompt != args.prompt:
                print(
                    f"\n[chat-template] applied mode={model.chat_template_mode}",
                    file=sys.stderr,
                )

            trace = {} if args.token_trace_json else None
            response = generate(model, formatted_prompt, max_tokens=args.max_tokens, trace=trace,
                    temperature=args.temperature, verbose=args.verbose,
                    show_stats=args.stats, validator=validator,
                    check_every_n=args.check_every,
                    no_prefill=args.no_prefill,
                    safe_display=not args.unsafe_display,
                    ascii_display=args.ascii_display,
                    escape_newlines=args.escape_newlines,
                    show_token_ids=args.show_token_ids,
                    show_token_pieces=args.show_token_pieces,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    min_p=args.min_p,
                    repeat_penalty=args.repeat_penalty,
                    repeat_last_n=args.repeat_last_n,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    min_new_tokens=model.default_min_new_tokens() if model.use_chat_template else 0,
                    stop_on_text=stop_markers,
                    speculative=speculative)
            if trace is not None:
                with args.token_trace_json.open("x", encoding="utf-8") as output:
                    json.dump(dict(trace, text=response), output, ensure_ascii=False)
            print()
        else:
            # Interactive chat mode
            tty_stdin = _ensure_interactive_stdin()
            try:
                stdin_ok = sys.stdin is not None and not sys.stdin.closed and sys.stdin.isatty()
            except Exception:
                stdin_ok = False
            if not stdin_ok:
                print(
                    "Error: interactive chat requires a TTY on stdin. "
                    "This invocation would exit immediately on EOF. "
                    "Run from a terminal or pass --prompt for one-shot generation."
                )
                sys.exit(2)
            chat_loop(model, temperature=args.temperature, max_tokens=args.max_tokens,
                     show_stats=args.stats, validator=validator,
                     no_prefill=args.no_prefill,
                     safe_display=not args.unsafe_display,
                     ascii_display=args.ascii_display,
                     escape_newlines=args.escape_newlines,
                     show_token_ids=args.show_token_ids,
                     show_token_pieces=args.show_token_pieces,
                     top_k=args.top_k,
                     top_p=args.top_p,
                     min_p=args.min_p,
                     repeat_penalty=args.repeat_penalty,
                     repeat_last_n=args.repeat_last_n,
                     no_repeat_ngram_size=args.no_repeat_ngram_size,
                     memory_enabled=args.memory,
                     multiline_input=args.multiline_input,
                     stop_on_text=stop_markers,
                     speculative=speculative)
    finally:
        if tty_stdin is not None:
            try:
                tty_stdin.close()
            except Exception:
                pass
        if draft_model is not None:
            draft_model.free()
        model.free()


if __name__ == "__main__":
    main()
