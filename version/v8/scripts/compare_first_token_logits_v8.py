#!/usr/bin/env python3
from __future__ import annotations

"""
Tokenizer-free first-token logits parity probe.

Runs the same explicit token IDs through:
1) CK runtime (`libmodel.so` via ck_model_embed_tokens + ck_model_forward)
2) llama.cpp runtime (small helper linked to libllama, no tokenizer path)

Writes a compact JSON report with top-k overlap and full-logits diff stats.
"""

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
_LLAMA_CPP_ENV = os.environ.get("CK_LLAMA_CPP_ROOT") or os.environ.get("CK_LLAMA_CPP_DIR")
LLAMA_CPP = Path(_LLAMA_CPP_ENV).expanduser().resolve() if _LLAMA_CPP_ENV else ROOT / "llama.cpp"
if not (LLAMA_CPP / "include").exists():
    _software_llama = Path("/opt/app-root/src/Software/llama.cpp")
    if (_software_llama / "include").exists():
        LLAMA_CPP = _software_llama
HELPER_SRC = SCRIPT_DIR / "llama_token_replay_v8.cpp"


def _hash_file(digest: Any, path: Path) -> None:
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    _hash_file(digest, path)
    return digest.hexdigest()


def _llama_trajectory_temp_root() -> Path:
    configured = os.environ.get("CK_LLAMA_TMPDIR")
    if configured:
        root = Path(configured).expanduser().resolve()
    else:
        cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        root = cache_home.expanduser().resolve() / "ck-engine-v8" / "tmp"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _llama_helper_paths() -> tuple[Path, Path, list[Path]]:
    llama_cpp = LLAMA_CPP.resolve()
    lib_dir = llama_cpp / "build" / "bin"
    libraries = [
        lib_dir / "libllama.so",
        lib_dir / "libggml.so",
        lib_dir / "libggml-cpu.so",
        lib_dir / "libggml-base.so",
    ]
    return llama_cpp, lib_dir, libraries


def _llama_helper_fingerprint() -> str:
    llama_cpp, _lib_dir, libraries = _llama_helper_paths()
    digest = hashlib.sha256()
    _hash_file(digest, HELPER_SRC)
    _hash_file(digest, HELPER_SRC.with_name("llama_token_replay_batches_v8.h"))
    digest.update(str(llama_cpp).encode("utf-8"))
    for library in libraries:
        resolved = library.resolve()
        digest.update(str(resolved).encode("utf-8"))
        _hash_file(digest, resolved)
    return digest.hexdigest()[:16]


def parse_tokens_csv(text: str) -> list[int]:
    tokens: list[int] = []
    for part in str(text or "").split(","):
        p = part.strip()
        if not p:
            continue
        tokens.append(int(p))
    if not tokens:
        raise ValueError("token list is empty")
    return tokens


def logits_sha256(logits: np.ndarray) -> str:
    canonical = np.ascontiguousarray(logits, dtype=np.dtype("<f4"))
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def summarize_repeatability(logit_rows: list[np.ndarray]) -> dict[str, Any]:
    if not logit_rows:
        raise ValueError("repeatability requires at least one logits row")
    hashes = [logits_sha256(row) for row in logit_rows]
    exact = len(set(hashes)) == 1
    return {
        "exact": bool(exact),
        "runs": len(logit_rows),
        "logits_sha256": hashes,
        "first_different_run": next(
            (index for index, value in enumerate(hashes[1:], start=1) if value != hashes[0]),
            None,
        ),
    }


def discover_ck_model_dir(path: Path) -> Path:
    p = path.expanduser().resolve()
    # Prefer isolated build dirs first; parent run-dir copies can be stale.
    candidates = [p / ".ck_build", p / "ck_build", p]
    for c in candidates:
        if (c / "libmodel.so").exists() and (c / "weights.bump").exists():
            return c
    raise FileNotFoundError(f"Could not find CK model runtime dir under: {p}")


def discover_gguf(path: Path | None, model_dir: Path) -> Path:
    if path is not None:
        p = path.expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"GGUF not found: {p}")
        return p

    local = sorted(model_dir.glob("*.gguf"))
    if local:
        return local[0].resolve()

    parent_local = sorted(model_dir.parent.glob("*.gguf"))
    if parent_local:
        return parent_local[0].resolve()

    raise FileNotFoundError("Unable to locate GGUF; pass --gguf explicitly")


def load_runtime_contract(model_dir: Path) -> dict[str, Any]:
    contract: dict[str, Any] = {"prefill_policy": "batched"}
    candidates = [
        model_dir / "config.json",
        model_dir / "weights_manifest.json",
        (model_dir.parent / "config.json") if model_dir.name in {".ck_build", "ck_build"} else None,
        (model_dir.parent / "weights_manifest.json") if model_dir.name in {".ck_build", "ck_build"} else None,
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
            layer_kinds = cfg.get("layer_kinds")
            if (
                contract["prefill_policy"] == "batched"
                and isinstance(layer_kinds, list)
                and any(str(kind).strip().lower() not in {"full_attention", "attention", "dense_attention"} for kind in layer_kinds)
            ):
                contract["prefill_policy"] = "sequential_decode"
        template = data.get("template")
        if isinstance(template, dict):
            flags = template.get("flags")
            if isinstance(flags, dict):
                template_prefill = flags.get("prefill_policy")
                if isinstance(template_prefill, str) and template_prefill.strip():
                    contract["prefill_policy"] = template_prefill.strip()
    return contract


CK_MODEL_CAP_MIXED_EMBEDDING_PREFILL = 1 << 6


def validate_compiled_prefill_capability(
    prefill_policy: str,
    runtime_capabilities: int | None,
) -> None:
    """Reject a requested batched path unless the loaded binary advertises it."""
    policy = str(prefill_policy or "").strip().lower()
    if policy not in {"batched", "hybrid"}:
        return
    if runtime_capabilities is None:
        raise RuntimeError(
            "batched prefill requested but the runtime does not expose compiled "
            "capabilities; refusing to infer execution mode from JSON metadata"
        )
    if not runtime_capabilities & CK_MODEL_CAP_MIXED_EMBEDDING_PREFILL:
        raise RuntimeError(
            "batched prefill requested but the loaded runtime was compiled without "
            "generated prefill support"
        )


@contextmanager
def runtime_prefill_environment(prefill_policy: str):
    """Make the runtime execute the schedule selected by the replay contract."""
    name = "CK_V8_FORCE_BATCHED_PREFILL"
    previous = os.environ.get(name)
    if prefill_policy in {"batched", "hybrid"}:
        os.environ[name] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _run(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd or ROOT),
        env=env,
        text=True,
        errors="replace",
        capture_output=True,
        check=False,
    )


def ensure_llama_helper() -> Path:
    if not HELPER_SRC.exists():
        raise FileNotFoundError(f"Missing helper source: {HELPER_SRC}")

    llama_cpp, lib_dir, libraries = _llama_helper_paths()
    include_dir = llama_cpp / "include"
    ggml_include_dir = llama_cpp / "ggml" / "include"
    if not include_dir.exists():
        raise FileNotFoundError(f"llama include dir missing: {include_dir}")
    if not ggml_include_dir.exists():
        raise FileNotFoundError(f"ggml include dir missing: {ggml_include_dir}")
    if not lib_dir.exists():
        raise FileNotFoundError(f"llama lib dir missing: {lib_dir}")
    missing = [path for path in libraries if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "llama shared libraries missing: " + ", ".join(str(path) for path in missing)
        )

    scratch_root = _llama_trajectory_temp_root()
    helper_bin = scratch_root / f"ckv8_llama_token_replay_{_llama_helper_fingerprint()}"
    if helper_bin.is_file():
        return helper_bin

    cmd = [
        "g++",
        "-std=c++17",
        "-O2",
        str(HELPER_SRC),
        "-I",
        str(include_dir),
        "-I",
        str(ggml_include_dir),
        "-L",
        str(lib_dir),
        f"-Wl,-rpath,{lib_dir}",
        "-lllama",
        "-lggml",
        "-lggml-cpu",
        "-lggml-base",
        "-pthread",
        "-ldl",
        "-o",
        str(helper_bin),
    ]
    compile_env = os.environ.copy()
    compile_env["TMPDIR"] = str(scratch_root)
    proc = _run(cmd, cwd=ROOT, env=compile_env)
    if proc.returncode != 0:
        raise RuntimeError(
            "Failed to compile llama_token_replay helper\n"
            f"cmd: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}\n"
        )
    helper_bin.chmod(0o755)
    return helper_bin


def run_llama_logits(
    gguf_path: Path,
    tokens: list[int],
    ctx_len: int,
    top_k: int,
    threads: int,
    decode_mode: str = "batched",
    no_repack: bool = False,
    batch_tokens: int = 1024,
) -> dict[str, Any]:
    if batch_tokens <= 0:
        raise ValueError("oracle batch_tokens must be positive")
    helper = ensure_llama_helper()
    with tempfile.TemporaryDirectory(prefix="llama_token_replay_") as td:
        logits_path = Path(td) / "llama_logits.f32"
        token_csv = ",".join(str(t) for t in tokens)
        mode = str(decode_mode or "batched").strip().lower()
        if mode not in {"batched", "sequential"}:
            raise ValueError(f"unsupported llama decode mode: {decode_mode}")
        cmd = [
            str(helper),
            "--model",
            str(gguf_path),
            "--ctx",
            str(int(ctx_len)),
            "--top-k",
            str(int(top_k)),
            "--logits-out",
            str(logits_path),
            "--decode-mode",
            mode,
        ]
        # Linux limits each process argument independently. A real long-context
        # token sequence can exceed that limit well before the model context.
        if len(token_csv) > 100_000:
            token_path = Path(td) / "tokens.csv"
            token_path.write_text(token_csv, encoding="ascii")
            cmd.extend(["--tokens-file", str(token_path)])
        else:
            cmd.extend(["--tokens", token_csv])
        # Compute admission is independent of whether the IDs fit in argv.
        # Short prompts retain their historical one-call replay schedule.
        if len(tokens) > 2048:
            cmd.extend(["--batch-tokens", str(batch_tokens)])
        if no_repack:
            cmd.append("--no-repack")
        if threads > 0:
            cmd.extend(["--threads", str(int(threads))])
        proc = _run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            raise RuntimeError(
                "llama_token_replay failed\n"
                f"cmd: {' '.join(cmd)}\n"
                f"rc: {proc.returncode}\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}\n"
            )
        meta = json.loads(proc.stdout.strip())
        if not isinstance(meta, dict) or not meta.get("ok"):
            raise RuntimeError(f"llama_token_replay returned invalid payload: {proc.stdout.strip()}")

        n_vocab = int(meta.get("n_vocab", 0))
        logits = np.fromfile(logits_path, dtype=np.float32)
        if logits.size != n_vocab:
            raise RuntimeError(f"llama logits size mismatch: got={logits.size} expected={n_vocab}")
        return {
            "meta": meta,
            "logits": logits,
        }


def run_llama_logits_segmented(
    gguf_path: Path,
    tokens_before: list[int],
    tokens_after: list[int],
    ctx_len: int,
    top_k: int,
    threads: int,
    prefix_decode_mode: str = "batched",
    decode_mode: str = "sequential",
    no_repack: bool = False,
) -> dict[str, Any]:
    helper = ensure_llama_helper()
    if not tokens_before and not tokens_after:
        raise ValueError("segmented llama replay needs at least one token")
    with tempfile.TemporaryDirectory(prefix="llama_token_replay_") as td:
        logits_path = Path(td) / "llama_logits.f32"
        before_mode = str(prefix_decode_mode or "batched").strip().lower()
        after_mode = str(decode_mode or "sequential").strip().lower()
        if before_mode not in {"batched", "sequential"}:
            raise ValueError(f"unsupported llama prefix decode mode: {prefix_decode_mode}")
        if after_mode not in {"batched", "sequential"}:
            raise ValueError(f"unsupported llama decode mode: {decode_mode}")
        cmd = [
            str(helper),
            "--model",
            str(gguf_path),
            "--ctx",
            str(int(ctx_len)),
            "--top-k",
            str(int(top_k)),
            "--logits-out",
            str(logits_path),
            "--prefix-decode-mode",
            before_mode,
            "--decode-mode",
            after_mode,
        ]
        if tokens_before:
            cmd.extend(["--tokens-before", ",".join(str(t) for t in tokens_before)])
        if tokens_after:
            cmd.extend(["--tokens-after", ",".join(str(t) for t in tokens_after)])
        if no_repack:
            cmd.append("--no-repack")
        if threads > 0:
            cmd.extend(["--threads", str(int(threads))])
        proc = _run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            raise RuntimeError(
                "llama_token_replay segmented replay failed\n"
                f"cmd: {' '.join(cmd)}\n"
                f"rc: {proc.returncode}\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}\n"
            )
        meta = json.loads(proc.stdout.strip())
        if not isinstance(meta, dict) or not meta.get("ok"):
            raise RuntimeError(f"llama_token_replay returned invalid payload: {proc.stdout.strip()}")

        n_vocab = int(meta.get("n_vocab", 0))
        logits = np.fromfile(logits_path, dtype=np.float32)
        if logits.size != n_vocab:
            raise RuntimeError(f"llama logits size mismatch: got={logits.size} expected={n_vocab}")
        return {
            "meta": meta,
            "logits": logits,
        }


def run_llama_greedy_trajectory(
    gguf_path: Path,
    prompt_tokens: list[int],
    max_new_tokens: int,
    ctx_len: int,
    top_k: int,
    threads: int,
    no_repack: bool = False,
    dump_step: int | None = None,
    dump_dir: Path | None = None,
    dump_names: str = "",
    dump_flash_inputs: bool = False,
    profile_layers_out: Path | None = None,
    logits_sequence_out: Path | None = None,
    load_logits: bool = True,
    flash_attention_mode: str = "disabled",
) -> dict[str, Any]:
    capture_step = None if dump_step is None else int(dump_step)
    if capture_step is not None:
        if capture_step < 0 or capture_step >= int(max_new_tokens):
            raise ValueError(
                f"dump_step={capture_step} is outside trajectory [0, {int(max_new_tokens) - 1}]"
            )
        if dump_dir is None:
            raise ValueError("dump_dir is required when dump_step is set")
        resolved_dump_dir = dump_dir.expanduser().resolve()
        if resolved_dump_dir.exists() and any(resolved_dump_dir.iterdir()):
            raise ValueError(
                f"llama dump directory must be empty to prevent stale evidence: {resolved_dump_dir}"
            )
        resolved_dump_dir.mkdir(parents=True, exist_ok=True)

    helper = ensure_llama_helper()
    with tempfile.TemporaryDirectory(
        prefix="llama_token_trajectory_",
        dir=_llama_trajectory_temp_root(),
    ) as td:
        logits_path = Path(td) / "llama_logits.f32"
        sequence_path = (
            logits_sequence_out.expanduser().resolve()
            if logits_sequence_out is not None
            else Path(td) / "llama_logits_sequence.f32"
        )
        if logits_sequence_out is not None:
            if sequence_path.exists():
                raise ValueError(
                    "llama trajectory logits output must not already exist; "
                    f"refusing stale evidence: {sequence_path}"
                )
            sequence_path.parent.mkdir(parents=True, exist_ok=True)
        attention_mode = str(flash_attention_mode).strip().lower()
        if attention_mode not in {"disabled", "auto", "enabled"}:
            raise ValueError(f"unsupported llama flash-attention mode: {flash_attention_mode}")
        cmd = [
            str(helper),
            "--model", str(gguf_path),
            "--ctx", str(int(ctx_len)),
            "--top-k", str(int(top_k)),
            "--logits-out", str(logits_path),
            "--logits-seq-out", str(sequence_path),
            "--greedy-steps", str(int(max_new_tokens)),
            "--prefix-decode-mode", "batched",
            "--decode-mode", "sequential",
            "--flash-attn", attention_mode,
        ]
        csv = ",".join(str(token) for token in prompt_tokens)
        if len(prompt_tokens) > 2048 or len(csv) > 100_000:
            # The unsegmented helper applies decode-mode to prompt evaluation.
            # Greedy continuation still advances the same context one token at a time.
            token_path = Path(td) / "tokens.csv"
            token_path.write_text(csv, encoding="ascii")
            cmd[cmd.index("--decode-mode") + 1] = "batched"
            cmd.extend(["--tokens-file", str(token_path), "--batch-tokens", "1024"])
        else:
            cmd.extend(["--tokens-before", csv])
        if no_repack:
            cmd.append("--no-repack")
        if capture_step is not None:
            cmd.extend([
                "--dump-greedy-decode-step", str(capture_step),
                "--dump-dir", str(resolved_dump_dir),
            ])
            names = str(dump_names).strip()
            if names:
                cmd.extend(["--dump-names", names])
            if dump_flash_inputs:
                cmd.append("--dump-flash-inputs")
        if threads > 0:
            cmd.extend(["--threads", str(int(threads))])
        resolved_profile_layers_out: Path | None = None
        if profile_layers_out is not None:
            resolved_profile_layers_out = profile_layers_out.expanduser().resolve()
            if resolved_profile_layers_out.exists():
                raise ValueError(
                    "llama layer profile output must not already exist; "
                    f"refusing stale evidence: {resolved_profile_layers_out}"
                )
            resolved_profile_layers_out.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend([
                "--profile-layers-out",
                str(resolved_profile_layers_out),
            ])
        proc = _run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            raise RuntimeError(
                "llama_token_replay trajectory failed\n"
                f"cmd: {' '.join(cmd)}\nrc: {proc.returncode}\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}\n"
            )
        meta = json.loads(proc.stdout.strip())
        n_vocab = int(meta.get("n_vocab", 0))
        expected = int(max_new_tokens) * n_vocab
        actual_bytes = sequence_path.stat().st_size if sequence_path.is_file() else -1
        expected_bytes = expected * np.dtype(np.float32).itemsize
        if n_vocab <= 0 or actual_bytes != expected_bytes:
            raise RuntimeError(
                "llama trajectory size mismatch: "
                f"got_bytes={actual_bytes} expected_bytes={expected_bytes}"
            )
        logits = None
        if load_logits:
            logits = np.fromfile(sequence_path, dtype=np.float32).reshape(
                int(max_new_tokens), n_vocab
            )
        generated = [int(token) for token in meta.get("greedy_generated", [])]
        if len(generated) != int(max_new_tokens):
            raise RuntimeError(
                f"llama trajectory token count mismatch: got={len(generated)} "
                f"expected={max_new_tokens}"
            )
        capture_paths: list[Path] = []
        if capture_step is not None:
            capture_paths = sorted(
                path
                for path in resolved_dump_dir.iterdir()
                if path.is_file() and path.stat().st_size > 0
            )
            if not capture_paths:
                raise RuntimeError(
                    "requested llama trajectory dump was not emitted; "
                    "verify the selected tensor names exist in the production graph"
                )
        profile_artifact: dict[str, Any] | None = None
        if resolved_profile_layers_out is not None:
            if (
                not resolved_profile_layers_out.is_file()
                or resolved_profile_layers_out.stat().st_size <= 0
            ):
                raise RuntimeError(
                    "requested llama layer profile was not emitted; "
                    "verify the pinned llama.cpp graph exposes l_out-N boundaries"
                )
            profile_artifact = {
                "path": str(resolved_profile_layers_out),
                "sha256": _sha256_path(resolved_profile_layers_out),
                "size": int(resolved_profile_layers_out.stat().st_size),
                "boundary": "l_out-N",
                "observer": "ggml_backend_sched_eval_callback",
            }
        return {
            "meta": meta,
            "logits": logits,
            "logits_sequence": {
                "path": str(sequence_path) if logits_sequence_out is not None else None,
                "dtype": "float32",
                "shape": [int(max_new_tokens), n_vocab],
                "size": int(actual_bytes),
                "storage": "file_backed" if logits_sequence_out is not None else "memory",
            },
            "generated_tokens": generated,
            "capture": {
                "execution_mode": "persistent_greedy_trajectory",
                "step": capture_step,
                "op_filter": str(dump_names).strip(),
                "flash_inputs": bool(dump_flash_inputs),
                "attention_mode": str(meta.get("flash_attention_mode") or "unknown"),
                "artifacts": [
                    {
                        "path": str(path),
                        "sha256": _sha256_path(path),
                        "size": int(path.stat().st_size),
                    }
                    for path in capture_paths
                ],
            },
            "layer_profile": profile_artifact,
        }


def load_ck_logits(model_dir: Path, tokens: list[int], ck_prefill_mode: str = "auto") -> dict[str, Any]:
    return load_ck_logits_segmented(
        model_dir=model_dir,
        prompt_tokens=tokens,
        decode_tokens=[],
        ck_prefill_mode=ck_prefill_mode,
    )


def load_ck_logits_segmented(
    model_dir: Path,
    prompt_tokens: list[int],
    decode_tokens: list[int],
    ck_prefill_mode: str = "auto",
) -> dict[str, Any]:
    lib_path = model_dir / "libmodel.so"
    lib = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)

    lib.ck_model_init.argtypes = [ctypes.c_char_p]
    lib.ck_model_init.restype = ctypes.c_int
    lib.ck_model_embed_tokens.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
    lib.ck_model_embed_tokens.restype = ctypes.c_int
    lib.ck_model_forward.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.ck_model_forward.restype = ctypes.c_int
    lib.ck_model_get_logits.argtypes = []
    lib.ck_model_get_logits.restype = ctypes.POINTER(ctypes.c_float)
    lib.ck_model_get_vocab_size.argtypes = []
    lib.ck_model_get_vocab_size.restype = ctypes.c_int

    has_stride = hasattr(lib, "ck_model_get_logits_stride")
    if has_stride:
        lib.ck_model_get_logits_stride.argtypes = []
        lib.ck_model_get_logits_stride.restype = ctypes.c_int
    has_active = hasattr(lib, "ck_model_get_active_tokens")
    if has_active:
        lib.ck_model_get_active_tokens.argtypes = []
        lib.ck_model_get_active_tokens.restype = ctypes.c_int
    has_decode = hasattr(lib, "ck_model_decode")
    if has_decode:
        lib.ck_model_decode.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_float)]
        lib.ck_model_decode.restype = ctypes.c_int
    has_kv_reset = hasattr(lib, "ck_model_kv_cache_reset")
    if has_kv_reset:
        lib.ck_model_kv_cache_reset.argtypes = []
        lib.ck_model_kv_cache_reset.restype = None
    has_free = hasattr(lib, "ck_model_free")
    if has_free:
        lib.ck_model_free.argtypes = []
        lib.ck_model_free.restype = None
    has_strict = hasattr(lib, "ck_set_strict_parity")
    if has_strict:
        lib.ck_set_strict_parity.argtypes = [ctypes.c_int]
        lib.ck_set_strict_parity.restype = None
    has_capabilities = hasattr(lib, "ck_model_get_capabilities")
    if has_capabilities:
        lib.ck_model_get_capabilities.argtypes = []
        lib.ck_model_get_capabilities.restype = ctypes.c_uint64

    init_candidates = [model_dir / "weights.bump", model_dir]
    if model_dir.name in {".ck_build", "ck_build"}:
        init_candidates.extend([model_dir.parent / "weights.bump", model_dir.parent])
    # Preserve order while removing duplicates.
    deduped: list[Path] = []
    for c in init_candidates:
        c = c.resolve()
        if c not in deduped:
            deduped.append(c)
    init_candidates = deduped
    init_ok = False
    init_dir_used = None
    init_errors: list[str] = []
    for init_dir in init_candidates:
        rc = lib.ck_model_init(str(init_dir).encode("utf-8"))
        if rc == 0:
            init_ok = True
            init_dir_used = init_dir
            break
        init_errors.append(f"{init_dir}:rc={rc}")
    if not init_ok:
        raise RuntimeError(
            f"ck_model_init failed for all init dirs ({', '.join(init_errors)}) lib_dir={model_dir}"
        )
    try:
        if has_strict:
            strict_env = os.environ.get("CK_STRICT_PARITY")
            lib.ck_set_strict_parity(1 if strict_env and int(strict_env) != 0 else 0)
        runtime_contract = load_runtime_contract(model_dir)
        contract_prefill_policy = str(runtime_contract.get("prefill_policy") or "batched").strip().lower()
        requested_mode = str(ck_prefill_mode or "auto").strip().lower()
        if requested_mode == "auto":
            prefill_policy = contract_prefill_policy
        elif requested_mode == "sequential":
            prefill_policy = "sequential_decode"
        elif requested_mode == "batched":
            prefill_policy = "batched"
        elif requested_mode == "hybrid":
            prefill_policy = "hybrid"
        else:
            raise ValueError(f"unsupported CK prefill mode: {ck_prefill_mode}")
        runtime_capabilities = (
            int(lib.ck_model_get_capabilities()) if has_capabilities else None
        )
        validate_compiled_prefill_capability(prefill_policy, runtime_capabilities)
        vocab = int(lib.ck_model_get_vocab_size())
        if vocab <= 0:
            raise RuntimeError(f"invalid CK vocab size: {vocab}")
        prompt = [int(x) for x in prompt_tokens]
        generated = [int(x) for x in decode_tokens]
        tokens = prompt + generated
        if not tokens:
            raise RuntimeError("CK logit replay requires at least one token")

        if prefill_policy == "sequential_decode":
            if not has_decode:
                raise RuntimeError("runtime contract requires sequential prefill but ck_model_decode is unavailable")
            if has_kv_reset:
                lib.ck_model_kv_cache_reset()
            for tok in tokens:
                rc = lib.ck_model_decode(ctypes.c_int32(int(tok)), None)
                if rc != 0:
                    raise RuntimeError(f"ck_model_decode failed rc={rc}")
        elif prefill_policy == "hybrid":
            if not has_decode:
                raise RuntimeError("hybrid CK replay requires ck_model_decode")
            if not prompt:
                raise RuntimeError("hybrid CK replay requires at least one prompt token")
            arr = (ctypes.c_int32 * len(prompt))(*prompt)
            with runtime_prefill_environment(prefill_policy):
                rc = lib.ck_model_embed_tokens(arr, len(prompt))
            if rc != 0:
                raise RuntimeError(f"ck_model_embed_tokens failed rc={rc}")
            rc = lib.ck_model_forward(None)
            if rc != 0:
                raise RuntimeError(f"ck_model_forward failed rc={rc}")
            for tok in generated:
                rc = lib.ck_model_decode(ctypes.c_int32(int(tok)), None)
                if rc != 0:
                    raise RuntimeError(f"ck_model_decode failed rc={rc}")
        else:
            arr = (ctypes.c_int32 * len(tokens))(*tokens)
            with runtime_prefill_environment(prefill_policy):
                rc = lib.ck_model_embed_tokens(arr, len(tokens))
            if rc != 0:
                raise RuntimeError(f"ck_model_embed_tokens failed rc={rc}")
            rc = lib.ck_model_forward(None)
            if rc != 0:
                raise RuntimeError(f"ck_model_forward failed rc={rc}")

        logits_ptr = lib.ck_model_get_logits()
        if not logits_ptr:
            raise RuntimeError("ck_model_get_logits returned null")

        stride = int(lib.ck_model_get_logits_stride()) if has_stride else 0
        active = int(lib.ck_model_get_active_tokens()) if has_active else len(tokens)
        if stride > 0 and active > 0:
            flat = np.ctypeslib.as_array(logits_ptr, shape=(active * stride,))
            start = (active - 1) * stride
            logits = flat[start : start + vocab].astype(np.float32, copy=True)
        else:
            logits = np.ctypeslib.as_array(logits_ptr, shape=(vocab,)).astype(np.float32, copy=True)
        return {
            "vocab": vocab,
            "active_tokens": active,
            "stride": stride,
            "init_dir": str(init_dir_used) if init_dir_used is not None else str(model_dir),
            "prefill_policy": prefill_policy,
            "contract_prefill_policy": contract_prefill_policy,
            "ck_prefill_mode": requested_mode,
            "runtime_capabilities": runtime_capabilities,
            "logits": logits,
        }
    finally:
        if has_free:
            try:
                lib.ck_model_free()
            except Exception:
                pass


def compare_logits(
    ck_logits: np.ndarray,
    llama_logits: np.ndarray,
    top_k: int,
) -> dict[str, Any]:
    ck_logits = np.asarray(ck_logits)
    llama_logits = np.asarray(llama_logits)
    if ck_logits.ndim != 1 or llama_logits.ndim != 1:
        raise ValueError("logit comparison requires one-dimensional vocabulary tensors")
    if ck_logits.size != llama_logits.size or ck_logits.size == 0:
        raise ValueError(
            f"logit vocabulary extent mismatch: ck={ck_logits.size} llama={llama_logits.size}"
        )
    if not np.isfinite(ck_logits).all() or not np.isfinite(llama_logits).all():
        raise ValueError("logit comparison requires finite values from both runtimes")
    n = int(ck_logits.size)
    a = ck_logits.astype(np.float64, copy=False)
    b = llama_logits.astype(np.float64, copy=False)
    diff = a - b
    max_abs = float(np.max(np.abs(diff)))
    mean_abs = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))

    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(np.dot(a, b) / denom) if denom > 0.0 else 0.0

    k = max(1, min(int(top_k), n))
    ck_top = np.argpartition(-a, k - 1)[:k]
    ck_top = ck_top[np.argsort(-a[ck_top])]
    ll_top = np.argpartition(-b, k - 1)[:k]
    ll_top = ll_top[np.argsort(-b[ll_top])]

    ck_top_list = [int(x) for x in ck_top.tolist()]
    ll_top_list = [int(x) for x in ll_top.tolist()]
    ck_top1 = ck_top_list[0]
    ll_top1 = ll_top_list[0]
    ck_top2 = ck_top_list[1] if len(ck_top_list) > 1 else ck_top1
    ll_top2 = ll_top_list[1] if len(ll_top_list) > 1 else ll_top1
    ck_top1_margin = float(a[ck_top1] - a[ck_top2]) if ck_top2 != ck_top1 else 0.0
    llama_top1_margin = float(b[ll_top1] - b[ll_top2]) if ll_top2 != ll_top1 else 0.0
    ck_llama_winner_delta_in_ck = float(a[ck_top1] - a[ll_top1])
    llama_winner_delta_in_llama = float(b[ll_top1] - b[ck_top1])
    overlap = set(ck_top_list) & set(ll_top_list)
    inspected_ids = sorted(set(ck_top_list) | set(ll_top_list))
    inspected_logits = [
        {
            "id": int(idx),
            "ck": float(a[idx]),
            "llama": float(b[idx]),
            "diff": float(a[idx] - b[idx]),
        }
        for idx in inspected_ids
    ]

    return {
        "n_compared": n,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "rmse": rmse,
        "cosine": cosine,
        "top1_ck": ck_top1,
        "top1_llama": ll_top1,
        "top1_match": bool(ck_top1 == ll_top1),
        "ck_top1_margin": ck_top1_margin,
        "llama_top1_margin": llama_top1_margin,
        "ck_llama_winner_delta_in_ck": ck_llama_winner_delta_in_ck,
        "llama_winner_delta_in_llama": llama_winner_delta_in_llama,
        "topk_overlap_count": len(overlap),
        "topk_overlap_ratio": float(len(overlap) / float(k)),
        "topk": k,
        "ck_topk_ids": ck_top_list,
        "llama_topk_ids": ll_top_list,
        "topk_logits": inspected_logits,
    }


def resolve_llama_decode_mode(
    requested_llama_mode: str,
    requested_ck_mode: str,
    contract_prefill_policy: str,
) -> str:
    llama_mode = str(requested_llama_mode or "auto").strip().lower()
    if llama_mode != "auto":
        return llama_mode

    ck_mode = str(requested_ck_mode or "auto").strip().lower()
    if ck_mode == "sequential":
        return "sequential"
    if ck_mode in {"batched", "hybrid"}:
        return "batched"

    contract_mode = str(contract_prefill_policy or "batched").strip().lower()
    return "sequential" if contract_mode == "sequential_decode" else "batched"


def main() -> int:
    ap = argparse.ArgumentParser(description="Tokenizer-free first-token logits parity (CK vs llama.cpp)")
    ap.add_argument("--model-dir", required=True, type=Path, help="run dir or .ck_build dir containing libmodel.so")
    ap.add_argument("--gguf", default=None, type=Path, help="GGUF path for llama.cpp runtime")
    token_input = ap.add_mutually_exclusive_group(required=True)
    token_input.add_argument("--tokens", help="comma-separated token IDs")
    token_input.add_argument("--tokens-file", type=Path,
                             help="comma- or whitespace-separated token IDs in a file")
    ap.add_argument("--ctx-len", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--llama-batch-tokens", type=int, default=1024,
                    help="maximum llama.cpp replay rows per call for long token files")
    ap.add_argument(
        "--ck-prefill-mode",
        choices=["auto", "batched", "sequential", "hybrid"],
        default="auto",
        help="CK replay mode; auto follows the model runtime contract.",
    )
    ap.add_argument(
        "--llama-decode-mode",
        choices=["auto", "batched", "sequential"],
        default="auto",
        help="llama.cpp replay mode; auto mirrors CK sequential_decode contracts.",
    )
    ap.add_argument(
        "--llama-no-repack",
        action="store_true",
        help="Disable llama.cpp CPU tensor repacking in the replay helper for accumulation-order attribution.",
    )
    ap.add_argument("--require-top1-match", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--min-topk-overlap", type=float, default=0.50)
    ap.add_argument("--max-abs-threshold", type=float, default=1.0e9)
    ap.add_argument(
        "--ck-repeatability-runs",
        type=int,
        default=1,
        help="Run the CK replay repeatedly and require bit-exact first-token logits.",
    )
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    if int(args.ck_repeatability_runs) <= 0:
        ap.error("--ck-repeatability-runs must be positive")
    if int(args.llama_batch_tokens) <= 0:
        ap.error("--llama-batch-tokens must be positive")

    model_dir = discover_ck_model_dir(args.model_dir)
    gguf_path = discover_gguf(args.gguf, model_dir)
    tokens = parse_tokens_csv(
        args.tokens if args.tokens is not None
        else re.sub(r"\s+", ",", args.tokens_file.read_text(encoding="ascii"))
    )
    runtime_contract = load_runtime_contract(model_dir)
    contract_prefill_policy = str(
        runtime_contract.get("prefill_policy") or "batched"
    ).strip().lower()
    llama_decode_mode = resolve_llama_decode_mode(
        str(args.llama_decode_mode),
        str(args.ck_prefill_mode),
        contract_prefill_policy,
    )

    # Run llama helper first. CK runtime initializes OpenMP/threadpool state;
    # forking a subprocess after that can crash on some systems.
    ll = run_llama_logits(
        gguf_path,
        tokens,
        int(args.ctx_len),
        int(args.top_k),
        int(args.threads),
        decode_mode=llama_decode_mode,
        no_repack=bool(args.llama_no_repack),
        batch_tokens=int(args.llama_batch_tokens),
    )
    ck_runs = [
        load_ck_logits(model_dir, tokens, ck_prefill_mode=str(args.ck_prefill_mode))
        for _ in range(int(args.ck_repeatability_runs))
    ]
    ck = ck_runs[0]
    ck_repeatability = summarize_repeatability(
        [np.asarray(row["logits"], dtype=np.float32) for row in ck_runs]
    )
    cmp = compare_logits(ck["logits"], ll["logits"], int(args.top_k))

    overlap_ok = cmp["topk_overlap_ratio"] >= float(args.min_topk_overlap)
    top1_ok = (not bool(args.require_top1_match)) or cmp["top1_match"]
    max_abs_ok = cmp["max_abs_diff"] <= float(args.max_abs_threshold)
    passed = bool(top1_ok and overlap_ok and max_abs_ok and ck_repeatability["exact"])

    report = {
        "status": "pass" if passed else "fail",
        "pass": passed,
        "model_dir": str(model_dir),
        "gguf_path": str(gguf_path),
        "tokens": tokens,
        "ctx_len": int(args.ctx_len),
        "token_ids_sha256": hashlib.sha256(
            np.asarray(tokens, dtype=np.dtype("<i4")).tobytes()
        ).hexdigest(),
        "thresholds": {
            "require_top1_match": bool(args.require_top1_match),
            "min_topk_overlap": float(args.min_topk_overlap),
            "max_abs_threshold": float(args.max_abs_threshold),
        },
        "schedule_pairing": {
            "matched": (
                (str(ck.get("prefill_policy")) == "sequential_decode")
                == (llama_decode_mode == "sequential")
            ),
            "ck": str(ck.get("prefill_policy", "batched")),
            "llama": llama_decode_mode,
        },
        "ck": {
            "vocab": int(ck["vocab"]),
            "active_tokens": int(ck["active_tokens"]),
            "logits_stride": int(ck["stride"]),
            "init_dir": str(ck.get("init_dir", "")),
            "prefill_policy": str(ck.get("prefill_policy", "batched")),
            "contract_prefill_policy": str(ck.get("contract_prefill_policy", "batched")),
            "requested_prefill_mode": str(ck.get("ck_prefill_mode", "auto")),
            "logits_sha256": logits_sha256(ck["logits"]),
            "repeatability": ck_repeatability,
        },
        "llama": {
            "n_vocab": int(ll["meta"]["n_vocab"]),
            "token_count": int(ll["meta"]["token_count"]),
            "decode_mode": llama_decode_mode,
            "n_batch": int(ll["meta"].get("effective_settings", {}).get("batch", 0)),
            "n_ubatch": int(ll["meta"].get("effective_settings", {}).get("ubatch", 0)),
            "submission_limit": int(ll["meta"].get("effective_settings", {}).get("decode_submission_limit", 0)),
            "no_repack": bool(args.llama_no_repack),
            "topk_count": int(len(ll["meta"].get("topk", []) or [])),
            "topk_sample": ll["meta"].get("topk", [])[: min(8, int(args.top_k))],
            "logits_sha256": logits_sha256(ll["logits"]),
        },
        "compare": cmp,
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
