#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path
from typing import Any

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from xray_operation_bundle_v8 import sha256 as _sha256_file
from gguf_tokenizer import GGUFTokenizer  # type: ignore  # noqa: E402
from vision_mtmd_prefix_parity_v8 import compare_prefixes as compare_mtmd_prefixes  # type: ignore  # noqa: E402


def _load_module(name: str, path: Path):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bridge_runner_v8 = _load_module("run_multimodal_bridge_v8_decoder_parity", SCRIPT_DIR / "run_multimodal_bridge_v8.py")
compare_first_token_logits_v7 = _load_module(
    "compare_first_token_logits_v7_decoder_parity",
    SCRIPT_DIR / "compare_first_token_logits_v8.py",
)
parity_test_v7 = _load_module(
    "parity_test_v7_decoder_parity",
    SCRIPT_DIR / "parity_test_v8.py",
)


def parse_tokens_csv(text: str) -> list[int]:
    tokens: list[int] = []
    for part in str(text or "").split(","):
        item = part.strip()
        if not item:
            continue
        tokens.append(int(item))
    if not tokens:
        raise ValueError("token list is empty")
    return tokens


def _resolve_prompt_tokens(prompt: str | None, tokens_csv: str | None, tokenizer: GGUFTokenizer) -> tuple[str, list[int]]:
    if bool(prompt) == bool(tokens_csv):
        raise ValueError("pass exactly one of --prompt or --tokens")
    if tokens_csv:
        token_ids = parse_tokens_csv(tokens_csv)
        resolved_prompt = tokenizer.decode(token_ids, skip_special=False)
    else:
        resolved_prompt = str(prompt or "")
        token_ids = tokenizer.encode(resolved_prompt)
    return resolved_prompt, token_ids


def _parse_optional_tokens_csv(text: str | None) -> list[int]:
    value = str(text or "").strip()
    return parse_tokens_csv(value) if value else []


def _load_bridge_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"bridge report must be a JSON object: {path}")
    return payload


def _decoder_runtime_overrides(bridge_report: dict[str, Any] | None) -> dict[str, Any] | None:
    if bridge_report is None or bridge_report.get("composition_circuit") is None:
        return None
    composition = bridge_report["composition_circuit"]
    if not isinstance(composition, dict) or composition.get("status") != "validated":
        raise ValueError("bridge report has no validated composition circuit")
    name = composition.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("bridge report composition circuit has no name")
    circuit = bridge_runner_v8._load_explicit_composition_circuit(name)
    if composition.get("version") != circuit.get("version"):
        raise ValueError("bridge report composition circuit version differs from current circuit")
    contract = bridge_runner_v8._composition_bridge_contract(circuit)
    if bridge_report.get("bridge_contract") != contract:
        raise ValueError("bridge report contract differs from the current composition circuit")
    overrides = {"multimodal_bridge_contract": contract}
    decoder_config = contract.get("decoder_runtime_config")
    if decoder_config is not None:
        if not isinstance(decoder_config, dict):
            raise ValueError("composition decoder_runtime_config must be an object")
        overrides.update(decoder_config)
    return overrides


def _prefix_decode_policy(bridge_report: dict[str, Any] | None) -> str:
    if bridge_report is None:
        return "causal_mixed_prefix"
    policy = bridge_report.get("prefix_decode_policy")
    if not isinstance(policy, str) or policy not in {"causal_mixed_prefix", "non_causal_visual_chunk"}:
        raise ValueError("bridge report requires a supported prefix_decode_policy")
    return policy


def _bridge_prefix_path(
    bridge_report: dict[str, Any] | None,
    explicit_path: Path | None,
    synthetic_prefix_tokens: int,
) -> tuple[Path | None, int | None]:
    if bridge_report is None:
        return explicit_path, None

    declared = bridge_report.get("prefix_tokens")
    if declared is not None and (isinstance(declared, bool) or not isinstance(declared, int) or declared < 0):
        raise ValueError("bridge report prefix_tokens must be a nonnegative integer")
    requires_visual_prefix = (
        bridge_report.get("multimodal_prompt_segmented") is True
        or bridge_report.get("prefix_source") == "encoder"
    )
    if declared is None and requires_visual_prefix:
        raise ValueError("visual bridge report requires prefix_tokens")
    if declared == 0 and requires_visual_prefix:
        raise ValueError("visual bridge report requires a nonempty visual prefix")

    dump = bridge_report.get("prefix_dump_path")
    if dump is not None and (not isinstance(dump, str) or not dump.strip()):
        raise ValueError("bridge report prefix_dump_path must be a nonempty path when present")
    path = explicit_path or (Path(dump).resolve() if dump else None)
    if declared is not None and declared > 0:
        if synthetic_prefix_tokens > 0:
            raise ValueError("synthetic prefix cannot replace a bridge-declared visual prefix")
        if path is None:
            raise ValueError(
                "bridge report declares visual prefix but has no prefix bytes; "
                "rerun the bridge with --dump-prefix-f32 or pass --prefix-f32"
            )
    return path, declared


def _verify_bridge_prefix_extent(declared: int | None, loaded: int) -> None:
    if declared is not None and loaded != declared:
        raise ValueError(
            "bridge visual prefix extent mismatch: "
            f"declared={declared} loaded={loaded}"
        )


def _verify_bridge_prefix_binding(
    bridge_report: dict[str, Any] | None,
    prefix_path: Path | None,
    prefix_tokens: int,
    prefix_row_dim: int,
) -> None:
    if bridge_report is None:
        return
    _verify_bridge_prefix_extent(bridge_report.get("prefix_tokens"), prefix_tokens)
    declared_dim = bridge_report.get("prefix_embed_dim")
    if declared_dim is not None:
        if isinstance(declared_dim, bool) or not isinstance(declared_dim, int) or declared_dim <= 0:
            raise ValueError("bridge report prefix_embed_dim must be a positive integer")
        if prefix_tokens > 0 and prefix_row_dim != declared_dim:
            raise ValueError(
                "bridge visual prefix row width mismatch: "
                f"declared={declared_dim} loaded={prefix_row_dim}"
            )
    declared_hash = bridge_report.get("prefix_dump_sha256")
    if declared_hash is not None:
        if not isinstance(declared_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", declared_hash):
            raise ValueError("bridge report prefix_dump_sha256 must be a SHA-256 hex digest")
        if prefix_path is None or hashlib.sha256(prefix_path.read_bytes()).hexdigest() != declared_hash:
            raise ValueError("bridge visual prefix hash does not match bridge report")


def _verify_runtime_memory_contracts(runtime: dict[str, Any]) -> dict[str, Any]:
    """Verify planner-produced write extents without recomputing kernel sizes."""
    phase_paths = {
        "prefill": runtime.get("prefill_layout_path"),
        "decode": runtime.get("decode_layout_path"),
    }
    if not any(phase_paths.values()):
        return {"status": "unavailable", "phases": {}}

    phases: dict[str, Any] = {}
    for phase, raw_path in phase_paths.items():
        if raw_path is None:
            raise RuntimeError(f"X-Ray memory contract is missing {phase} layout")
        path = Path(raw_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        contract = (
            (payload.get("validation") or {}).get("activation_memory") or {}
        )
        if contract.get("status") != "PASS":
            raise RuntimeError(
                f"X-Ray memory contract is missing or failed for {phase}: {path}"
            )
        writes = list(contract.get("writes") or [])
        for write in writes:
            required = int(write.get("required_bytes", -1))
            available = int(write.get("available_bytes", -1))
            if required < 0 or available < required:
                raise RuntimeError(
                    "X-Ray memory extent failure: "
                    f"phase={phase} op={write.get('op')} layer={write.get('layer')} "
                    f"provider={write.get('provider')} buffer={write.get('buffer')} "
                    f"required={required} available={available}"
                )
        phases[phase] = {
            "layout_path": str(path),
            "status": "PASS",
            "checked_writes": len(writes),
            "arena_bytes": int(contract.get("arena_bytes", 0) or 0),
        }
    return {"status": "PASS", "phases": phases}


def _resolve_prompt_token_segments(
    tokenizer: GGUFTokenizer,
    *,
    prompt: str | None,
    tokens_csv: str | None,
    tokens_before_csv: str | None,
    tokens_after_csv: str | None,
    bridge_report: dict[str, Any] | None,
) -> tuple[str, list[int], list[int], dict[str, Any]]:
    if bridge_report is not None:
        before = [int(tok) for tok in list(bridge_report.get("prompt_tokens_before_image") or [])]
        if bridge_report.get("prompt_tokens_after_image") is not None:
            after = [int(tok) for tok in list(bridge_report.get("prompt_tokens_after_image") or [])]
        else:
            after = [int(tok) for tok in list(bridge_report.get("prompt_tokens") or [])]
            before = []
        formatted_prompt = str(bridge_report.get("formatted_prompt") or bridge_report.get("prompt") or "")
        prompt_text = str(bridge_report.get("prompt") or formatted_prompt or tokenizer.decode(before + after, skip_special=False))
        return prompt_text, before, after, {
            "formatted_prompt": formatted_prompt,
            "uses_image_chunks": bool(bridge_report.get("multimodal_prompt_segmented")) or bool(before),
        }

    before = _parse_optional_tokens_csv(tokens_before_csv)
    after = _parse_optional_tokens_csv(tokens_after_csv)
    has_segmented_tokens = bool(before or after)
    if has_segmented_tokens:
        if prompt is not None or tokens_csv is not None:
            raise ValueError("use either --prompt/--tokens or --tokens-before/--tokens-after")
        prompt_text = tokenizer.decode(before + after, skip_special=False)
        return prompt_text, before, after, {
            "formatted_prompt": prompt_text,
            "uses_image_chunks": bool(before),
        }

    prompt_text, token_ids = _resolve_prompt_tokens(prompt, tokens_csv, tokenizer)
    return prompt_text, [], token_ids, {
        "formatted_prompt": prompt_text,
        "uses_image_chunks": False,
    }


def _load_prefix_embeddings(
    prefix_path: Path | None,
    synthetic_prefix_tokens: int,
    embed_dim: int,
    input_embed_dim: int = 0,
    prefix_row_dim: int | None = None,
) -> tuple[array, int, int, str]:
    if prefix_path is not None and synthetic_prefix_tokens > 0:
        raise ValueError("use either --prefix-f32 or --synthetic-prefix-tokens, not both")

    if prefix_path is not None:
        blob = prefix_path.read_bytes()
        if len(blob) % 4 != 0:
            raise ValueError(f"prefix file size must be a multiple of 4 bytes: {prefix_path}")
        prefix = array("f")
        prefix.frombytes(blob)
        row_dim = int(prefix_row_dim or 0)
        if row_dim > 0:
            if len(prefix) % row_dim != 0:
                raise ValueError(
                    f"prefix row count does not match explicit prefix_row_dim: floats={len(prefix)} row_dim={row_dim}"
                )
            return prefix, len(prefix) // row_dim, row_dim, "file"

        if embed_dim > 0 and len(prefix) % embed_dim == 0 and (
            input_embed_dim <= 0 or input_embed_dim == embed_dim or len(prefix) % input_embed_dim != 0
        ):
            return prefix, len(prefix) // embed_dim, embed_dim, "file"
        if input_embed_dim > 0 and len(prefix) % input_embed_dim == 0:
            return prefix, len(prefix) // input_embed_dim, input_embed_dim, "file"
        raise ValueError(
            f"prefix row count does not match decoder dims: floats={len(prefix)} embed_dim={embed_dim} input_embed_dim={input_embed_dim}"
        )

    resolved_row_dim = int(input_embed_dim if input_embed_dim > 0 else embed_dim)
    if synthetic_prefix_tokens > 0:
        if resolved_row_dim <= 0:
            raise ValueError("decoder embed_dim must be positive when synthetic prefix rows are requested")
        return array("f", [0.0] * (synthetic_prefix_tokens * resolved_row_dim)), synthetic_prefix_tokens, resolved_row_dim, "synthetic_zero"

    return array("f"), 0, max(0, resolved_row_dim), "none"


def _decode_topk_tokens(logits: np.ndarray, tokenizer: GGUFTokenizer, top_k: int) -> list[dict[str, Any]]:
    n = int(logits.size)
    k = max(1, min(int(top_k), n))
    top = np.argpartition(-logits, k - 1)[:k]
    top = top[np.argsort(-logits[top])]
    rows: list[dict[str, Any]] = []
    for idx in top.tolist():
        token_id = int(idx)
        rows.append(
            {
                "token_id": token_id,
                "logit": float(logits[token_id]),
                "token_text": tokenizer.decode([token_id], skip_special=False),
            }
        )
    return rows


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


def _infer_prefix_grid(prefix_tokens: int) -> tuple[int, int] | None:
    if prefix_tokens <= 0:
        return None
    side = int(math.isqrt(int(prefix_tokens)))
    if side > 0 and side * side == int(prefix_tokens):
        return side, side
    return None


def _resolve_prefix_grid(
    prefix_tokens: int,
    grid_x: int | None = None,
    grid_y: int | None = None,
) -> tuple[int, int] | None:
    resolved_x = int(grid_x or 0)
    resolved_y = int(grid_y or 0)
    if resolved_x <= 0 and resolved_y <= 0:
        return _infer_prefix_grid(prefix_tokens)
    if resolved_x <= 0 or resolved_y <= 0:
        raise ValueError("explicit prefix grid requires both --prefix-grid-x and --prefix-grid-y")
    if resolved_x * resolved_y != int(prefix_tokens):
        raise ValueError(
            f"explicit prefix grid does not match prefix token count: {resolved_x}x{resolved_y} != {prefix_tokens}"
        )
    return resolved_x, resolved_y


def _run_llama_capture(
    gguf_path: Path,
    tokens: list[int],
    ctx_len: int,
    top_k: int,
    threads: int,
    *,
    tokens_before: list[int] | None = None,
    prefix_path: Path | None = None,
    prefix_grid: tuple[int, int] | None = None,
    prefix_row_dim: int | None = None,
    prefix_text_pos: int | None = None,
    prefix_decode_mode: str = "batched",
    prefix_decode_policy: str = "causal_mixed_prefix",
    decode_mode: str = "batched",
    dump_dir: Path | None = None,
    dump_names: str | None = None,
    no_repack: bool = False,
    flash_attention: str = "disabled",
    dump_nonflash_inputs: bool = False,
) -> dict[str, Any]:
    helper = compare_first_token_logits_v7.ensure_llama_helper()
    if dump_dir is not None:
        if dump_dir.exists():
            shutil.rmtree(dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="llama_token_replay_v8_") as td:
        logits_path = Path(td) / "llama_logits.f32"
        before_token_ids = [int(tok) for tok in list(tokens_before or [])]
        after_token_ids = [int(tok) for tok in list(tokens)]
        cmd = [
            str(helper),
            "--model",
            str(gguf_path),
            "--ctx",
            str(int(ctx_len)),
            "--top-k",
            str(int(top_k)),
            "--prefix-decode-mode",
            str(prefix_decode_mode),
            "--prefix-decode-policy",
            str(prefix_decode_policy),
            "--decode-mode",
            str(decode_mode),
            "--flash-attn",
            str(flash_attention),
            "--logits-out",
            str(logits_path),
        ]
        if before_token_ids:
            cmd.extend(["--tokens-before", ",".join(str(t) for t in before_token_ids)])
            if after_token_ids:
                cmd.extend(["--tokens-after", ",".join(str(t) for t in after_token_ids)])
        elif after_token_ids:
            cmd.extend(["--tokens", ",".join(str(t) for t in after_token_ids)])
        if prefix_path is not None:
            cmd.extend(["--prefix-f32", str(prefix_path)])
        if prefix_grid is not None:
            grid_x, grid_y = prefix_grid
            if int(grid_x) > 0 and int(grid_y) > 0:
                cmd.extend(["--prefix-grid-x", str(int(grid_x)), "--prefix-grid-y", str(int(grid_y))])
        if prefix_row_dim is not None and int(prefix_row_dim) > 0:
            cmd.extend(["--prefix-row-dim", str(int(prefix_row_dim))])
        if prefix_text_pos is not None:
            cmd.extend(["--prefix-text-pos", str(int(prefix_text_pos))])
        if threads > 0:
            cmd.extend(["--threads", str(int(threads))])
        if no_repack:
            cmd.append("--no-repack")
        if dump_dir is not None:
            cmd.extend(["--dump-dir", str(dump_dir)])
            if dump_names:
                cmd.extend(["--dump-names", str(dump_names)])
            if dump_nonflash_inputs:
                cmd.append("--dump-nonflash-inputs")

        proc = _run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(
                "llama_token_replay failed\n"
                f"cmd: {' '.join(cmd)}\n"
                f"rc: {proc.returncode}\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}\n"
            )

        payload = proc.stdout.strip()
        meta = json.loads(payload)
        if not isinstance(meta, dict) or not meta.get("ok"):
            raise RuntimeError(f"llama_token_replay returned invalid payload: {payload}")
        if meta.get("prefix_decode_policy") != prefix_decode_policy:
            raise RuntimeError(
                "llama.cpp prefix decode policy mismatch: "
                f"requested={prefix_decode_policy!r} actual={meta.get('prefix_decode_policy')!r}"
            )
        if flash_attention == "enabled" and meta.get("flash_attention_mode") != "enabled":
            raise RuntimeError(
                "llama.cpp did not execute requested flash attention; "
                f"actual={meta.get('flash_attention_mode', 'unknown')}"
            )
        n_vocab = int(meta.get("n_vocab", 0))
        logits = np.fromfile(logits_path, dtype=np.float32)
        if logits.size != n_vocab:
            raise RuntimeError(f"llama logits size mismatch: got={logits.size} expected={n_vocab}")
    return {
        "meta": meta,
        "logits": logits,
    }


def _materialize_llama_prefix(
    prefix_embeddings: array,
    prefix_tokens: int,
    workdir: Path,
    *,
    prefix_path: Path | None,
) -> Path | None:
    if prefix_tokens <= 0:
        return None
    if prefix_path is not None:
        return prefix_path.resolve()
    resolved = (workdir / "resolved_prefix.f32").resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_bytes(prefix_embeddings.tobytes())
    return resolved


def _verify_encoder_prefix_report(
    report_path: Path, ck_prefix: Path, llama_prefix: Path,
    prefix_tokens: int, prefix_row_dim: int,
    bridge_report_path: Path | None = None,
) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if isinstance(report, dict) and report.get("lane") == "independent_mtmd_encoder_prefix":
        return _verify_mtmd_prefix_report(
            report_path, report, ck_prefix, llama_prefix, prefix_tokens,
            prefix_row_dim, bridge_report_path,
        )
    if not isinstance(report, dict) or report.get("status") != "complete":
        raise ValueError("encoder prefix report is not complete")
    preprocess = report.get("preprocess_evidence")
    if (report.get("input_provenance") != "independently_preprocessed_from_shared_decoded_rgb8"
            or not isinstance(preprocess, dict) or preprocess.get("verdict") != "pass"
            or report.get("strict_mtmd_oracle") is not False):
        raise ValueError("encoder prefix report does not prove independent preprocessing and native execution")
    for name in ("row_slices", "feature_slices"):
        slices = report.get(name)
        if not isinstance(slices, dict) or set(slices) != {"ck", "llama"} or any(
            value is not None for value in slices.values()
        ):
            raise ValueError(f"encoder prefix report has partial {name}")
    exports = report.get("decoder_prefix_exports")
    if not isinstance(exports, dict) or exports.get("contract") != "cke.decoder_prefix_f32.v1":
        raise ValueError("encoder prefix report lacks decoder-prefix exports")
    for report_key, export_key in (("ck_resolved_output", "ck_output_role"),
                                   ("llama_reference_output", "oracle_output_role")):
        role = exports.get(export_key)
        if not isinstance(role, str) or not role or report.get(report_key) != role:
            raise ValueError(f"encoder prefix report has inconsistent {export_key}")
    grid = exports.get("grid")
    if (type(exports.get("tokens")) is not int or type(exports.get("row_dim")) is not int
            or exports["tokens"] != prefix_tokens or exports["row_dim"] != prefix_row_dim
            or not isinstance(grid, list) or len(grid) != 2
            or any(type(value) is not int or value <= 0 for value in grid)
            or grid[0] * grid[1] != prefix_tokens):
        raise ValueError("encoder prefix report geometry disagrees with decoder inputs")
    expected_values = prefix_tokens * prefix_row_dim
    raw_values = report.get("raw_num_values")
    if (not isinstance(raw_values, dict)
            or any(type(raw_values.get(role)) is not int or raw_values[role] != expected_values
                   for role in ("ck", "llama"))):
        raise ValueError("encoder prefix report has incomplete tensor extents")
    for role, path in (("ck", ck_prefix), ("llama", llama_prefix)):
        identity = exports.get(role)
        if (not isinstance(identity, dict)
                or identity.get("path") != str(path.resolve())
                or type(identity.get("size_bytes")) is not int
                or identity["size_bytes"] != expected_values * 4
                or identity.get("sha256") != _sha256_file(path)):
            raise ValueError(f"encoder prefix report {role} export identity mismatch")
    identities = report.get("artifact_identity")
    required = {"mmproj_gguf", "ck_model_library", "ck_generated_source",
                "ck_engine_library", "ck_weights", "llama_shim_library", "llama_mtmd_library"}
    if not isinstance(identities, dict) or not required.issubset(identities):
        raise ValueError("encoder prefix report lacks runtime artifact identities")
    for name, identity in identities.items():
        if not isinstance(identity, dict) or not isinstance(identity.get("path"), str):
            raise ValueError(f"encoder prefix report has invalid {name} identity")
        artifact = Path(identity["path"])
        if (not artifact.is_file() or identity.get("size_bytes") != artifact.stat().st_size
                or identity.get("sha256") != _sha256_file(artifact)):
            raise ValueError(f"encoder prefix report {name} artifact changed")
    return {
        "report_sha256": _sha256_file(report_path),
        "input_provenance": report["input_provenance"],
        "artifact_hashes": {name: identity["sha256"] for name, identity in identities.items()},
        "encoder_prefix_status": "pass",
    }


def _verify_mtmd_prefix_report(
    report_path: Path, report: dict[str, Any], ck_prefix: Path, llama_prefix: Path,
    prefix_tokens: int, prefix_row_dim: int, bridge_report_path: Path | None,
) -> dict[str, Any]:
    if (report.get("status") not in ("pass", "fail")
            or report.get("input_provenance") not in (
                "independently_decoded_and_preprocessed_from_same_p6",
                "independently_decoded_and_preprocessed_from_same_image",
            )
            or bridge_report_path is None):
        raise ValueError("MTMD prefix report lacks complete independent image evidence")
    metrics = report.get("metrics")
    thresholds = report.get("thresholds")
    if (not isinstance(metrics, dict) or not isinstance(thresholds, dict)
            or type(metrics.get("tokens")) is not int or metrics["tokens"] != prefix_tokens
            or type(metrics.get("embed_dim")) is not int or metrics["embed_dim"] != prefix_row_dim):
        raise ValueError("MTMD prefix report has invalid tensor geometry")
    for name, limit in (("rmse", "max_rmse"), ("max_abs", "max_abs")):
        value = metrics.get(name)
        bound = thresholds.get(limit)
        if (type(value) not in (int, float) or type(bound) not in (int, float)
                or not math.isfinite(value) or not math.isfinite(bound)
                or value < 0 or bound < 0):
            raise ValueError(f"MTMD prefix report has invalid {name} metric or bound")
    expected_status = (
        "pass" if metrics["rmse"] <= thresholds["max_rmse"]
        and metrics["max_abs"] <= thresholds["max_abs"] else "fail"
    )
    if report["status"] != expected_status:
        raise ValueError("MTMD prefix report has inconsistent numerical verdict")

    exports = report.get("decoder_prefix_exports")
    if (not isinstance(exports, dict) or exports.get("contract") != "cke.decoder_prefix_f32.v1"
            or type(exports.get("tokens")) is not int or exports["tokens"] != prefix_tokens
            or type(exports.get("row_dim")) is not int or exports["row_dim"] != prefix_row_dim):
        raise ValueError("MTMD prefix report lacks complete decoder-prefix exports")
    for role, path in (("ck", ck_prefix), ("llama", llama_prefix)):
        identity = exports.get(role)
        if (not isinstance(identity, dict) or identity.get("path") != str(path.resolve())
                or identity.get("size_bytes") != prefix_tokens * prefix_row_dim * 4
                or identity.get("sha256") != _sha256_file(path)):
            raise ValueError(f"MTMD prefix report {role} export identity mismatch")
    recomputed = compare_mtmd_prefixes(ck_prefix, llama_prefix, prefix_tokens, prefix_row_dim)
    for name in ("rmse", "max_abs"):
        if not math.isclose(metrics[name], recomputed[name], rel_tol=1.0e-12, abs_tol=1.0e-12):
            raise ValueError(f"MTMD prefix report {name} disagrees with exported tensors")

    identities = report.get("artifact_identity")
    required = {
        "cke_bridge_report", "cke_model_library", "image", "oracle_model",
        "oracle_mmproj", "oracle_probe", "libmtmd", "libllama", "libggml",
        "libggml-base", "libggml-cpu",
    }
    if not isinstance(identities, dict) or not required.issubset(identities):
        raise ValueError("MTMD prefix report lacks artifact identities")
    for name in required:
        identity = identities[name]
        if not isinstance(identity, dict) or not isinstance(identity.get("path"), str):
            raise ValueError(f"MTMD prefix report has invalid {name} identity")
        path = Path(identity["path"])
        if (not path.is_file() or type(identity.get("size_bytes")) is not int
                or identity["size_bytes"] != path.stat().st_size
                or identity.get("sha256") != _sha256_file(path)):
            raise ValueError(f"MTMD prefix report {name} artifact changed")
    if identities["cke_bridge_report"]["path"] != str(bridge_report_path.resolve()):
        raise ValueError("MTMD prefix report refers to a different CKE bridge run")
    bridge = json.loads(bridge_report_path.read_text(encoding="utf-8"))
    encoder = bridge.get("encoder_report") or {}
    provenance = report.get("provenance")
    if (not isinstance(provenance, dict) or bridge.get("status") != "ok"
            or bridge.get("prefix_source") != "encoder"
            or bridge.get("prefix_dump_path") != str(ck_prefix.resolve())
            or bridge.get("prefix_dump_sha256") != exports["ck"]["sha256"]
            or provenance.get("cke_prefix_sha256") != exports["ck"]["sha256"]
            or provenance.get("oracle_prefix_sha256") != exports["llama"]["sha256"]
            or provenance.get("image_sha256") != identities["image"]["sha256"]
            or encoder.get("image_sha256") != identities["image"]["sha256"]
            or encoder.get("decoded_rgb8_sha256") != provenance.get("cke_decoded_rgb8_sha256")
            or provenance.get("cke_decoded_rgb8_sha256") != provenance.get("oracle_decoded_rgb8_sha256")
            or encoder.get("model_library_sha256") != identities["cke_model_library"]["sha256"]
            or provenance.get("cke_encoder_library_sha256") != identities["cke_model_library"]["sha256"]
            or str((bridge.get("encoder_runtime") or {}).get("so_path")) != identities["cke_model_library"]["path"]
            or str((bridge.get("decoder_runtime") or {}).get("gguf")) != identities["oracle_model"]["path"]):
        raise ValueError("MTMD prefix report and generated bridge provenance disagree")
    if any(
        provenance.get(key) != identities[name]["sha256"]
        for key, name in (("oracle_model_sha256", "oracle_model"),
                          ("oracle_mmproj_sha256", "oracle_mmproj"),
                          ("oracle_probe_sha256", "oracle_probe"))
    ) or any(
        (provenance.get("oracle_library_sha256") or {}).get(name) != identities[name]["sha256"]
        for name in ("libmtmd", "libllama", "libggml", "libggml-base", "libggml-cpu")
    ):
        raise ValueError("MTMD prefix report has inconsistent oracle identities")
    tree = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-tree", "HEAD", "third_party/oracles/llama.cpp"], text=True,
    ).split()
    if len(tree) != 4 or provenance.get("oracle_revision") != tree[2]:
        raise ValueError("MTMD prefix report uses a different llama.cpp revision")
    return {
        "report_sha256": _sha256_file(report_path),
        "input_provenance": report["input_provenance"],
        "artifact_hashes": {name: identities[name]["sha256"] for name in sorted(required)},
        "numerical_contract": dict(thresholds),
        "encoder_prefix_status": report["status"],
    }


def _comparison_status(
    *, separate_prefixes: bool, producers_verified: bool,
    numerical_contract_declared: bool, numerical_match: bool,
) -> str:
    if separate_prefixes and not producers_verified:
        return "incomplete"
    if not numerical_match:
        return "fail"
    if not numerical_contract_declared:
        return "incomplete"
    return "pass"


def _capture_aware_status(
    logit_status: str, dump_report: dict[str, Any] | None,
    encoder_prefix_status: str | None = None,
) -> str:
    if encoder_prefix_status == "fail":
        return "fail"
    if dump_report is None:
        return logit_status
    summary = dict(dump_report.get("summary") or {})
    if int(summary.get("fail", 0)) > 0:
        return "fail"
    if (
        str(dump_report.get("status")) != "ok"
        or any(int(summary.get(key, 0)) > 0 for key in ("error", "missing", "warn"))
    ):
        return "incomplete" if logit_status == "pass" else logit_status
    return logit_status


def _load_llama_dump_dir(
    dump_dir: Path, *, post_layer_embedding_layers: frozenset[int] = frozenset(),
    oracle_graph: str = "",
) -> list[Any]:
    index_path = dump_dir / "index.json"
    if not index_path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with index_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    rope_keys = set()
    max_occurrence: dict[tuple[str, int], int] = {}
    for row in rows:
        base_name = str(row.get("base_name", row.get("name", "")))
        token_id = int(row.get("token_id", 0) or 0)
        key = (base_name, token_id)
        if row.get("operation") == "ROPE":
            rope_keys.add(key)
        max_occurrence[key] = max(
            max_occurrence.get(key, 0),
            int(row.get("occurrence", 0) or 0),
        )

    dumps: list[Any] = []
    for row in rows:
        elem_count = int(row.get("elem_count", 0) or 0)
        nbytes = int(row.get("nbytes", 0) or 0)
        if elem_count <= 0 or nbytes <= 0:
            continue

        bin_path = dump_dir / f"{row['name']}.bin"
        if not bin_path.exists():
            continue

        # The callback records ggml_nbytes(), which is the physical byte span
        # for a tensor.  For a strided view that span includes padding between
        # logical rows, so nbytes / elem_count is not an element width.  The
        # per-dump sidecar retains the ggml ne[]/nb[] layout needed to recover
        # logical values without comparing padding as model data.
        sidecar_path = dump_dir / f"{row['name']}.json"
        sidecar: dict[str, Any] = {}
        if sidecar_path.is_file():
            loaded = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                sidecar = loaded

        ggml_type = int(sidecar.get("type", row.get("dtype", -1)) or 0)
        elem_size = 4 if ggml_type == 0 else 2 if ggml_type == 1 else (
            nbytes // elem_count if nbytes % elem_count == 0 else 1
        )
        if elem_size == 4:
            raw = np.fromfile(bin_path, dtype=np.float32)
            dtype_name = "fp32"
        elif elem_size == 2:
            raw = np.fromfile(bin_path, dtype=np.float16).astype(np.float32)
            dtype_name = "fp16"
        else:
            raw = np.fromfile(bin_path, dtype=np.uint8).astype(np.float32)
            dtype_name = f"raw{elem_size}"

        ne = [int(value) for value in list(sidecar.get("ne", []))]
        nb = [int(value) for value in list(sidecar.get("nb", []))]
        if (
            int(raw.size) != elem_count
            and ne
            and len(ne) == len(nb)
            and all(value > 0 for value in ne)
            and all(value >= elem_size for value in nb)
        ):
            physical = np.memmap(bin_path, dtype=np.uint8, mode="r")
            logical = np.ndarray(
                shape=tuple(reversed(ne)),
                dtype=np.float32 if elem_size == 4 else np.float16,
                buffer=physical,
                strides=tuple(reversed(nb)),
            )
            raw = np.asarray(logical, dtype=np.float32).reshape(-1)

        rank = max(1, int(row.get("rank", 1) or 1))
        raw_shape = row.get("shape", [])
        shape = [int(x) for x in list(raw_shape)[:rank] if int(x) > 0]
        data = raw.astype(np.float32, copy=False)
        if shape:
            expected = int(np.prod(np.array(shape, dtype=np.int64)))
            if expected == int(data.size):
                data = data.reshape(shape)

        norm_layer, norm_op = parity_test_v7._normalize_layer_and_op(
            -1,
            str(row.get("base_name", row.get("name", ""))),
        )
        if oracle_graph == "gemma4" and norm_op == "attn_out":
            norm_op = "after_attn"
        if norm_layer in post_layer_embedding_layers:
            if norm_op == "pe_in":
                norm_op = "layer_out"
            elif norm_op == "layer_out":
                norm_op = "gemma4_per_layer_embed"
        occurrence = int(row.get("occurrence", 0) or 0)
        base_name = str(row.get("base_name", row.get("name", "")))
        token_id = int(row.get("token_id", 0) or 0)
        final_occurrence = max_occurrence.get((base_name, token_id), occurrence)
        # Qcur may be reused after rotary encoding by a separate scale op.
        # Preserve the projection and compare the rotary node itself, never
        # the scaled alias. Older dumps lack operation metadata.
        if norm_op in {"q_proj", "k_proj"} and (base_name, token_id) in rope_keys:
            if row.get("operation") == "ROPE":
                norm_op = "qcur_rope" if norm_op == "q_proj" else "kcur_rope"
            elif occurrence or row.get("operation") == "SCALE":
                continue
        elif norm_op in {"q_proj", "k_proj"} and occurrence > 0:
            stem = "qcur" if norm_op == "q_proj" else "kcur"
            if occurrence < final_occurrence:
                # llama.cpp reuses Qcur/Kcur for graph aliases that are not a
                # stable semantic boundary. In the Qwen3-VL prefill graph the
                # middle occurrence is the pre-normalization projection alias,
                # not CK's qcur_normed/kcur_normed checkpoint. Do not guess a
                # semantic identity from occurrence number; the final reuse is
                # the only occurrence established as post-RoPE by the graph.
                continue
            norm_op = f"{stem}_rope"
        dumps.append(
            parity_test_v7.ParityDump(
                norm_layer,
                norm_op,
                data,
                int(row.get("token_id", 0) or 0),
                dtype_name,
                source_token_id=int(row.get("token_id", 0) or 0),
                source_name=str(row.get("name", "")),
            )
        )
    return dumps


def _summarize_statuses(results: list[dict[str, Any]]) -> dict[str, int]:
    summary = {
        "total": len(results),
        "pass": 0,
        "fail": 0,
        "error": 0,
        "warn": 0,
        "missing": 0,
    }
    for row in results:
        status = str(row.get("status", "")).upper()
        if status == "PASS":
            summary["pass"] += 1
        elif status == "FAIL":
            summary["fail"] += 1
        elif status == "ERROR":
            summary["error"] += 1
        elif status == "WARN":
            summary["warn"] += 1
        elif status == "MISSING":
            summary["missing"] += 1
    return summary


def _canonical_dump_op_name(op_name: str) -> str:
    name = str(op_name)
    aliases = {
        "linear_attn_qkv_mixed": "qkv",
        "q_conv_predelta": "q_predelta",
        "k_conv_predelta": "k_predelta",
        "attn_post_norm": "post_attn_norm",
        "ffn_gate": "mlp_gate",
        "gate_proj": "mlp_gate",
        "ffn_up": "mlp_up",
        "up_proj": "mlp_up",
        "ffn_swiglu": "mlp_swiglu",
        "ffn_out": "mlp_down",
        "down_proj": "mlp_down",
        # llama.cpp graph-node names for model-agnostic full-attention
        # circuit edges.  Translation belongs in the oracle adapter rather
        # than either backend's generated graph.
        "gate_reshaped": "attn_gate",
        "attn_gated": "attn_out",
        "qcur_full": "q_proj",
        "qcur_normed": "qk_norm_q",
        "kcur_normed": "qk_norm_k",
        "qcur_pos": "qcur_rope",
        "kcur_pos": "kcur_rope",
        "qcur_rope": "qcur_rope",
        "kcur_rope": "kcur_rope",
    }
    alias = aliases.get(name, aliases.get(name.lower()))
    if alias is not None:
        return alias
    if name in {"attn_out", "kqv_wo"}:
        return "out_proj"
    if name == "attn_residual":
        return "after_attn"
    return name


_LLAMA_SEMANTIC_DUMP_NAMES = {
    "qkv": "linear_attn_qkv_mixed",
    "q_predelta": "q_conv_predelta",
    "k_predelta": "k_conv_predelta",
    "v_predelta": "v_conv_predelta",
    "z": "z",
    "alpha": "alpha",
    "beta": "beta",
    "gate": "gate",
    "state_predelta": "state_predelta",
    "conv_output_raw": "conv_output_raw",
    "conv_output_silu": "conv_output_silu",
    "attn_output": "attn_output",
    "new_state": "new_state",
    "final_output": "final_output",
    "linear_attn_out": "linear_attn_out",
    "q_proj": "Qcur_full",
    "k_proj": "Kcur",
    "v_proj": "Vcur",
    "qk_norm_q": "Qcur_normed",
    "qk_norm_k": "Kcur_normed",
    "rope_q": "Qcur",
    "rope_k": "Kcur",
    "attn_gate": "gate_reshaped",
    "attn_pregate": "attn_pregate",
    "attn_out": "attn_gated",
    "after_attn": "attn_residual",
    "layer_out": "l_out",
    "gemma4_per_layer_embed": "l_out",
    "post_attn_norm": "attn_post_norm",
    "mlp_gate": "ffn_gate",
    "mlp_up": "ffn_up",
    "mlp_swiglu": "ffn_swiglu",
    "mlp_down": "ffn_out",
}


def _resolve_llama_dump_names(
    dump_names: str, *, layer_count: int,
    post_layer_embedding_layers: frozenset[int] = frozenset(),
    oracle_graph: str = "",
) -> str:
    """Resolve circuit boundary names to exact llama.cpp graph tensor names.

    A layer input is an edge rather than a llama.cpp graph node: layer zero
    consumes ``model.input_embed`` and every later layer consumes the previous
    layer's ``l_out``.  Unsuffixed semantic names intentionally expand across
    all layers so callers can request a circuit boundary without knowing the
    oracle's graph naming convention.
    """
    expanded: list[str] = []
    seen: set[str] = set()

    def append(name: str) -> None:
        if name not in seen:
            seen.add(name)
            expanded.append(name)

    for raw_name in str(dump_names).split(","):
        requested = raw_name.strip()
        if not requested:
            continue
        match = re.match(r"^(.*?)-(\d+)$", requested)
        semantic_name = match.group(1) if match else requested
        requested_layer = int(match.group(2)) if match else None
        is_semantic = semantic_name == "layer_input" or semantic_name in _LLAMA_SEMANTIC_DUMP_NAMES
        if not is_semantic:
            append(requested)
            continue
        if requested_layer is not None:
            layers = [requested_layer]
        else:
            if int(layer_count) <= 0:
                raise ValueError(
                    f"cannot expand unsuffixed semantic dump name {requested!r} "
                    "without a positive decoder layer count"
                )
            layers = list(range(int(layer_count)))
        for layer_id in layers:
            if layer_id < 0 or (int(layer_count) > 0 and layer_id >= int(layer_count)):
                raise ValueError(
                    f"semantic dump layer {layer_id} is outside decoder layers [0, {int(layer_count) - 1}]"
                )
            if semantic_name == "layer_input":
                append("model.input_embed" if layer_id == 0 else f"l_out-{layer_id - 1}")
            elif semantic_name == "layer_out" and layer_id in post_layer_embedding_layers:
                append(f"pe_in-{layer_id}")
            elif semantic_name == "gemma4_per_layer_embed" and layer_id not in post_layer_embedding_layers:
                raise ValueError(
                    f"requested post-layer embedding checkpoint is absent from decode IR layer {layer_id}"
                )
            else:
                graph_name = (
                    "attn_out" if oracle_graph == "gemma4" and semantic_name == "after_attn"
                    else "Qcur" if oracle_graph == "gemma4" and semantic_name == "q_proj"
                    else _LLAMA_SEMANTIC_DUMP_NAMES[semantic_name]
                )
                append(f"{graph_name}-{layer_id}")
    return ",".join(expanded)


def _post_layer_embedding_layers(runtime: dict[str, Any]) -> frozenset[int]:
    layout_path = runtime.get("decode_layout_path")
    if layout_path is None:
        return frozenset()
    ir_path = Path(layout_path).with_name("ir1_decode.json")
    if not ir_path.is_file():
        raise RuntimeError(f"decode IR required for checkpoint alignment is missing: {ir_path}")
    payload = json.loads(ir_path.read_text(encoding="utf-8"))
    ops = payload.get("ops") if isinstance(payload, dict) else None
    if not isinstance(ops, list):
        raise RuntimeError(f"decode IR has no operation inventory: {ir_path}")
    return frozenset(
        int(op["layer"])
        for op in ops
        if isinstance(op, dict) and op.get("op") == "gemma4_per_layer_embed"
    )


def _augment_layer_input_aliases(
    dumps: list[Any], *, layer_count: int, alias_after_attn: bool = False,
    post_layer_embedding_layers: frozenset[int] = frozenset(),
) -> list[Any]:
    """Expose the graph edge feeding each decoder layer as ``layer_input``."""
    out: list[Any] = []
    seen: set[tuple[int, str, int]] = set()
    for dump in dumps:
        layer_id = int(dump.layer_id)
        op_name = _canonical_dump_op_name(str(dump.op_name))
        if alias_after_attn and op_name == "ffn_inp":
            op_name = "after_attn"
        if op_name == "model.input_embed":
            layer_id = 0
            op_name = "layer_input"
        normalized = parity_test_v7.ParityDump(
            layer_id,
            op_name,
            dump.data,
            int(getattr(dump, "token_id", 0)),
            str(dump.dtype),
            source_token_id=int(getattr(dump, "source_token_id", dump.token_id)),
            source_name=getattr(dump, "source_name", None),
        )
        out.append(normalized)
        seen.add((layer_id, op_name, int(normalized.token_id)))
        final_edge = (
            "gemma4_per_layer_embed" if layer_id in post_layer_embedding_layers else "layer_out"
        )
        if op_name != final_edge or layer_id + 1 >= int(layer_count):
            continue
        alias_key = (layer_id + 1, "layer_input", int(normalized.token_id))
        if alias_key in seen:
            continue
        out.append(
            parity_test_v7.ParityDump(
                layer_id + 1,
                "layer_input",
                dump.data,
                int(getattr(dump, "token_id", 0)),
                str(dump.dtype),
                source_token_id=int(getattr(dump, "source_token_id", dump.token_id)),
                source_name=getattr(dump, "source_name", None),
            )
        )
        seen.add(alias_key)
    return out


def _apply_requested_oracle_attention_semantics(
    dumps: list[Any], semantic_names: set[str]
) -> list[Any]:
    """Disambiguate reused llama.cpp Q/K graph-node names by occurrence.

    Qwen attention reuses ``Kcur`` for the projection and post-RoPE tensors.
    The callback occurrence is therefore part of the oracle ABI. Relabel only
    boundaries explicitly requested by the caller, leaving legacy raw-name
    captures unchanged.
    """
    requested = set(semantic_names)
    if not requested.intersection({"rope_q", "k_proj", "rope_k", "v_proj"}):
        return dumps
    out: list[Any] = []
    for dump in dumps:
        source_name = str(getattr(dump, "source_name", "") or "")
        alias = None
        current_name = str(dump.op_name)
        if "rope_q" in requested and current_name == "qcur_rope":
            alias = "rope_q"
        elif source_name.startswith("Kcur-"):
            occurrence = re.search(r"-occ-(\d+)", source_name)
            occurrence_id = int(occurrence.group(1)) if occurrence else 0
            if occurrence_id == 0 and "k_proj" in requested:
                alias = "k_proj"
            elif "rope_k" in requested and (
                current_name == "kcur_rope" or occurrence_id == 1
            ):
                alias = "rope_k"
        elif "v_proj" in requested and source_name.startswith("Vcur-"):
            # llama.cpp exposes both the projection result and a later tensor
            # view under Vcur.  Only occurrence zero is the projection edge;
            # keeping the view under the same semantic name doubles the
            # apparent element count and makes X-ray reject a valid capture.
            occurrence = re.search(r"-occ-(\d+)", source_name)
            occurrence_id = int(occurrence.group(1)) if occurrence else 0
            alias = "v_proj" if occurrence_id == 0 else "v_proj_view"
        if alias is None:
            out.append(dump)
            continue
        out.append(
            parity_test_v7.ParityDump(
                int(dump.layer_id),
                alias,
                np.array(dump.data, copy=False),
                int(getattr(dump, "token_id", 0)),
                str(dump.dtype),
                source_token_id=int(getattr(dump, "source_token_id", dump.token_id)),
                source_name=getattr(dump, "source_name", None),
            )
        )
    return out


def _ck_dump_filter_names(
    dump_names: str, *, post_layer_embedding_layers: frozenset[int] = frozenset()
) -> str:
    """Expand llama.cpp callback names to the equivalent CK dump names."""
    expanded: list[str] = []
    seen: set[str] = set()
    for raw_name in str(dump_names).split(","):
        raw_name = raw_name.strip()
        if not raw_name:
            continue
        layer_id, canonical_name = parity_test_v7._normalize_layer_and_op(-1, raw_name)
        canonical_filter = f"{canonical_name}-{layer_id}" if layer_id >= 0 else canonical_name
        if canonical_name == "layer_input":
            # Only layer zero has a distinct input tensor. Every later input is
            # exactly the preceding layer_out edge and is aliased after load.
            if layer_id < 0:
                candidates = ["layer_input-0", "layer_out"]
                if post_layer_embedding_layers:
                    candidates.append("gemma4_per_layer_embed")
            elif layer_id == 0:
                candidates = ["layer_input-0"]
            else:
                previous = layer_id - 1
                edge = (
                    "gemma4_per_layer_embed"
                    if previous in post_layer_embedding_layers else "layer_out"
                )
                candidates = [f"{edge}-{previous}"]
        elif (
            raw_name.startswith("l_out-")
            and layer_id in post_layer_embedding_layers
        ):
            candidates = [f"gemma4_per_layer_embed-{layer_id}"]
        else:
            candidates = [raw_name, canonical_filter]
        # llama.cpp reuses Qcur/Kcur for projection, Q/K normalization, and
        # post-RoPE occurrences. CK gives those semantic boundaries distinct
        # names, so requesting the llama callback must enable every matching
        # CK exporter. The occurrence mapper will align the final tensors.
        if canonical_name == "q_proj":
            candidates.extend(
                f"{name}-{layer_id}" if layer_id >= 0 else name
                for name in ("Qcur_normed", "qcur_normed", "Qcur_rope", "qcur_rope")
            )
        elif canonical_name == "k_proj":
            candidates.extend(
                f"{name}-{layer_id}" if layer_id >= 0 else name
                for name in ("Kcur_normed", "kcur_normed", "Kcur_rope", "kcur_rope")
            )
        elif canonical_name in {"Qcur_pos", "Kcur_pos"}:
            rope_name = "Qcur_rope" if canonical_name == "Qcur_pos" else "Kcur_rope"
            candidates.append(f"{rope_name}-{layer_id}" if layer_id >= 0 else rope_name)
        if canonical_name == "kqv_wo":
            candidates.append(f"attn_out-{layer_id}" if layer_id >= 0 else "attn_out")
        if canonical_name == "post_attn_norm":
            candidates.append(
                f"attn_post_norm-{layer_id}" if layer_id >= 0 else "attn_post_norm"
            )
        if canonical_name == "mlp_down":
            candidates.append(f"down_proj-{layer_id}" if layer_id >= 0 else "down_proj")
        if canonical_name == "after_attn":
            candidates.extend(
                (
                    f"{name}-{layer_id}" if layer_id >= 0 else name
                    for name in ("attn_residual", "ffn_inp")
                )
            )
        if canonical_name == "final_norm":
            candidates.extend(("final_hidden", "final_hidden_last"))
        if canonical_name == "result_output":
            candidates.append("logits")
        for candidate in candidates:
            if candidate not in seen:
                seen.add(candidate)
                expanded.append(candidate)
    return ",".join(expanded)


def _augment_legacy_kqv_aliases(
    dumps: list[Any], *, skip_rope_aliases: frozenset[str] = frozenset()
) -> list[Any]:
    """
    Preserve modern native ``kqv_out`` dumps, but backfill a compatibility
    alias for older captures that only exposed attention output under
    ``attn_output``.
    """
    out = list(dumps)
    seen = {
        (int(d.layer_id), str(d.op_name), int(getattr(d, "token_id", 0)))
        for d in out
    }
    for dump in dumps:
        if str(dump.op_name) != "attn_output":
            continue
        alias_key = (int(dump.layer_id), "kqv_out", int(getattr(dump, "token_id", 0)))
        if alias_key in seen:
            continue
        out.append(
            parity_test_v7.ParityDump(
                int(dump.layer_id),
                "kqv_out",
                np.array(dump.data, copy=True),
                int(getattr(dump, "token_id", 0)),
                str(dump.dtype),
                source_token_id=int(getattr(dump, "source_token_id", dump.token_id)),
                source_name=getattr(dump, "source_name", None),
            )
        )
        seen.add(alias_key)
    rope_aliases = {
        "Qcur_rope": "Qcur",
        "Kcur_rope": "Kcur",
    }
    for dump in dumps:
        alias_name = rope_aliases.get(str(dump.op_name))
        if not alias_name or alias_name in skip_rope_aliases:
            continue
        alias_key = (int(dump.layer_id), alias_name, int(getattr(dump, "token_id", 0)))
        if alias_key in seen:
            continue
        out.append(
            parity_test_v7.ParityDump(
                int(dump.layer_id),
                alias_name,
                np.array(dump.data, copy=True),
                int(getattr(dump, "token_id", 0)),
                str(dump.dtype),
                source_token_id=int(getattr(dump, "source_token_id", dump.token_id)),
                source_name=getattr(dump, "source_name", None),
            )
        )
        seen.add(alias_key)
    return out


def _build_llama_row_specs(llama_dumps: list[Any]) -> dict[tuple[int, str], tuple[int, tuple[int, ...]]]:
    grouped: dict[tuple[int, str], list[Any]] = {}
    for dump in llama_dumps:
        op_name = _canonical_dump_op_name(str(dump.op_name))
        key = (int(dump.layer_id), op_name)
        grouped.setdefault(key, []).append(dump)

    specs: dict[tuple[int, str], tuple[int, tuple[int, ...]]] = {}
    for key, dumps in grouped.items():
        sizes = [int(np.asarray(dump.data).size) for dump in dumps]
        row_elems = sizes[0]
        for size in sizes[1:]:
            row_elems = math.gcd(row_elems, size)

        shapes = [tuple(int(x) for x in np.asarray(dump.data).shape) for dump in dumps]
        row_shape: tuple[int, ...] = (row_elems,)
        if len(shapes) > 1 and len({len(shape) for shape in shapes}) == 1:
            varying_axes = {
                axis
                for axis in range(len(shapes[0]))
                if len({shape[axis] for shape in shapes}) > 1
            }
            candidate = tuple(
                extent for axis, extent in enumerate(shapes[0]) if axis not in varying_axes
            )
            if candidate and int(np.prod(np.array(candidate, dtype=np.int64))) == row_elems:
                row_shape = candidate
        elif shapes:
            shaped_qk_ops = {
                "qk_norm_q",
                "qk_norm_k",
                "rope_q",
                "rope_k",
            }
            ordered_shapes = sorted(
                shapes,
                key=lambda shape: len(shape) if key[1] in shaped_qk_ops else -len(shape),
                reverse=True,
            )
            for shape in ordered_shapes:
                if int(np.prod(np.array(shape, dtype=np.int64))) == row_elems:
                    row_shape = shape
                    break

        specs[key] = (row_elems, row_shape)
    return specs


def _resolve_decode_prompt_start_tokens(
    *,
    tokens_before_count: int,
    prefix_tokens: int,
    prefix_text_pos: int | None,
    llama_meta: dict[str, Any] | None = None,
) -> tuple[int, int]:
    ck_prompt_start = max(0, int(tokens_before_count) + int(prefix_tokens))
    if llama_meta is not None and llama_meta.get("prefix_text_pos") is not None:
        llama_prompt_start = int(llama_meta.get("prefix_text_pos") or 0)
    elif prefix_tokens > 0 and prefix_text_pos is not None:
        llama_prompt_start = int(prefix_text_pos)
    else:
        llama_prompt_start = int(tokens_before_count)
    return ck_prompt_start, max(0, llama_prompt_start)


def _build_multimodal_position_contract(
    *,
    tokens_before_count: int,
    prefix_tokens: int,
    prefix_grid: tuple[int, int] | None,
    prefix_text_pos: int | None,
    llama_meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if prefix_tokens <= 0 or prefix_grid is None:
        return None

    grid_x, grid_y = int(prefix_grid[0]), int(prefix_grid[1])
    if grid_x <= 0 or grid_y <= 0:
        return None
    if grid_x * grid_y != int(prefix_tokens):
        return None

    ck_start = int(tokens_before_count)
    llama_start = int(llama_meta.get("prefix_start_pos", ck_start) if llama_meta is not None else ck_start)
    ck_text = int(prefix_text_pos if prefix_text_pos is not None else (ck_start + max(grid_x, grid_y)))
    llama_text = int(llama_meta.get("prefix_text_pos", ck_text) if llama_meta is not None else ck_text)

    def _rows(start_pos: int) -> list[list[int]]:
        rows: list[list[int]] = []
        for idx in range(int(prefix_tokens)):
            x = idx % grid_x
            y = idx // grid_x
            rows.append([int(start_pos), int(start_pos + y), int(start_pos + x), 0])
        return rows

    ck_rows = _rows(ck_start)
    llama_rows = _rows(llama_start)
    return {
        "grid": [grid_x, grid_y],
        "prefix_tokens": int(prefix_tokens),
        "ck": {
            "prefix_start_pos": ck_start,
            "prefix_text_pos": ck_text,
            "rows": ck_rows,
        },
        "llama": {
            "prefix_start_pos": llama_start,
            "prefix_text_pos": llama_text,
            "rows": llama_rows,
        },
        "rows_match": ck_rows == llama_rows,
        "text_pos_match": ck_text == llama_text,
    }


def _expand_ck_prefill_decode_dumps(
    ck_dumps: list[Any],
    llama_dumps: list[Any],
    *,
    prompt_start_token: int,
    prompt_token_count: int,
) -> list[Any]:
    if prompt_token_count <= 0:
        return list(ck_dumps)

    prompt_start = max(0, int(prompt_start_token))
    source_prompt_start = prompt_start
    rebased: list[Any] = []
    for dump in ck_dumps:
        token_id = int(getattr(dump, "token_id", 0))
        if token_id < prompt_start:
            continue
        if token_id >= prompt_start + prompt_token_count:
            continue
        rebased.append(
            parity_test_v7.ParityDump(
                int(dump.layer_id),
                str(dump.op_name),
                np.array(dump.data, copy=True),
                token_id - prompt_start,
                str(dump.dtype),
                source_token_id=int(getattr(dump, "source_token_id", token_id)),
                source_name=getattr(dump, "source_name", None),
            )
        )
    if len({int(getattr(dump, "token_id", 0)) for dump in rebased}) >= prompt_token_count:
        return rebased

    row_specs = _build_llama_row_specs(llama_dumps)
    if not row_specs:
        return list(ck_dumps)

    # A segmented multimodal prefill can emit several batched captures for the
    # same operation (for example text-before, visual, and text-after).  The
    # legacy dump header records only the final physical position, so all of
    # those batches can carry the same token id.  Select the batch that exactly
    # represents the requested trailing prompt window before expanding rows.
    # Falling back to the last sufficiently large batch preserves support for
    # older single-batch captures where the requested window is a suffix.
    selected_batched_dump: dict[tuple[int, str], int] = {}
    exact_candidates: dict[tuple[int, str], list[int]] = {}
    suffix_candidates: dict[tuple[int, str], list[int]] = {}
    for dump_idx, dump in enumerate(ck_dumps):
        op_name = _canonical_dump_op_name(str(dump.op_name))
        key = (int(dump.layer_id), op_name)
        row_spec = row_specs.get(key)
        if row_spec is None:
            continue
        row_elems, row_shape = row_spec
        flat_size = int(np.asarray(dump.data).size)
        if row_elems <= 0 or flat_size <= row_elems or flat_size % row_elems != 0:
            continue
        batch_rows = flat_size // row_elems
        if batch_rows == prompt_token_count:
            exact_candidates.setdefault(key, []).append(dump_idx)
        elif batch_rows > prompt_token_count:
            suffix_candidates.setdefault(key, []).append(dump_idx)
    for key in set(exact_candidates) | set(suffix_candidates):
        candidates = exact_candidates.get(key) or suffix_candidates.get(key) or []
        if candidates:
            selected_batched_dump[key] = candidates[-1]

    expanded: list[Any] = []
    for dump_idx, dump in enumerate(ck_dumps):
        op_name = _canonical_dump_op_name(str(dump.op_name))
        key = (int(dump.layer_id), op_name)
        row_spec = row_specs.get(key)
        if row_spec is None:
            expanded.append(dump)
            continue

        selected_idx = selected_batched_dump.get(key)
        if selected_idx is not None and dump_idx != selected_idx:
            continue

        row_elems, row_shape = row_spec
        flat = np.asarray(dump.data, dtype=np.float32).reshape(-1)
        if row_elems <= 0 or flat.size <= row_elems or flat.size % row_elems != 0:
            expanded.append(dump)
            continue

        batch_rows = flat.size // row_elems
        if batch_rows < prompt_token_count:
            expanded.append(dump)
            continue

        row_start = batch_rows - prompt_token_count
        head_major = (
            len(row_shape) == 2
            and row_shape[0] > 0
            and row_shape[1] > 0
            and flat.size % (int(row_shape[0]) * int(row_shape[1])) == 0
        )
        token_major_rope = head_major and op_name in {"qcur_rope", "kcur_rope"}
        if head_major:
            dim = int(row_shape[0])
            heads = int(row_shape[1])
            token_major_stride = dim * heads
            batch_rows = flat.size // token_major_stride
            if batch_rows < prompt_token_count:
                expanded.append(dump)
                continue
            if token_major_rope:
                # CK's dedicated post-RoPE dump helper has already converted
                # [head, token, dim] scratch storage to [token, head, dim].
                tensor = flat.reshape(batch_rows, heads, dim)
            else:
                tensor = flat.reshape(heads, batch_rows, dim)
        for prompt_idx in range(prompt_token_count):
            if head_major:
                token_idx = (batch_rows - prompt_token_count) + prompt_idx
                if token_major_rope:
                    row = tensor[token_idx, :, :].copy()
                else:
                    # Preserve CK's native head-major flat order here.
                    # compare_dumps() flattens both sides, and llama.cpp's dump
                    # index shape metadata does not imply NumPy/C-order transpose.
                    row = tensor[:, token_idx, :].copy()
            else:
                start = (row_start + prompt_idx) * row_elems
                end = start + row_elems
                row = flat[start:end].copy()
                if row_shape and int(np.prod(np.array(row_shape, dtype=np.int64))) == row.size:
                    row = row.reshape(row_shape)
            expanded.append(
                parity_test_v7.ParityDump(
                    int(dump.layer_id),
                    op_name,
                    row,
                    prompt_idx,
                    str(dump.dtype),
                    source_token_id=int(source_prompt_start + prompt_idx),
                    source_name=getattr(dump, "source_name", None),
                )
            )
    return expanded


def _trim_llama_prefill_decode_dumps(
    llama_dumps: list[Any],
    *,
    prompt_start_token: int,
    prompt_token_count: int,
) -> list[Any]:
    if prompt_token_count <= 0:
        return list(llama_dumps)

    prompt_start = max(0, int(prompt_start_token))
    grouped: dict[tuple[int, str], list[Any]] = {}
    for dump in llama_dumps:
        grouped.setdefault((int(dump.layer_id), str(dump.op_name)), []).append(dump)

    trimmed: list[Any] = []
    for (_, _), group in grouped.items():
        abs_tokens = sorted(
            {
                int(getattr(dump, "token_id", 0))
                for dump in group
                if prompt_start <= int(getattr(dump, "token_id", 0)) < prompt_start + prompt_token_count
            }
        )
        if len(abs_tokens) == prompt_token_count:
            selected_tokens = set(abs_tokens)
            token_rebase = {token_id: token_id - prompt_start for token_id in abs_tokens}
        else:
            tail_tokens = sorted({int(getattr(dump, "token_id", 0)) for dump in group})[-prompt_token_count:]
            if not tail_tokens:
                continue
            selected_tokens = set(tail_tokens)
            token_rebase = {token_id: idx for idx, token_id in enumerate(tail_tokens)}

        for dump in group:
            token_id = int(getattr(dump, "token_id", 0))
            if token_id not in selected_tokens:
                continue
            trimmed.append(
                parity_test_v7.ParityDump(
                    int(dump.layer_id),
                    str(dump.op_name),
                    np.array(dump.data, copy=True),
                    int(token_rebase[token_id]),
                    str(dump.dtype),
                    source_token_id=int(getattr(dump, "source_token_id", token_id)),
                    source_name=getattr(dump, "source_name", None),
                )
            )
    return trimmed


def _expand_llama_prefill_decode_dumps(
    llama_dumps: list[Any],
    *,
    prompt_token_count: int,
    prompt_start_token: int = 0,
) -> list[Any]:
    """Expand the final batched llama segment into canonical logical rows.

    Multimodal M-RoPE positions are not globally monotonic across the visual
    and trailing-text segments. Selecting a batch by its final position can
    therefore choose the visual batch instead of the last executed batch.
    Batch extent and execution order are the stable contract here.
    """
    if prompt_token_count <= 0:
        return list(llama_dumps)

    row_specs = _build_llama_row_specs(llama_dumps)
    grouped: dict[tuple[int, str], list[Any]] = {}
    for dump in llama_dumps:
        key = (int(dump.layer_id), _canonical_dump_op_name(str(dump.op_name)))
        grouped.setdefault(key, []).append(dump)

    expanded: list[Any] = []
    for key, dumps in grouped.items():
        row_spec = row_specs.get(key)
        if row_spec is None:
            expanded.extend(dumps)
            continue
        row_elems, row_shape = row_spec
        exact = [
            dump
            for dump in dumps
            if row_elems > 0
            and int(np.asarray(dump.data).size) == row_elems * prompt_token_count
        ]
        selected = exact[-1] if exact else None
        if selected is None:
            expanded.extend(
                _trim_llama_prefill_decode_dumps(
                    dumps,
                    prompt_start_token=prompt_start_token,
                    prompt_token_count=prompt_token_count,
                )
            )
            continue

        flat = np.asarray(selected.data, dtype=np.float32).reshape(-1)
        for prompt_idx in range(prompt_token_count):
            start = prompt_idx * row_elems
            row = flat[start : start + row_elems].copy()
            if row_shape and int(np.prod(np.array(row_shape, dtype=np.int64))) == row.size:
                row = row.reshape(row_shape)
            expanded.append(
                parity_test_v7.ParityDump(
                    int(selected.layer_id),
                    _canonical_dump_op_name(str(selected.op_name)),
                    row,
                    prompt_idx,
                    str(selected.dtype),
                    source_token_id=int(getattr(selected, "source_token_id", selected.token_id)),
                    source_name=getattr(selected, "source_name", None),
                )
            )
    return expanded

def _compare_dump_sets(
    ck_dumps: list[Any],
    llama_dumps: list[Any],
    *,
    atol: float,
    rtol: float,
    pass_filter: str,
) -> dict[str, Any]:
    llama_filtered = _augment_legacy_kqv_aliases(
        parity_test_v7._filter_by_pass(list(llama_dumps), pass_filter)
    )
    explicit_rope = frozenset(
        alias for pos_name, alias in (("Qcur_pos", "Qcur"), ("Kcur_pos", "Kcur"))
        if any(str(dump.op_name) == pos_name for dump in llama_filtered)
    )
    ck_filtered = _augment_legacy_kqv_aliases(
        parity_test_v7._filter_by_pass(list(ck_dumps), pass_filter),
        skip_rope_aliases=explicit_rope,
    )

    ck_by_key: dict[tuple[int, str], list[Any]] = {}
    for dump in ck_filtered:
        key = (int(dump.layer_id), _canonical_dump_op_name(str(dump.op_name)))
        ck_by_key.setdefault(key, []).append(dump)
    llama_by_key: dict[tuple[int, str], list[Any]] = {}
    for dump in llama_filtered:
        key = (int(dump.layer_id), _canonical_dump_op_name(str(dump.op_name)))
        llama_by_key.setdefault(key, []).append(dump)

    results: list[dict[str, Any]] = []
    # Dump files are emitted in graph execution order. Preserve that order so
    # first_issue identifies the first failing circuit boundary, not the first
    # failing operation alphabetically.
    all_keys: list[tuple[int, str]] = []
    seen_keys: set[tuple[int, str]] = set()
    for dump in [*ck_filtered, *llama_filtered]:
        key = (int(dump.layer_id), _canonical_dump_op_name(str(dump.op_name)))
        if key not in seen_keys:
            seen_keys.add(key)
            all_keys.append(key)
    for layer_id, op_name in all_keys:
        ck_candidates = ck_by_key.get((layer_id, op_name), [])
        llama_candidates = llama_by_key.get((layer_id, op_name), [])
        ck_dump, llama_dump, precomputed, ambiguous = parity_test_v7._pick_best_alignment(
            ck_candidates,
            llama_candidates,
            float(atol),
            float(rtol),
        )

        def candidates_are_equivalent(candidates: list[Any]) -> bool:
            if len(candidates) <= 1:
                return True
            first = candidates[0]
            first_token = int(getattr(first, "token_id", 0))
            first_data = np.asarray(first.data).reshape(-1)
            return all(
                int(getattr(candidate, "token_id", 0)) == first_token
                and np.array_equal(np.asarray(candidate.data).reshape(-1), first_data)
                for candidate in candidates[1:]
            )

        ambiguous = bool(ambiguous) and not (
            candidates_are_equivalent(ck_candidates)
            and candidates_are_equivalent(llama_candidates)
        )

        if ck_dump is None:
            results.append(
                {
                    "layer": int(layer_id),
                    "op": str(op_name),
                    "status": "MISSING",
                    "max_abs_diff": float("inf"),
                    "ck_missing": True,
                    "ck_candidates": 0,
                    "llama_candidates": len(llama_candidates),
                    "alignment_ambiguous": False,
                }
            )
            continue

        if llama_dump is None:
            results.append(
                {
                    "layer": int(layer_id),
                    "op": str(op_name),
                    "status": "WARN",
                    "max_abs_diff": 0.0,
                    "llama_missing": True,
                    "token": int(ck_dump.token_id),
                    "ck_token": int(ck_dump.token_id),
                    "llama_token": None,
                    "ck_source_token": int(getattr(ck_dump, "source_token_id", ck_dump.token_id)),
                    "ck_source_name": getattr(ck_dump, "source_name", None),
                    "ck_candidates": len(ck_candidates),
                    "llama_candidates": 0,
                    "alignment_ambiguous": bool(ambiguous),
                }
            )
            continue

        if ambiguous:
            results.append(
                {
                    "layer": int(layer_id),
                    "op": str(op_name),
                    "status": "ERROR",
                    "reason": "ambiguous_alignment",
                    "max_abs_diff": float("inf"),
                    "token": int(ck_dump.token_id),
                    "ck_token": int(ck_dump.token_id),
                    "llama_token": int(llama_dump.token_id),
                    "ck_source_token": int(getattr(ck_dump, "source_token_id", ck_dump.token_id)),
                    "llama_source_token": int(getattr(llama_dump, "source_token_id", llama_dump.token_id)),
                    "ck_candidates": len(ck_candidates),
                    "llama_candidates": len(llama_candidates),
                    "alignment_ambiguous": True,
                }
            )
            continue

        comp = precomputed if precomputed is not None else parity_test_v7.compare_dumps(
            llama_dump,
            ck_dump,
            float(atol),
            float(rtol),
        )
        results.append(
            {
                "layer": int(layer_id),
                "op": str(op_name),
                **comp,
                "token": int(ck_dump.token_id),
                "ck_token": int(ck_dump.token_id),
                "llama_token": int(llama_dump.token_id),
                "ck_source_token": int(getattr(ck_dump, "source_token_id", ck_dump.token_id)),
                "llama_source_token": int(getattr(llama_dump, "source_token_id", llama_dump.token_id)),
                "ck_source_name": getattr(ck_dump, "source_name", None),
                "llama_source_name": getattr(llama_dump, "source_name", None),
                "ck_candidates": len(ck_candidates),
                "llama_candidates": len(llama_candidates),
                "alignment_ambiguous": bool(ambiguous),
            }
        )

    summary = _summarize_statuses(results)
    first_issue = next((row for row in results if str(row.get("status", "")).upper() in {"ERROR", "FAIL"}), None)
    return {
        "summary": summary,
        "first_issue": first_issue,
        "results": results,
    }


_PREFILL_STATE_SNAPSHOT_OPS = {"state_predelta", "new_state"}


def _normalize_ck_attention_head_major_layout(
    dumps: list[Any], runtime_config: dict[str, Any]
) -> list[Any]:
    """Canonicalize exported attention rows to token-major oracle order.

    The production attention providers intentionally keep Q/K in
    ``[head, token, dim]`` storage. llama.cpp's graph callback exposes the
    corresponding normalization and RoPE edges as ``[token, head, dim]``.
    X-ray compares logical edges, so transpose the captured copy only; model
    execution and provider storage remain untouched.
    """
    q_heads = int(
        runtime_config.get("num_attention_heads", 0)
        or runtime_config.get("num_heads", 0)
        or 0
    )
    kv_heads = int(
        runtime_config.get("num_key_value_heads", 0)
        or runtime_config.get("num_kv_heads", 0)
        or 0
    )
    default_head_dim = int(runtime_config.get("head_dim", 0) or 0)
    if q_heads <= 0 or kv_heads <= 0 or default_head_dim <= 0:
        return dumps
    head_major = {
        "qk_norm_q": (q_heads, "layer_q_head_dim"),
        "rope_q": (q_heads, "layer_q_head_dim"),
        "qk_norm_k": (kv_heads, "layer_k_head_dim"),
        "rope_k": (kv_heads, "layer_k_head_dim"),
        "attn_pregate": (q_heads, "layer_v_head_dim"),
    }
    for dump in dumps:
        op_name = _canonical_dump_op_name(str(dump.op_name))
        layout = head_major.get(op_name)
        if layout is None:
            continue
        heads, layer_dim_key = layout
        head_dim = default_head_dim
        layer_dims = runtime_config.get(layer_dim_key)
        layer_id = int(dump.layer_id)
        if (
            isinstance(layer_dims, list)
            and 0 <= layer_id < len(layer_dims)
            and int(layer_dims[layer_id] or 0) > 0
        ):
            head_dim = int(layer_dims[layer_id])
        values = np.asarray(dump.data)
        row_width = int(heads) * int(head_dim)
        if values.size == 0 or values.size % row_width != 0:
            continue
        rows = int(values.size // row_width)
        dump.data = np.ascontiguousarray(
            values.reshape(heads, rows, head_dim).transpose(1, 0, 2)
        )
    return dumps


def _coalesce_multimodal_prefill_segments(
    dumps: list[Any],
    row_specs: dict[tuple[int, str], tuple[int, tuple[int, ...]]],
    segments: list[tuple[str, int, int]],
) -> list[Any]:
    """Coalesce segmented prefill captures into one logical prompt tensor.

    The legacy CK dump header carries a decode token id, not a prefill pass or
    segment id. Segmented multimodal prefill can consequently emit text-before,
    visual, and text-after tensors with the same token id. Tensor extent and
    execution order are the unambiguous contract for row-valued activations.

    Persistent recurrent state is not row-valued. ``state_predelta`` is the
    state before the first segment and ``new_state`` is the state after the
    final segment. Selecting those snapshots prevents three state tensors from
    being mistaken for three token batches.
    """
    grouped: dict[tuple[int, str], list[Any]] = {}
    key_order: list[tuple[int, str]] = []
    for dump in dumps:
        key = (int(dump.layer_id), _canonical_dump_op_name(str(dump.op_name)))
        if key not in grouped:
            key_order.append(key)
        grouped.setdefault(key, []).append(dump)

    coalesced: list[Any] = []
    total_rows = sum(int(count) for _, count, _ in segments)
    for key in key_order:
        candidates = grouped[key]
        if key[1] in _PREFILL_STATE_SNAPSHOT_OPS:
            selected = candidates[0] if key[1] == "state_predelta" else candidates[-1]
            coalesced.append(
                parity_test_v7.ParityDump(
                    int(selected.layer_id),
                    key[1],
                    np.array(selected.data, copy=False),
                    0,
                    str(selected.dtype),
                    source_token_id=int(
                        getattr(selected, "source_token_id", selected.token_id)
                    ),
                    source_name=getattr(selected, "source_name", None),
                )
            )
            continue

        row_spec = row_specs.get(key)
        if row_spec is None:
            coalesced.extend(candidates)
            continue
        row_elems, row_shape = row_spec
        if row_elems <= 0:
            coalesced.extend(candidates)
            continue

        exact = [
            dump
            for dump in candidates
            if int(np.asarray(dump.data).size) == int(row_elems) * int(total_rows)
        ]
        if exact:
            selected = exact[-1]
            coalesced.append(
                parity_test_v7.ParityDump(
                    int(selected.layer_id),
                    key[1],
                    np.array(selected.data, copy=False),
                    0,
                    str(selected.dtype),
                    source_token_id=int(
                        getattr(selected, "source_token_id", selected.token_id)
                    ),
                    source_name=getattr(selected, "source_name", None),
                )
            )
            continue

        ordered: list[Any] = []
        cursor = 0
        for _, segment_rows, segment_start in segments:
            match_idx = next(
                (
                    idx
                    for idx in range(cursor, len(candidates))
                    if int(np.asarray(candidates[idx].data).size)
                    == int(row_elems) * int(segment_rows)
                ),
                None,
            )
            if match_idx is not None:
                ordered.append(candidates[match_idx])
                cursor = match_idx + 1
                continue
            token_rows = candidates[cursor:cursor + int(segment_rows)]
            if len(token_rows) != int(segment_rows) or any(
                int(np.asarray(row.data).size) != int(row_elems)
                or int(row.token_id) != int(segment_start) + offset
                for offset, row in enumerate(token_rows)
            ):
                ordered = []
                break
            ordered.extend(token_rows)
            cursor += int(segment_rows)
        if not ordered or sum(int(np.asarray(row.data).size) for row in ordered) != int(row_elems) * int(total_rows):
            coalesced.extend(candidates)
            continue

        # GGML ``ne`` metadata is least-significant-dimension first and is not
        # a NumPy/C-order shape. Its token extent can look like a valid NumPy
        # axis while the file bytes are still contiguous token rows. Preserve
        # physical row order across segments, then attach the logical shape.
        merged = np.concatenate(
            [np.asarray(array.data).reshape(-1) for array in ordered]
        )
        if (
            row_shape
            and int(np.prod(np.array(row_shape, dtype=np.int64))) == int(row_elems)
        ):
            merged = merged.reshape((int(total_rows), *row_shape))
        selected = ordered[-1]
        coalesced.append(
            parity_test_v7.ParityDump(
                int(selected.layer_id),
                key[1],
                merged,
                0,
                str(selected.dtype),
                source_token_id=int(getattr(selected, "source_token_id", selected.token_id)),
                source_name=getattr(selected, "source_name", None),
            )
        )
    return coalesced


def _capture_ck_dump(
    runtime: dict[str, Any],
    prefix_embeddings: array,
    prefix_tokens: int,
    token_ids: list[int],
    dump_dir: Path,
    prefix_row_dim: int,
    *,
    tokens_before: list[int] | None = None,
    prefix_grid: tuple[int, int] | None = None,
    prefix_text_pos: int | None = None,
    prefix_decode_policy: str = "causal_mixed_prefix",
    sequential_text: bool = False,
    ck_strict_parity: bool = True,
) -> dict[str, Any]:
    target = dump_dir / "dump.bin"
    writer_preinitialized = target.exists()
    if dump_dir.exists() and not writer_preinitialized:
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    old_dump = os.environ.get("CK_PARITY_DIR")
    old_cwd = Path.cwd()
    fallback_dir = dump_dir / "ck_parity_dumps"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CK_PARITY_DIR"] = str(dump_dir)
    try:
        # Some parity runs load generated C through ctypes before Python's
        # os.environ update is visible to libc getenv(). Force the C process
        # environment too, so ck_dump_init(NULL) always sees the dump dir.
        try:
            import ctypes as _ctypes
            _libc = _ctypes.CDLL(None)
            _libc.setenv.argtypes = [_ctypes.c_char_p, _ctypes.c_char_p, _ctypes.c_int]
            _libc.setenv(b"CK_PARITY_DIR", str(dump_dir).encode(), 1)
        except Exception:
            pass
        # If the generated C still falls back to ck_parity_dumps/dump.bin,
        # run from dump_dir and harvest that fallback file after execution.
        os.chdir(dump_dir)
        result = bridge_runner_v8._run_decoder(
            runtime,
            prefix_embeddings,
            prefix_tokens,
            token_ids,
            tokens_before=tokens_before,
            prefix_embed_dim=prefix_row_dim,
            prefix_grid=prefix_grid,
            prefix_text_pos=prefix_text_pos,
            prefix_decode_policy=prefix_decode_policy,
            sequential_text=sequential_text,
            strict_parity=ck_strict_parity,
        )
        fallback = fallback_dir / "dump.bin"
        if not target.exists() and fallback.exists():
            shutil.move(str(fallback), str(target))
        return result
    finally:
        os.chdir(old_cwd)
        if old_dump is None:
            os.environ.pop("CK_PARITY_DIR", None)
            try:
                import ctypes as _ctypes
                _libc = _ctypes.CDLL(None)
                _libc.unsetenv.argtypes = [_ctypes.c_char_p]
                _libc.unsetenv(b"CK_PARITY_DIR")
            except Exception:
                pass
        else:
            os.environ["CK_PARITY_DIR"] = old_dump
            try:
                import ctypes as _ctypes
                _libc = _ctypes.CDLL(None)
                _libc.setenv.argtypes = [_ctypes.c_char_p, _ctypes.c_char_p, _ctypes.c_int]
                _libc.setenv(b"CK_PARITY_DIR", old_dump.encode(), 1)
            except Exception:
                pass


def _capture_dump_compare(
    gguf_path: Path,
    runtime: dict[str, Any],
    prefix_embeddings: array,
    prefix_tokens: int,
    token_ids: list[int],
    *,
    tokens_before: list[int] | None = None,
    prefix_row_dim: int,
    ctx_len: int,
    top_k: int,
    threads: int,
    dump_root: Path,
    dump_names: str,
    ck_extra_dump_names: str = "",
    dump_pass: str,
    dump_atol: float,
    dump_rtol: float,
    prefix_grid: tuple[int, int] | None = None,
    prefix_text_pos: int | None = None,
    prefix_decode_policy: str = "causal_mixed_prefix",
    sequential_text: bool = False,
    ck_strict_parity: bool = True,
    llama_prefix_decode_mode: str = "batched",
    llama_decode_mode: str = "sequential",
    llama_flash_attention: str = "disabled",
    dump_nonflash_inputs: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    runtime_config = dict((runtime.get("manifest") or {}).get("config") or {})
    layer_count = int(runtime_config.get("num_layers", 0) or 0)
    oracle_graph = str(runtime_config.get("model") or "")
    post_layer_embedding_layers = _post_layer_embedding_layers(runtime)
    llama_dump_names = _resolve_llama_dump_names(
        dump_names,
        layer_count=layer_count,
        post_layer_embedding_layers=post_layer_embedding_layers,
        oracle_graph=oracle_graph,
    )
    semantic_names = {
        re.sub(r"-\d+$", "", item.strip())
        for item in str(dump_names).split(",")
        if item.strip()
    }
    if prefix_tokens > 0:
        prefix_path = dump_root / "prefix.f32"
        prefix_path.parent.mkdir(parents=True, exist_ok=True)
        prefix_path.write_bytes(prefix_embeddings.tobytes())
    else:
        prefix_path = None

    llama_dump_dir = dump_root / "llama"
    ck_dump_dir = dump_root / "ck"
    llama_capture = _run_llama_capture(
        gguf_path,
        token_ids,
        int(ctx_len),
        int(top_k),
        int(threads),
        tokens_before=tokens_before,
        prefix_path=prefix_path,
        prefix_grid=prefix_grid,
        prefix_row_dim=int(prefix_row_dim),
        prefix_text_pos=prefix_text_pos,
        prefix_decode_mode=str(llama_prefix_decode_mode),
        prefix_decode_policy=prefix_decode_policy,
        decode_mode=str(llama_decode_mode),
        flash_attention=str(llama_flash_attention),
        dump_dir=llama_dump_dir,
        dump_names=llama_dump_names,
        dump_nonflash_inputs=dump_nonflash_inputs,
    )
    nonflash_captures = sorted(llama_dump_dir.glob("kqv_out-*.nonflash_q.json")) if dump_nonflash_inputs else []
    if dump_nonflash_inputs and not nonflash_captures:
        raise RuntimeError("requested non-flash operand capture produced no attention operands")
    ck_dump_names = _ck_dump_filter_names(
        dump_names, post_layer_embedding_layers=post_layer_embedding_layers
    )
    if ck_extra_dump_names:
        extra_names = _ck_dump_filter_names(
            ck_extra_dump_names,
            post_layer_embedding_layers=post_layer_embedding_layers,
        )
        ck_dump_names = ",".join(filter(None, (ck_dump_names, extra_names)))
    requested_cache = {
        (layer, name)
        for item in ck_dump_names.split(",") if item
        for layer, name in [parity_test_v7._normalize_layer_and_op(-1, item)]
        if name in {"Kcache_post_store", "Vcache_post_store"}
    }
    old_ck_op_filter = os.environ.get("CK_PARITY_OP_FILTER")
    old_cache_capture = os.environ.get("CK_PARITY_CAPTURE_F16_CACHE")
    if ck_dump_names:
        os.environ["CK_PARITY_OP_FILTER"] = ck_dump_names
    if requested_cache:
        os.environ["CK_PARITY_CAPTURE_F16_CACHE"] = "1"
    try:
        try:
            import ctypes as _ctypes
            _libc = _ctypes.CDLL(None)
            _libc.setenv.argtypes = [_ctypes.c_char_p, _ctypes.c_char_p, _ctypes.c_int]
            if ck_dump_names:
                _libc.setenv(b"CK_PARITY_OP_FILTER", ck_dump_names.encode(), 1)
            if requested_cache:
                _libc.setenv(b"CK_PARITY_CAPTURE_F16_CACHE", b"1", 1)
        except Exception:
            pass
        ck = _capture_ck_dump(
            runtime,
            prefix_embeddings,
            prefix_tokens,
            token_ids,
            ck_dump_dir,
            int(prefix_row_dim),
            tokens_before=tokens_before,
            prefix_grid=prefix_grid,
            prefix_text_pos=prefix_text_pos,
            prefix_decode_policy=prefix_decode_policy,
            sequential_text=sequential_text,
            ck_strict_parity=ck_strict_parity,
        )
    finally:
        if old_ck_op_filter is None:
            os.environ.pop("CK_PARITY_OP_FILTER", None)
            try:
                import ctypes as _ctypes
                _libc = _ctypes.CDLL(None)
                _libc.unsetenv.argtypes = [_ctypes.c_char_p]
                _libc.unsetenv(b"CK_PARITY_OP_FILTER")
            except Exception:
                pass
        else:
            os.environ["CK_PARITY_OP_FILTER"] = old_ck_op_filter
            try:
                import ctypes as _ctypes
                _libc = _ctypes.CDLL(None)
                _libc.setenv.argtypes = [_ctypes.c_char_p, _ctypes.c_char_p, _ctypes.c_int]
                _libc.setenv(b"CK_PARITY_OP_FILTER", old_ck_op_filter.encode(), 1)
            except Exception:
                pass
        if requested_cache:
            if old_cache_capture is None:
                os.environ.pop("CK_PARITY_CAPTURE_F16_CACHE", None)
                try:
                    _libc.unsetenv(b"CK_PARITY_CAPTURE_F16_CACHE")
                except Exception:
                    pass
            else:
                os.environ["CK_PARITY_CAPTURE_F16_CACHE"] = old_cache_capture
                try:
                    _libc.setenv(b"CK_PARITY_CAPTURE_F16_CACHE", old_cache_capture.encode(), 1)
                except Exception:
                    pass

    ck_dump_path = ck_dump_dir / "dump.bin"
    ck_dumps = parity_test_v7.read_dump_file(ck_dump_path)
    captured_cache = {(dump.layer_id, dump.op_name) for dump in ck_dumps}
    missing_cache = {
        (layer, name) for layer, name in requested_cache
        if not any(
            captured_name == name and (layer < 0 or captured_layer == layer)
            for captured_layer, captured_name in captured_cache
        )
    }
    if missing_cache:
        raise RuntimeError(f"requested CKE post-store cache capture missing: {sorted(missing_cache)}")
    llama_dumps = _load_llama_dump_dir(
        llama_dump_dir,
        post_layer_embedding_layers=post_layer_embedding_layers,
        oracle_graph=oracle_graph,
    )
    llama_dumps = _apply_requested_oracle_attention_semantics(
        llama_dumps, semantic_names
    )
    ck_dumps = _augment_layer_input_aliases(
        ck_dumps,
        layer_count=layer_count,
        alias_after_attn="after_attn" in semantic_names,
        post_layer_embedding_layers=post_layer_embedding_layers,
    )
    llama_dumps = _augment_layer_input_aliases(
        llama_dumps,
        layer_count=layer_count,
        alias_after_attn="after_attn" in semantic_names,
        post_layer_embedding_layers=post_layer_embedding_layers,
    )
    tokens_before_count = len(list(tokens_before or []))
    ck_prompt_start_token = None
    llama_prompt_start_token = None
    compare_pass = str(dump_pass)
    prefill_segments: list[dict[str, Any]] | None = None
    if compare_pass == "decode":
        ck_prompt_start_token, llama_prompt_start_token = _resolve_decode_prompt_start_tokens(
            tokens_before_count=tokens_before_count,
            prefix_tokens=int(prefix_tokens),
            prefix_text_pos=prefix_text_pos,
            llama_meta=dict(llama_capture.get("meta") or {}),
        )
        llama_dumps = _expand_llama_prefill_decode_dumps(
            llama_dumps,
            prompt_token_count=len(token_ids),
            prompt_start_token=int(llama_prompt_start_token),
        )
        ck_dumps = _expand_ck_prefill_decode_dumps(
            ck_dumps,
            llama_dumps,
            prompt_start_token=int(ck_prompt_start_token),
            prompt_token_count=len(token_ids),
        )
    elif compare_pass == "prefill" and prefix_tokens > 0:
        segment_specs = [
            ("text_before", len(list(tokens_before or [])), 0),
            ("visual", int(prefix_tokens), len(list(tokens_before or []))),
            (
                "text_after",
                len(token_ids),
                len(list(tokens_before or [])) + int(prefix_tokens),
            ),
        ]
        segment_specs = [segment for segment in segment_specs if segment[1] > 0]
        ck_dumps = _normalize_ck_attention_head_major_layout(ck_dumps, runtime_config)
        row_specs = _build_llama_row_specs(llama_dumps)
        ck_dumps = _coalesce_multimodal_prefill_segments(ck_dumps, row_specs, segment_specs)
        llama_dumps = _coalesce_multimodal_prefill_segments(
            llama_dumps, row_specs, segment_specs
        )
        compare_pass = "all"
        prefill_segments = [
            {"name": name, "rows": int(rows), "physical_start": int(start)}
            for name, rows, start in segment_specs
        ]
    compare = _compare_dump_sets(
        ck_dumps,
        llama_dumps,
        atol=float(dump_atol),
        rtol=float(dump_rtol),
        pass_filter=compare_pass,
    )

    status = "ok"
    if not ck_dumps:
        status = "error"
    elif compare["summary"]["error"] > 0 or compare["summary"]["fail"] > 0:
        status = "fail"

    return ck, {
        "status": status,
        "dump_names": [item.strip() for item in str(dump_names).split(",") if item.strip()],
        "llama_dump_names": [
            item.strip() for item in llama_dump_names.split(",") if item.strip()
        ],
        "ck_dump_names": [item.strip() for item in ck_dump_names.split(",") if item.strip()],
        "pass_filter": str(dump_pass),
        "comparison_pass_filter": compare_pass,
        "prefill_segments": prefill_segments,
        "atol": float(dump_atol),
        "rtol": float(dump_rtol),
        "ck_dump_path": str(ck_dump_path),
        "llama_dump_dir": str(llama_dump_dir),
        "llama_decode_mode": str(llama_capture["meta"].get("decode_mode", "sequential")),
        "llama_flash_attention_mode": str(
            llama_capture["meta"].get("flash_attention_mode", "unknown")
        ),
        "llama_dumped": int(llama_capture["meta"].get("dumped", 0)),
        "llama_nonflash_input_captures": len(nonflash_captures),
        "prefix_path": None if prefix_path is None else str(prefix_path),
        "tokens_before_count": int(tokens_before_count),
        "ck_prompt_start_token": None if ck_prompt_start_token is None else int(ck_prompt_start_token),
        "llama_prompt_start_token": None if llama_prompt_start_token is None else int(llama_prompt_start_token),
        **compare,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v8 decoder first-token parity against local llama.cpp")
    ap.add_argument("--gguf", required=False, type=Path, help="Decoder GGUF to lower/codegen and replay")
    ap.add_argument("--bridge-report", type=Path, default=None, help="Optional bridge_report.json from run_multimodal_bridge_v8; replays the exact segmented multimodal prompt")
    ap.add_argument("--workdir", required=True, type=Path, help="Artifact/output directory")
    ap.add_argument("--prompt", type=str, default=None, help="Prompt text to tokenize through the GGUF tokenizer")
    ap.add_argument("--tokens", type=str, default=None, help="Explicit comma-separated token IDs")
    ap.add_argument("--tokens-before", type=str, default=None, help="Optional comma-separated token IDs that must appear before the multimodal prefix")
    ap.add_argument("--tokens-after", type=str, default=None, help="Optional comma-separated token IDs that must appear after the multimodal prefix")
    ap.add_argument("--prefix-f32", type=Path, default=None, help="Optional float32 prefix embeddings for ck_model_forward_mixed")
    ap.add_argument("--llama-prefix-f32", type=Path, default=None, help="Optional separately produced llama.cpp prefix; requires a CKE prefix and compares full image-to-logit behavior, not decoder arithmetic alone")
    ap.add_argument("--encoder-prefix-report", type=Path, default=None, help="Optional encoder capture report binding separate prefix files to their producer artifacts")
    ap.add_argument("--prefix-row-dim", type=int, default=None, help="Optional explicit row width for --prefix-f32 (for example qwen3vl n_embd_inp)")
    ap.add_argument("--prefix-grid-x", type=int, default=None, help="Optional explicit multimodal prefix grid width")
    ap.add_argument("--prefix-grid-y", type=int, default=None, help="Optional explicit multimodal prefix grid height")
    ap.add_argument("--prefix-text-pos", type=int, default=None, help="Optional explicit text rope position after the prefix grid")
    ap.add_argument("--synthetic-prefix-tokens", type=int, default=0, help="Use N zero prefix rows instead of --prefix-f32")
    ap.add_argument("--ctx-len", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument(
        "--llama-flash-attention", choices=("disabled", "auto", "enabled"), default="disabled",
        help="Oracle attention implementation; use enabled for CKE FP16 flash-provider comparisons",
    )
    ap.add_argument("--require-top1-match", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--min-topk-overlap", type=float, default=0.50)
    ap.add_argument("--max-abs-threshold", type=float, default=None)
    ap.add_argument("--max-rmse-threshold", type=float, default=None)
    ap.add_argument("--dump-dir", type=Path, default=None, help="Optional directory to capture CK and llama decoder dumps")
    ap.add_argument(
        "--dump-names",
        type=str,
        default="Qcur-0,Kcur-0,Vcur-0,Qcur_normed-0,Kcur_normed-0,kqv_out-0",
        help="Comma-separated llama dump names for sequential decoder dump capture",
    )
    ap.add_argument("--sequential-text", action="store_true", help="Replay text IDs one at a time on both backends")
    ap.add_argument("--dump-pass", choices=("all", "prefill", "decode"), default="decode")
    ap.add_argument("--dump-nonflash-inputs", action="store_true",
                    help="Capture actual non-flash Q/K/V/mask operands with oracle attention outputs")
    ap.add_argument(
        "--ck-extra-dump-names",
        type=str,
        default="",
        help=("Additional CKE-only dump names; not passed to llama.cpp. An unnumbered "
              "post-store cache name requires presence in at least one layer; use -N "
              "suffixes to require specific layers."),
    )
    ap.add_argument("--dump-atol", type=float, default=1.0e-4)
    ap.add_argument("--dump-rtol", type=float, default=1.0e-3)
    ap.add_argument("--ck-strict-parity", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--json-out", type=Path, default=None, help="Optional explicit JSON report path")
    args = ap.parse_args(argv)
    for name, value in (("max-abs-threshold", args.max_abs_threshold),
                        ("max-rmse-threshold", args.max_rmse_threshold)):
        if value is not None and (not math.isfinite(value) or value < 0):
            ap.error(f"--{name} must be finite and nonnegative")

    if args.llama_prefix_f32 is not None and args.dump_dir is not None:
        ap.error("--dump-dir is not a decoder-arithmetic comparison with separate prefixes")
    if args.dump_nonflash_inputs and (args.dump_dir is None or args.llama_flash_attention != "disabled"):
        ap.error("--dump-nonflash-inputs requires --dump-dir and disabled oracle flash attention")
    if args.encoder_prefix_report is not None and args.llama_prefix_f32 is None:
        ap.error("--encoder-prefix-report requires --llama-prefix-f32")

    if int(args.threads) > 0:
        os.environ["CK_NUM_THREADS"] = str(int(args.threads))
        os.environ["OMP_NUM_THREADS"] = str(int(args.threads))

    bridge_report = _load_bridge_report(args.bridge_report.resolve()) if args.bridge_report is not None else None
    runtime_overrides = _decoder_runtime_overrides(bridge_report)
    prefix_decode_policy = _prefix_decode_policy(bridge_report)
    resolved_prefix_path, _ = _bridge_prefix_path(
        bridge_report,
        args.prefix_f32.resolve() if args.prefix_f32 is not None else None,
        int(args.synthetic_prefix_tokens),
    )
    if args.gguf is not None:
        gguf_path = args.gguf.resolve()
    elif bridge_report is not None:
        gguf_value = str(((bridge_report.get("decoder_runtime") or {}).get("gguf") or "")).strip()
        if not gguf_value:
            raise ValueError("--gguf is required when bridge report does not include decoder_runtime.gguf")
        gguf_path = Path(gguf_value).resolve()
    else:
        raise ValueError("pass --gguf or --bridge-report")
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    decoder_dir = workdir / "decoder"
    json_out = args.json_out.resolve() if args.json_out is not None else workdir / "decoder_first_token_parity_report.json"
    protected = [gguf_path, args.bridge_report, args.encoder_prefix_report,
                 args.prefix_f32, args.llama_prefix_f32]
    if bridge_report is not None and bridge_report.get("prefix_dump_path"):
        protected.append(Path(str(bridge_report["prefix_dump_path"])))
    if any(path is not None and json_out == Path(path).resolve() for path in protected):
        raise ValueError("decoder parity output must not overwrite an input artifact")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.unlink(missing_ok=True)

    requested_ctx_source = args.ctx_len
    if requested_ctx_source is None and bridge_report is not None and bridge_report.get("decoder_context_len") is not None:
        requested_ctx_source = int(bridge_report.get("decoder_context_len") or 0)
    requested_ctx_len = max(1, int(requested_ctx_source if requested_ctx_source is not None else 256))
    decoder_runtime = bridge_runner_v8._prepare_decoder_runtime(
        gguf_path,
        decoder_dir,
        parity_dump=args.dump_dir is not None,
        context_override=requested_ctx_len,
        runtime_config_overrides=runtime_overrides,
    )
    tokenizer = GGUFTokenizer.from_gguf(str(gguf_path))
    resolved_prompt, token_ids_before, token_ids_after, prompt_meta = _resolve_prompt_token_segments(
        tokenizer,
        prompt=args.prompt,
        tokens_csv=args.tokens,
        tokens_before_csv=args.tokens_before,
        tokens_after_csv=args.tokens_after,
        bridge_report=bridge_report,
    )
    prefix_embeddings, prefix_tokens, prefix_row_dim, prefix_source = _load_prefix_embeddings(
        resolved_prefix_path,
        int(args.synthetic_prefix_tokens),
        int(decoder_runtime["embed_dim"]),
        int(decoder_runtime.get("input_embed_dim", 0) or 0),
        int(args.prefix_row_dim) if args.prefix_row_dim is not None else None,
    )
    _verify_bridge_prefix_binding(bridge_report, resolved_prefix_path, prefix_tokens, prefix_row_dim)
    separate_prefixes = args.llama_prefix_f32 is not None
    if separate_prefixes:
        if resolved_prefix_path is None or int(args.synthetic_prefix_tokens) > 0:
            raise ValueError("--llama-prefix-f32 requires a real CKE --prefix-f32 or bridge prefix dump")
        llama_prefix_path = args.llama_prefix_f32.resolve()
        if llama_prefix_path == resolved_prefix_path:
            raise ValueError("separate prefix inputs must use different files")
        _, llama_prefix_tokens, llama_prefix_row_dim, _ = _load_prefix_embeddings(
            llama_prefix_path, 0, int(decoder_runtime["embed_dim"]),
            int(decoder_runtime.get("input_embed_dim", 0) or 0), int(prefix_row_dim),
        )
        if (llama_prefix_tokens, llama_prefix_row_dim) != (prefix_tokens, prefix_row_dim):
            raise ValueError(
                "separate prefix geometry mismatch: "
                f"CKE=({prefix_tokens}, {prefix_row_dim}) "
                f"llama=({llama_prefix_tokens}, {llama_prefix_row_dim})"
            )
        llama_prefix_sha256 = hashlib.sha256(llama_prefix_path.read_bytes()).hexdigest()
    prefix_provenance = (
        _verify_encoder_prefix_report(
            args.encoder_prefix_report.resolve(), resolved_prefix_path,
            llama_prefix_path, prefix_tokens, prefix_row_dim,
            args.bridge_report.resolve() if args.bridge_report is not None else None,
        ) if args.encoder_prefix_report is not None else None
    )
    total_prompt_tokens = len(token_ids_before) + len(token_ids_after)
    resolved_ctx_len = max(requested_ctx_len, int(prefix_tokens) + total_prompt_tokens, 1)
    if resolved_ctx_len != requested_ctx_len:
        decoder_runtime = bridge_runner_v8._prepare_decoder_runtime(
            gguf_path,
            decoder_dir,
            parity_dump=args.dump_dir is not None,
            context_override=resolved_ctx_len,
            runtime_config_overrides=runtime_overrides,
        )
    memory_contract = _verify_runtime_memory_contracts(decoder_runtime)
    if not separate_prefixes:
        llama_prefix_path = _materialize_llama_prefix(
            prefix_embeddings,
            prefix_tokens,
            workdir,
            prefix_path=resolved_prefix_path,
        )

    bridge_grid_x = None if bridge_report is None or bridge_report.get("prefix_grid_x") is None else int(bridge_report.get("prefix_grid_x"))
    bridge_grid_y = None if bridge_report is None or bridge_report.get("prefix_grid_y") is None else int(bridge_report.get("prefix_grid_y"))
    resolved_prefix_grid = _resolve_prefix_grid(
        prefix_tokens,
        int(args.prefix_grid_x) if args.prefix_grid_x is not None else bridge_grid_x,
        int(args.prefix_grid_y) if args.prefix_grid_y is not None else bridge_grid_y,
    )
    resolved_prefix_text_pos = (
        int(args.prefix_text_pos)
        if args.prefix_text_pos is not None
        else (
            int(bridge_report.get("prefix_text_pos"))
            if bridge_report is not None and bridge_report.get("prefix_text_pos") is not None
            else (
                len(token_ids_before) + max(int(resolved_prefix_grid[0]), int(resolved_prefix_grid[1]))
                if resolved_prefix_grid is not None
                else len(token_ids_before) + int(prefix_tokens)
            )
        )
    )
    if args.sequential_text and (prefix_tokens or token_ids_before or (args.dump_dir and args.dump_pass != "decode")):
        ap.error("--sequential-text requires one text segment and decode dumps")
    ll = _run_llama_capture(
        gguf_path,
        token_ids_after,
        int(resolved_ctx_len),
        int(args.top_k),
        int(args.threads),
        tokens_before=token_ids_before,
        prefix_path=llama_prefix_path,
        prefix_grid=resolved_prefix_grid,
        prefix_row_dim=int(prefix_row_dim),
        prefix_text_pos=resolved_prefix_text_pos,
        prefix_decode_policy=prefix_decode_policy,
        decode_mode="sequential" if args.sequential_text else "batched",
        flash_attention=str(args.llama_flash_attention),
    )
    if separate_prefixes and hashlib.sha256(llama_prefix_path.read_bytes()).hexdigest() != llama_prefix_sha256:
        raise RuntimeError("separate llama prefix changed during capture")
    position_contract = _build_multimodal_position_contract(
        tokens_before_count=len(token_ids_before),
        prefix_tokens=int(prefix_tokens),
        prefix_grid=resolved_prefix_grid,
        prefix_text_pos=resolved_prefix_text_pos,
        llama_meta=dict(ll.get("meta") or {}),
    )

    dump_report: dict[str, Any] | None = None
    if args.dump_dir is not None:
        dump_root = args.dump_dir.resolve()
        ck, dump_report = _capture_dump_compare(
            gguf_path,
            decoder_runtime,
            prefix_embeddings,
            prefix_tokens,
            token_ids_after,
            tokens_before=token_ids_before,
            prefix_row_dim=int(prefix_row_dim),
            ctx_len=int(resolved_ctx_len),
            top_k=int(args.top_k),
            threads=int(args.threads),
            dump_root=dump_root,
            dump_names=str(args.dump_names),
            ck_extra_dump_names=str(args.ck_extra_dump_names),
            dump_pass=str(args.dump_pass),
            llama_decode_mode="batched" if args.dump_pass == "prefill" and not prefix_tokens else "sequential",
            dump_atol=float(args.dump_atol),
            dump_rtol=float(args.dump_rtol),
            prefix_grid=resolved_prefix_grid,
            prefix_text_pos=resolved_prefix_text_pos,
            prefix_decode_policy=prefix_decode_policy,
            llama_flash_attention=str(args.llama_flash_attention),
            dump_nonflash_inputs=bool(args.dump_nonflash_inputs),
            sequential_text=args.sequential_text,
            ck_strict_parity=bool(args.ck_strict_parity),
        )
    else:
        ck = bridge_runner_v8._run_decoder(
            decoder_runtime,
            prefix_embeddings,
            prefix_tokens,
            token_ids_after,
            tokens_before=token_ids_before,
            prefix_embed_dim=prefix_row_dim,
            prefix_grid=resolved_prefix_grid,
            prefix_text_pos=resolved_prefix_text_pos,
            prefix_decode_policy=prefix_decode_policy,
            sequential_text=args.sequential_text,
            strict_parity=bool(args.ck_strict_parity),
        )

    ck_logits = np.array(ck["logits"], dtype=np.float32, copy=False)
    cmp = compare_first_token_logits_v7.compare_logits(ck_logits, ll["logits"], int(args.top_k))

    overlap_ok = cmp["topk_overlap_ratio"] >= float(args.min_topk_overlap)
    top1_ok = (not bool(args.require_top1_match)) or bool(cmp["top1_match"])
    max_abs_limit = float(args.max_abs_threshold) if args.max_abs_threshold is not None else None
    max_abs_ok = max_abs_limit is None or cmp["max_abs_diff"] <= max_abs_limit
    rmse_ok = args.max_rmse_threshold is None or cmp["rmse"] <= float(args.max_rmse_threshold)
    passed = bool(top1_ok and overlap_ok and max_abs_ok and rmse_ok)
    numerical_contract_declared = args.max_abs_threshold is not None and args.max_rmse_threshold is not None
    logit_status = _comparison_status(
        separate_prefixes=separate_prefixes,
        producers_verified=prefix_provenance is not None,
        numerical_contract_declared=numerical_contract_declared,
        numerical_match=passed,
    )
    status = _capture_aware_status(
        logit_status, dump_report,
        prefix_provenance.get("encoder_prefix_status") if prefix_provenance else None,
    )

    report = {
        "status": status,
        "pass": status == "pass",
        "logit_status": logit_status,
        "encoder_prefix_status": (
            prefix_provenance.get("encoder_prefix_status") if prefix_provenance else None
        ),
        "diagnostic_comparison_pass": passed if separate_prefixes else None,
        "sequential_text": args.sequential_text,
        "comparison_scope": "independent_image_to_first_logit" if separate_prefixes else "shared_prefix_decoder_first_logit",
        "gguf_path": str(gguf_path),
        "workdir": str(workdir),
        "decoder_runtime": {
            "embed_dim": int(decoder_runtime["embed_dim"]),
            "vocab_size": int(decoder_runtime["vocab_size"]),
            "so_path": str(decoder_runtime["so_path"]),
            "c_path": str(decoder_runtime["c_path"]),
        },
        "memory_contract": memory_contract,
        "bridge_report_path": None if args.bridge_report is None else str(args.bridge_report.resolve()),
        "prompt": resolved_prompt,
        "formatted_prompt": str(prompt_meta.get("formatted_prompt") or resolved_prompt),
        "tokens": [int(tok) for tok in (token_ids_before + token_ids_after)],
        "prompt_token_count": total_prompt_tokens,
        "prompt_tokens_before_image": [int(tok) for tok in token_ids_before],
        "prompt_tokens_after_image": [int(tok) for tok in token_ids_after],
        "multimodal_prompt_segmented": bool(prompt_meta.get("uses_image_chunks")),
        "prefix_decode_policy": prefix_decode_policy,
        "llama_flash_attention_requested": str(args.llama_flash_attention),
        "llama_flash_attention_actual": str(ll["meta"].get("flash_attention_mode", "unknown")),
        "prefix": {
            "source": prefix_source,
            "tokens": int(prefix_tokens),
            "row_dim": int(prefix_row_dim),
            "path": None if resolved_prefix_path is None else str(resolved_prefix_path),
            "grid": None if resolved_prefix_grid is None else [int(resolved_prefix_grid[0]), int(resolved_prefix_grid[1])],
            "text_pos": int(resolved_prefix_text_pos),
            "llama_position_count": int(ll["meta"].get("prefix_position_count", prefix_tokens)),
            "llama_start_pos": int(ll["meta"].get("prefix_start_pos", len(token_ids_before))),
        },
        "prefix_input_scope": (
            "independent_preprocess_report_bound" if prefix_provenance is not None else
            "separate_files_unverified_producers" if separate_prefixes else "shared_prefix"
        ),
        "prefix_provenance": prefix_provenance,
        "prefix_input_identity": {
            "ck_sha256": hashlib.sha256(prefix_embeddings.tobytes()).hexdigest(),
            "llama_sha256": llama_prefix_sha256 if separate_prefixes else (
                hashlib.sha256(llama_prefix_path.read_bytes()).hexdigest()
                if llama_prefix_path is not None else None
            ),
            "llama_path": str(llama_prefix_path) if separate_prefixes else None,
        },
        "position_contract": position_contract,
        "ctx_len": int(resolved_ctx_len),
        "requested_ctx_len": int(requested_ctx_len),
        "thresholds": {
            "require_top1_match": bool(args.require_top1_match),
            "min_topk_overlap": float(args.min_topk_overlap),
            "max_abs_threshold": max_abs_limit,
            "max_rmse_threshold": args.max_rmse_threshold,
            "numerical_contract_declared": numerical_contract_declared,
        },
        "ck": {
            "vocab": int(ck["vocab_size"]),
            "topk_sample": _decode_topk_tokens(ck_logits, tokenizer, int(args.top_k)),
        },
        "llama": {
            "n_vocab": int(ll["meta"]["n_vocab"]),
            "token_count": int(ll["meta"]["token_count"]),
            "token_count_before": int(ll["meta"].get("token_count_before", len(token_ids_before))),
            "token_count_after": int(ll["meta"].get("token_count_after", len(token_ids_after))),
            "topk_count": int(len(ll["meta"].get("topk", []) or [])),
            "topk_sample": ll["meta"].get("topk", [])[: max(1, min(8, int(args.top_k)))],
        },
        "compare": cmp,
        "notes": [
            "Separate prefix files compare image-to-logit behavior with encoder producer evidence checked; this is not decoder-arithmetic parity."
            if prefix_provenance is not None else
            "Separate prefix files compare image-to-logit behavior; their producers are not verified by this report, and this is not decoder-arithmetic parity."
            if separate_prefixes else
            "This is decoder-only parity: identical token IDs and prefix into llama.cpp and the generated v8 runtime.",
            (
                "prefix_tokens=0 isolates text-decoder parity before the encoder->decoder bridge is introduced."
                if prefix_tokens == 0 else
                "A nonempty visual prefix was supplied to both decoders; this does not certify its encoder."
            ),
            "When a bridge report is provided, the parity tool replays the exact segmented multimodal prompt: text-before + image prefix + text-after.",
            "Separate prefix files require independent producer provenance before a numerical or vision certification verdict."
            if separate_prefixes else
            "That validates decoder first-token logits under the real multimodal bridge contract; encoder/preprocessing parity still must be checked separately.",
        ],
    }
    if dump_report is not None:
        report["dump_compare"] = dump_report

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if status == "pass" else 3 if status == "fail" else 4


if __name__ == "__main__":
    raise SystemExit(main())
