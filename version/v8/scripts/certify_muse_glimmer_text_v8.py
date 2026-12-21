#!/usr/bin/env python3
"""Certify greedy Muse-Glimmer text trajectories against PyTorch eager BF16."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


CASES = {
    "c_code": "Write a complete C function that returns the larger of two integers.",
    "svg": "Create a standalone SVG of a red circle on a white background.",
    "cke_analysis": (
        "Analyze this C-Kernel-Engine v8 design: JSON circuits declare operations; "
        "kernel maps declare call ABIs and scratch contracts; build_ir_v8.py lowers "
        "the graph and the memory planner assigns arena offsets. Explain one strength "
        "and one risk."
    ),
}


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _execution_environment() -> dict:
    cpu_model = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    affinity = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "cpu_affinity": affinity,
        "thread_environment": {
            name: os.environ.get(name)
            for name in ("CK_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


def _native_tokenizer(directory: Path):
    from version.v8.scripts.true_bpe_v8 import ByteBPE

    blob = (directory / "tokenizer.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d":
        raise ValueError("unverified Muse tokenizer")
    return ByteBPE(json.loads(blob), digit_triples=True)


def _render_prompt(directory: Path, prompt: str, date_string: str) -> str:
    from datetime import datetime
    from server.chat_render import render_selected_template

    template = directory / "chat_template.jinja"
    if _sha256(template) != "cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678":
        raise ValueError("unverified Muse chat template")
    rendered = render_selected_template(
        template.read_text(encoding="utf-8"), [{"role": "user", "content": prompt}],
        renderer_tokens={"bos_token": "<|begin_of_text|>", "eos_token": "<|end_of_text|>"},
        render_time=datetime.strptime(date_string, "%Y-%m-%d"),
    )
    if not rendered or not rendered.endswith("<|start|>assistant"):
        raise ValueError("incomplete Muse generation prompt")
    return rendered


def _prompt_ids(tokenizer, directory, prompt, date_string):
    return tokenizer.encode(_render_prompt(directory, prompt, date_string)).ids


def _check_ids(actual, expected, name):
    if list(actual) != list(expected):
        raise ValueError(f"CKE prompt IDs disagree with reference for {name}")


def _delivery(tokenizer, ids):
    """Only publish a complete, addressed answer. Preserve framing during decoding."""
    from server.muse_atem_protocol import MuseSyntaxError, parse_muse_turn

    added = tokenizer.get_added_tokens_decoder()
    parts, controls = [], []
    start = 0
    for index, token in enumerate(ids):
        if token in added:
            parts.append(tokenizer.decode(ids[start:index]))
            marker = added[token].content
            parts.append(marker)
            controls.append([index, int(token)])
            start = index + 1
    result = {"control_ids": controls, "status": "incomplete", "answer": ""}
    if start != len(ids) or not parts or parts[-1] not in ("<|eot|>", "<|end_of_text|>"):
        return result
    raw = "".join(parts)
    if not raw.lstrip().startswith(("to=", "<|start|>assistant")):
        result["status"] = "unframed"
        return result
    try:
        turn = parse_muse_turn(raw)
    except MuseSyntaxError:
        result["status"] = "invalid"
        return result
    if turn.final_text:
        result.update(status="answered", answer=turn.final_text)
    elif turn.tool_calls:
        result["status"] = "tool_call"
    return result


def verify_prompts(directory, reference_dir):
    """Check archived inputs without loading model weights or decoding private output."""
    tokenizer = _native_tokenizer(directory)
    reference = json.loads((reference_dir / "reference.json").read_text())
    for case in _validate_reference_manifest(reference):
        name = case["name"]
        text = _render_prompt(directory, CASES[name], reference["date_string"])
        ids = tokenizer.encode(text).ids
        with np.load(reference_dir / f"{name}.npz", allow_pickle=False) as data:
            _check_ids(ids, data["prompt_ids"], name)
        print(json.dumps({"name": name, "prompt_bytes_sha256": hashlib.sha256(text.encode()).hexdigest(),
                          "prompt_tokens": len(ids), "exact_ids": True}))


def _resolved_symbol_library(lib: ctypes.CDLL, symbol: str) -> Path:
    function = getattr(lib, symbol)
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    dladdr.restype = ctypes.c_int
    info = _DlInfo()
    if (
        dladdr(ctypes.cast(function, ctypes.c_void_p), ctypes.byref(info)) == 0
        or not info.dli_fname
    ):
        raise RuntimeError(f"dladdr could not resolve runtime symbol {symbol}")
    return Path(os.fsdecode(info.dli_fname)).resolve()


def _verify_loaded_engine(lib: ctypes.CDLL, requested_engine: Path) -> Path:
    requested_engine = requested_engine.resolve()
    loaded_engine = _resolved_symbol_library(lib, "ck_set_num_threads")
    if loaded_engine != requested_engine:
        raise RuntimeError(
            "Muse certification resolved a different CK engine than requested: "
            f"requested={requested_engine} loaded={loaded_engine}"
        )
    return loaded_engine


def _pytorch_sleef_library() -> Path | None:
    try:
        import torch
    except ImportError:
        return None
    module_path = getattr(torch, "__file__", None)
    if not module_path:
        return None
    return Path(module_path).resolve().parent / "lib" / "libtorch_cpu.so"


def _configure_sleef_library(requested: Path | None) -> Path:
    value = requested or (
        Path(os.environ["CK_SLEEF_LIBRARY"])
        if os.environ.get("CK_SLEEF_LIBRARY")
        else _pytorch_sleef_library()
    )
    if value is None:
        raise RuntimeError(
            "Muse certification requires --sleef-library or CK_SLEEF_LIBRARY"
        )
    library = value.expanduser().resolve()
    if not library.is_file():
        raise FileNotFoundError(f"Muse SLEEF library does not exist: {library}")
    try:
        handle = ctypes.CDLL(str(library))
        getattr(handle, "Sleef_expf16_u10")
    except (OSError, AttributeError) as exc:
        raise RuntimeError(
            f"Muse SLEEF library lacks Sleef_expf16_u10: {library}"
        ) from exc
    os.environ["CK_SLEEF_LIBRARY"] = str(library)
    return library


def _validate_reference_manifest(reference: object) -> list[dict]:
    if not isinstance(reference, dict):
        raise ValueError("reference manifest must be a JSON object")
    if reference.get("schema") != "cke.v8.muse_glimmer_text_reference":
        raise ValueError("reference manifest has the wrong schema")
    max_tokens = reference.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError("reference max_tokens must be a positive integer")
    cases = reference.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("reference manifest must contain nonempty cases")
    if not all(isinstance(case, dict) for case in cases):
        raise ValueError("every reference case must be an object")
    names = [case.get("name") for case in cases]
    if not all(isinstance(name, str) and name for name in names):
        raise ValueError("every reference case must have a nonempty string name")
    if len(names) != len(set(names)):
        raise ValueError("reference case names must be unique")
    expected_names = set(CASES)
    actual_names = set(names)
    if actual_names != expected_names:
        raise ValueError(
            "reference cases do not match the certification suite: "
            f"missing={sorted(expected_names - actual_names)} "
            f"unexpected={sorted(actual_names - expected_names)}"
        )
    for case in cases:
        prompt_tokens = case.get("prompt_tokens")
        generated_tokens = case.get("generated_tokens")
        if (
            not isinstance(prompt_tokens, int)
            or isinstance(prompt_tokens, bool)
            or prompt_tokens <= 0
        ):
            raise ValueError(
                f"reference {case['name']} prompt_tokens must be positive"
            )
        if (
            not isinstance(generated_tokens, int)
            or isinstance(generated_tokens, bool)
            or generated_tokens <= 0
            or generated_tokens > max_tokens
        ):
            raise ValueError(
                f"reference {case['name']} generated_tokens must be within "
                f"1..{max_tokens}"
            )
        if not isinstance(case.get("output"), str):
            raise ValueError(f"reference {case['name']} output must be a string")
    return cases


def _validate_reference_arrays(
    case: dict, arrays: object, vocab: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    required = {"prompt_ids", "generated_ids", "logits"}
    files = set(getattr(arrays, "files", ()))
    if files != required:
        raise ValueError(
            f"reference {case['name']} arrays mismatch: "
            f"missing={sorted(required - files)} unexpected={sorted(files - required)}"
        )
    raw_prompt_ids = arrays["prompt_ids"]
    raw_expected_ids = arrays["generated_ids"]
    raw_expected_logits = arrays["logits"]
    if raw_prompt_ids.ndim != 1 or raw_prompt_ids.size == 0:
        raise ValueError(f"reference {case['name']} prompt_ids must be nonempty rank 1")
    if raw_expected_ids.ndim != 1 or raw_expected_ids.size == 0:
        raise ValueError(
            f"reference {case['name']} generated_ids must be nonempty rank 1"
        )
    if not np.issubdtype(raw_prompt_ids.dtype, np.integer) or not np.issubdtype(
        raw_expected_ids.dtype, np.integer
    ):
        raise ValueError(f"reference {case['name']} token IDs must be integers")
    if raw_expected_logits.ndim != 2:
        raise ValueError(f"reference {case['name']} logits must have rank 2")
    if raw_expected_logits.shape != (raw_expected_ids.size, vocab):
        raise ValueError(
            f"reference {case['name']} logits shape {raw_expected_logits.shape} "
            f"does not match trajectory/vocab {(raw_expected_ids.size, vocab)}"
        )
    if raw_expected_logits.dtype != np.float32:
        raise ValueError(f"reference {case['name']} logits must use float32 storage")
    if not np.isfinite(raw_expected_logits).all():
        raise ValueError(f"reference {case['name']} logits contain non-finite values")
    prompt_ids = raw_prompt_ids.astype(np.int32)
    expected_ids = raw_expected_ids.astype(np.int32)
    expected_logits = raw_expected_logits.astype(np.float32)
    if np.any(prompt_ids < 0) or np.any(prompt_ids >= vocab):
        raise ValueError(f"reference {case['name']} prompt IDs exceed the vocabulary")
    if np.any(expected_ids < 0) or np.any(expected_ids >= vocab):
        raise ValueError(f"reference {case['name']} generated IDs exceed the vocabulary")
    if case.get("prompt_tokens") != prompt_ids.size:
        raise ValueError(f"reference {case['name']} prompt token count is inconsistent")
    if case.get("generated_tokens") != expected_ids.size:
        raise ValueError(f"reference {case['name']} generated token count is inconsistent")
    return prompt_ids, expected_ids, expected_logits


def _case_passes(free: dict, forced: dict, expected_steps: int) -> bool:
    return bool(
        expected_steps > 0
        and forced.get("first_logit_divergence") is None
        and forced.get("finite_logit_rows") == expected_steps
        and free.get("first_token_divergence") is None
        and free.get("finite_logit_rows") == expected_steps
    )


def create_reference(
    model_dir: Path,
    output_dir: Path,
    max_tokens: int,
    date_string: str,
) -> None:
    import torch
    from transformers import MuseGlimmerForConditionalGeneration

    overall_started = time.perf_counter_ns()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter_ns()
    tokenizer = _native_tokenizer(model_dir)
    tokenizer_load_ms = (time.perf_counter_ns() - started) / 1.0e6
    started = time.perf_counter_ns()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model_load_ms = (time.perf_counter_ns() - started) / 1.0e6
    model.eval()
    raw_eos = model.generation_config.eos_token_id
    eos_ids = {
        int(value) for value in (raw_eos if isinstance(raw_eos, list) else [raw_eos])
        if value is not None
    }
    manifest = {
        "schema": "cke.v8.muse_glimmer_text_reference",
        "model_dir": str(model_dir.resolve()),
        "dtype": "bfloat16",
        "attention_backend": "eager",
        "date_string": date_string,
        "max_tokens": max_tokens,
        "execution_environment": _execution_environment(),
        "timing": {
            "tokenizer_load_ms": tokenizer_load_ms,
            "model_load_ms": model_load_ms,
        },
        "provenance": {
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "config_sha256": _sha256(model_dir / "config.json"),
            "weight_index_sha256": _sha256(
                model_dir / "model.safetensors.index.json"
            ),
            "tokenizer_sha256": _sha256(model_dir / "tokenizer.json"),
            "chat_template_sha256": _sha256(model_dir / "chat_template.jinja"),
        },
        "cases": [],
    }
    with torch.inference_mode():
        for name, prompt in CASES.items():
            case_started = time.perf_counter_ns()
            prompt_ids = _prompt_ids(tokenizer, model_dir, prompt, date_string)
            started = time.perf_counter_ns()
            result = model(
                input_ids=torch.tensor([prompt_ids], dtype=torch.long),
                use_cache=True,
                logits_to_keep=1,
            )
            prefill_ms = (time.perf_counter_ns() - started) / 1.0e6
            cache = result.past_key_values
            generated: list[int] = []
            logits_rows: list[np.ndarray] = []
            logits_ms = 0.0
            decode_ms = 0.0
            decode_calls = 0
            for step in range(max_tokens):
                started = time.perf_counter_ns()
                logits = result.logits[0, -1].float().cpu().numpy()
                logits_ms += (time.perf_counter_ns() - started) / 1.0e6
                logits_rows.append(logits)
                token = int(logits.argmax())
                generated.append(token)
                if token in eos_ids or step + 1 >= max_tokens:
                    break
                started = time.perf_counter_ns()
                result = model(
                    input_ids=torch.tensor([[token]], dtype=torch.long),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                decode_ms += (time.perf_counter_ns() - started) / 1.0e6
                decode_calls += 1
                cache = result.past_key_values
            np.savez(
                output_dir / f"{name}.npz",
                prompt_ids=np.asarray(prompt_ids, dtype=np.int32),
                generated_ids=np.asarray(generated, dtype=np.int32),
                logits=np.stack(logits_rows),
            )
            delivery = _delivery(tokenizer, generated)
            manifest["cases"].append(
                {
                    "name": name,
                    "prompt": prompt,
                    "prompt_tokens": len(prompt_ids),
                    "generated_tokens": len(generated),
                    "output": delivery["answer"],
                    "delivery": delivery,
                    "timing": {
                        "prefill_ms": prefill_ms,
                        "prefill_tokens_per_second": (
                            1000.0 * len(prompt_ids) / prefill_ms
                            if prefill_ms > 0.0
                            else None
                        ),
                        "logits_copy_ms": logits_ms,
                        "decode_ms": decode_ms,
                        "decode_calls": decode_calls,
                        "decode_tokens_per_second": (
                            1000.0 * decode_calls / decode_ms
                            if decode_ms > 0.0
                            else None
                        ),
                        "wall_ms": (
                            time.perf_counter_ns() - case_started
                        ) / 1.0e6,
                    },
                }
            )
    reference_prefill_ms = sum(
        float(case["timing"]["prefill_ms"]) for case in manifest["cases"]
    )
    reference_decode_ms = sum(
        float(case["timing"]["decode_ms"]) for case in manifest["cases"]
    )
    reference_prompt_tokens = sum(
        int(case["prompt_tokens"]) for case in manifest["cases"]
    )
    reference_decode_calls = sum(
        int(case["timing"]["decode_calls"]) for case in manifest["cases"]
    )
    manifest["timing"]["generation"] = {
        "cases": len(manifest["cases"]),
        "prompt_tokens": reference_prompt_tokens,
        "prefill_ms": reference_prefill_ms,
        "prefill_tokens_per_second": (
            1000.0 * reference_prompt_tokens / reference_prefill_ms
            if reference_prefill_ms > 0.0
            else None
        ),
        "decode_calls": reference_decode_calls,
        "decode_ms": reference_decode_ms,
        "decode_tokens_per_second": (
            1000.0 * reference_decode_calls / reference_decode_ms
            if reference_decode_ms > 0.0
            else None
        ),
    }
    manifest["timing"]["total_wall_ms"] = (
        time.perf_counter_ns() - overall_started
    ) / 1.0e6
    (output_dir / "reference.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def compare_cke(
    runtime_dir: Path,
    reference_dir: Path,
    report_path: Path,
    sleef_library: Path | None = None,
) -> int:
    overall_started = time.perf_counter_ns()
    scripts_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(scripts_dir))
    from compare_ck_prefill_decode_logits_v8 import _extract_logits, _init_model

    report = {
        "schema": "cke.v8.muse_glimmer_text_parity",
        "runtime_dir": str(runtime_dir.resolve()),
        "reference_dir": str(reference_dir.resolve()),
        "comparison": {
            "numeric": "forced-reference-token history",
            "trajectory": "free-running greedy history",
            "exactness": "float32 IEEE-754 bit-pattern equality",
        },
        "execution_environment": _execution_environment(),
        "provenance": {
            "libmodel_sha256": _sha256(runtime_dir / "libmodel.so"),
            "engine_sha256": _sha256(runtime_dir / "libckernel_engine.so"),
            "generated_c_sha256": _sha256(runtime_dir / "model_v8.c"),
            "runtime_bundle_sha256": _sha256(runtime_dir / ".ck_runtime_bundle.json"),
            "reference_manifest_sha256": _sha256(reference_dir / "reference.json"),
            "runner_checkout_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=scripts_dir, text=True
            ).strip(),
            "runner_checkout_dirty": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=scripts_dir, text=True
                ).strip()
            ),
        },
        "timing": {},
        "cases": [],
        "status": "error",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)

    def publish() -> None:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    publish()
    lib = None
    tokenizer = None
    vocab = 0

    def prefill(prompt_ids: np.ndarray, name: str) -> dict[str, float]:
        assert lib is not None
        started = time.perf_counter_ns()
        lib.ck_model_kv_cache_reset()
        reset_ms = (time.perf_counter_ns() - started) / 1.0e6
        token_array = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids.tolist())
        started = time.perf_counter_ns()
        if lib.ck_model_embed_tokens(token_array, len(prompt_ids)) != 0:
            raise RuntimeError(f"CK prefill embedding failed for {name}")
        embed_ms = (time.perf_counter_ns() - started) / 1.0e6
        started = time.perf_counter_ns()
        if lib.ck_model_forward(None) != 0:
            raise RuntimeError(f"CK prefill failed for {name}")
        forward_ms = (time.perf_counter_ns() - started) / 1.0e6
        return {
            "reset_ms": reset_ms,
            "embed_ms": embed_ms,
            "forward_ms": forward_ms,
            "total_ms": reset_ms + embed_ms + forward_ms,
        }

    def run_path(
        prompt_ids: np.ndarray,
        expected_ids: np.ndarray,
        expected_logits: np.ndarray,
        name: str,
        forced: bool,
    ) -> dict:
        assert lib is not None and tokenizer is not None
        path_started = time.perf_counter_ns()
        prefill_timing = prefill(prompt_ids, name)
        logits_ms = 0.0
        decode_ms = 0.0
        actual_ids: list[int] = []
        first_logit_divergence = None
        first_token_divergence = None
        exact_rows = 0
        maximum_error = 0.0
        finite_rows = 0
        first_nonfinite_step = None
        for step, expected_token in enumerate(expected_ids):
            started = time.perf_counter_ns()
            actual_logits, _, _ = _extract_logits(
                lib, vocab, len(prompt_ids) if step == 0 else 1
            )
            logits_ms += (time.perf_counter_ns() - started) / 1.0e6
            expected_row = expected_logits[step]
            finite = bool(np.isfinite(actual_logits).all())
            finite_rows += int(finite)
            if not finite and first_nonfinite_step is None:
                first_nonfinite_step = step
            bits_equal = bool(
                np.array_equal(
                    actual_logits.view(np.uint32), expected_row.view(np.uint32)
                )
            )
            exact_rows += int(bits_equal)
            delta = np.abs(actual_logits - expected_row)
            row_error = float(delta.max()) if finite else float("inf")
            maximum_error = max(maximum_error, row_error)
            actual_token = int(actual_logits.argmax())
            actual_ids.append(actual_token)
            if first_logit_divergence is None and not bits_equal:
                first_logit_divergence = {
                    "step": step,
                    "finite": finite,
                    "max_abs_error": row_error,
                }
            if first_token_divergence is None and actual_token != int(expected_token):
                first_token_divergence = {
                    "step": step,
                    "expected_token": int(expected_token),
                    "actual_token": actual_token,
                }
            if step + 1 < len(expected_ids):
                next_token = int(expected_token) if forced else actual_token
                started = time.perf_counter_ns()
                if lib.ck_model_decode(ctypes.c_int32(next_token), None) != 0:
                    raise RuntimeError(f"CK decode failed for {name} at step {step}")
                decode_ms += (time.perf_counter_ns() - started) / 1.0e6
        decode_calls = max(0, len(expected_ids) - 1)
        wall_ms = (time.perf_counter_ns() - path_started) / 1.0e6
        return {
            "delivery": _delivery(tokenizer, actual_ids) if not forced else None,
            "bit_exact_logit_rows": exact_rows,
            "finite_logit_rows": finite_rows,
            "first_nonfinite_step": first_nonfinite_step,
            "max_abs_error": maximum_error,
            "first_logit_divergence": first_logit_divergence,
            "first_token_divergence": first_token_divergence,
            "timing": {
                "prefill": prefill_timing,
                "prefill_tokens_per_second": (
                    1000.0 * len(prompt_ids) / prefill_timing["total_ms"]
                    if prefill_timing["total_ms"] > 0.0
                    else None
                ),
                "logits_copy_ms": logits_ms,
                "decode_ms": decode_ms,
                "decode_calls": decode_calls,
                "decode_tokens_per_second": (
                    1000.0 * decode_calls / decode_ms
                    if decode_ms > 0.0
                    else None
                ),
                "wall_ms": wall_ms,
            },
        }

    passed = False
    try:
        reference = json.loads((reference_dir / "reference.json").read_text())
        cases = _validate_reference_manifest(reference)
        configured_sleef = _configure_sleef_library(sleef_library)
        report["provenance"]["sleef_library_path"] = str(configured_sleef)
        report["provenance"]["sleef_library_sha256"] = _sha256(configured_sleef)
        engine_path = (runtime_dir / "libckernel_engine.so").resolve()
        model_path = (runtime_dir / "libmodel.so").resolve()
        if not engine_path.is_file() or not model_path.is_file():
            raise FileNotFoundError(
                f"runtime requires {engine_path} and {model_path}"
            )
        ctypes.CDLL(str(engine_path), mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(str(model_path), mode=ctypes.RTLD_GLOBAL)
        loaded_engine = _verify_loaded_engine(lib, engine_path)
        report["provenance"]["loaded_engine_path"] = str(loaded_engine)
        report["provenance"]["loaded_engine_sha256"] = _sha256(loaded_engine)
        report["status"] = "running"
        publish()
        tokenizer = _native_tokenizer(runtime_dir)
        started = time.perf_counter_ns()
        _init_model(lib, runtime_dir)
        report["timing"]["model_init_ms"] = (
            time.perf_counter_ns() - started
        ) / 1.0e6
        lib.ck_model_get_vocab_size.argtypes = []
        lib.ck_model_get_vocab_size.restype = ctypes.c_int
        vocab = int(lib.ck_model_get_vocab_size())
        if vocab <= 0:
            raise RuntimeError(f"runtime reported invalid vocabulary size {vocab}")
        lib.ck_model_kv_cache_reset.argtypes = []
        lib.ck_model_kv_cache_reset.restype = None
        lib.ck_model_embed_tokens.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
        ]
        lib.ck_model_embed_tokens.restype = ctypes.c_int
        lib.ck_model_forward.argtypes = [ctypes.POINTER(ctypes.c_float)]
        lib.ck_model_forward.restype = ctypes.c_int
        lib.ck_model_decode.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ck_model_decode.restype = ctypes.c_int
        lib.ck_model_free.argtypes = []
        lib.ck_model_free.restype = None

        passed = True
        for case in cases:
            result = {"name": case["name"], "status": "error"}
            report["cases"].append(result)
            try:
                with np.load(
                    reference_dir / f"{case['name']}.npz", allow_pickle=False
                ) as arrays:
                    prompt_ids, expected_ids, expected_logits = (
                        _validate_reference_arrays(case, arrays, vocab)
                    )
                _check_ids(_prompt_ids(tokenizer, runtime_dir, CASES[case["name"]],
                                       reference["date_string"]), prompt_ids, case["name"])
                free = run_path(prompt_ids, expected_ids, expected_logits, case["name"], False)
                forced = run_path(prompt_ids, expected_ids, expected_logits, case["name"], True)
                forced["execution_reused"] = False
                case_passed = _case_passes(free, forced, len(expected_ids))
                result.update(
                    {
                        "status": "pass" if case_passed else "fail",
                        "prompt_tokens": len(prompt_ids),
                        "generated_tokens": len(expected_ids),
                        "reference_delivery": _delivery(tokenizer, expected_ids.tolist()),
                        "forced_reference_history": forced,
                        "free_running_history": free,
                    }
                )
                passed = passed and case_passed
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
                passed = False
            report["status"] = "running" if passed else "fail"
            publish()
        passed = passed and len(report["cases"]) == len(cases) and all(
            case.get("status") == "pass" for case in report["cases"]
        )
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        passed = False
    finally:
        if lib is not None and hasattr(lib, "ck_model_free"):
            try:
                lib.ck_model_free()
            except Exception as exc:
                report["cleanup_error"] = f"{type(exc).__name__}: {exc}"
                passed = False
    measured = [
        case["free_running_history"]
        for case in report["cases"]
        if case.get("status") == "pass"
        and isinstance(case.get("free_running_history", {}).get("timing"), dict)
    ]
    if measured:
        prompt_tokens = sum(
            int(case.get("prompt_tokens", 0))
            for case in report["cases"]
            if case.get("status") == "pass"
        )
        prefill_ms = sum(
            float(path["timing"]["prefill"]["total_ms"]) for path in measured
        )
        decode_calls = sum(
            int(path["timing"]["decode_calls"]) for path in measured
        )
        decode_ms = sum(float(path["timing"]["decode_ms"]) for path in measured)
        report["timing"]["free_running"] = {
            "cases": len(measured),
            "prompt_tokens": prompt_tokens,
            "prefill_ms": prefill_ms,
            "prefill_tokens_per_second": (
                1000.0 * prompt_tokens / prefill_ms if prefill_ms > 0.0 else None
            ),
            "decode_calls": decode_calls,
            "decode_ms": decode_ms,
            "decode_tokens_per_second": (
                1000.0 * decode_calls / decode_ms if decode_ms > 0.0 else None
            ),
        }
    report["timing"]["total_wall_ms"] = (
        time.perf_counter_ns() - overall_started
    ) / 1.0e6
    report["status"] = "pass" if passed else "fail"
    publish()
    print(json.dumps(report, indent=2))
    return 0 if passed else 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    reference = subparsers.add_parser("reference")
    reference.add_argument("--model-dir", required=True, type=Path)
    reference.add_argument("--output-dir", required=True, type=Path)
    reference.add_argument("--max-tokens", type=int, default=128)
    reference.add_argument("--date-string", default="2026-09-09")
    compare = subparsers.add_parser("compare")
    compare.add_argument("--runtime-dir", required=True, type=Path)
    compare.add_argument("--reference-dir", required=True, type=Path)
    compare.add_argument("--report", required=True, type=Path)
    compare.add_argument(
        "--sleef-library",
        type=Path,
        help="Shared library exporting Sleef_expf16_u10 (for example PyTorch libtorch_cpu.so)",
    )
    prompts = subparsers.add_parser("prompts")
    prompts.add_argument("--model-dir", required=True, type=Path)
    prompts.add_argument("--reference-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prompts":
        verify_prompts(args.model_dir, args.reference_dir)
        return 0
    if args.command == "reference":
        create_reference(args.model_dir, args.output_dir, args.max_tokens, args.date_string)
        return 0
    return compare_cke(
        args.runtime_dir, args.reference_dir, args.report, args.sleef_library
    )


if __name__ == "__main__":
    raise SystemExit(main())
