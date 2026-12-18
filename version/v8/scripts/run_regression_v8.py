#!/usr/bin/env python3
from __future__ import annotations

"""
Model-family regression runner for v8 inference bring-up.

This is the v8 promotion lane for text-family inference:
- family-specific runtime arguments live in version/v8/regression/families.json
- prompt/coherence expectations live in version/v8/regression/prompts.json

For now this focuses on the promoted inference surface:
- build/runtime
- smoke prompts
- coherence scoring
- runtime contract/artifact audit

Parity/debug escalation remains in the dedicated v8 tooling until the text lane
is stable enough to promote as the default regression path.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
V8_ROOT = ROOT / "version" / "v8"
REGRESSION_DIR = V8_ROOT / "regression"
CKS_RUN = V8_ROOT / "scripts" / "cks-v8-run"
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "ck-engine-v8"
LEGACY_CACHE_ROOT = Path.home() / ".cache" / "ck-engine-v7"

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"
BUDGET_LIMITED = "BUDGET_LIMITED"
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_MISSING = object()

# Marker emitted by ck_run_v8.py (DOWNLOAD_ERROR_MARKER) when a model or
# tokenizer download fails due to HuggingFace rate limiting (HTTP 429) or an
# HTML error page. These are environment/infrastructure failures, not code
# regressions, so they classify as environment_unavailable, not build_failure.
# Keep this string in sync with DOWNLOAD_ERROR_MARKER in
# version/v8/scripts/ck_run_v8.py.
ENVIRONMENT_FAILURE_MARKER = "CK_V8_DOWNLOAD_FAILED"
ENVIRONMENT_FAILURE_CLASS = "environment_unavailable"


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: str
    label: str
    prompt: str
    max_tokens: int
    heuristics: dict[str, Any]
    runtime_args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FamilySpec:
    family_id: str
    label: str
    model: str
    context_len: int
    runtime_args: list[str]
    smoke_prompts: list[str]
    response_contract: dict[str, Any]
    coherence_gate: bool
    runtime_expect: dict[str, Any]
    repeatability: dict[str, Any] = field(default_factory=dict)


def _cache_root() -> Path:
    env = os.environ.get("CK_CACHE_DIR")
    if env:
        base = Path(env).expanduser()
        if base.name == "train":
            return base.parent.parent
        if base.name == "models":
            return base.parent
        return base
    preferred = DEFAULT_CACHE_ROOT
    try:
        models_dir = preferred / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=models_dir, prefix=".ck_write_probe.") as probe:
            probe.write(b"ok")
        return preferred
    except OSError:
        return Path(tempfile.gettempdir()) / "ck-engine-v8"


def _cache_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    for root in (_cache_root(), DEFAULT_CACHE_ROOT, LEGACY_CACHE_ROOT):
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        roots.append(root)
    return roots


def _default_run_root() -> Path:
    return _cache_root() / "regression" / "runs"


def _default_report_root() -> Path:
    return _cache_root() / "regression" / "reports"


def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd or ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


def _run_stream(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    prefix: str = "",
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd or ROOT),
        text=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    captured: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        captured.append(line)
        if prefix:
            print(f"{prefix}{line}", end="", flush=True)
        else:
            print(line, end="", flush=True)
    rc = proc.wait()
    return subprocess.CompletedProcess(cmd, rc, "".join(captured), "")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_prompts(path: Path) -> dict[str, PromptSpec]:
    doc = _load_json(path)
    rows = doc.get("prompts")
    if not isinstance(rows, dict):
        raise ValueError(f"prompts manifest must contain a 'prompts' object: {path}")
    out: dict[str, PromptSpec] = {}
    for prompt_id, row in rows.items():
        if not isinstance(row, dict):
            raise ValueError(f"prompt entry must be an object: {prompt_id}")
        out[str(prompt_id)] = PromptSpec(
            prompt_id=str(prompt_id),
            label=str(row.get("label") or prompt_id),
            prompt=str(row.get("prompt") or ""),
            max_tokens=int(row.get("max_tokens") or 96),
            heuristics=dict(row.get("heuristics") or {}),
            runtime_args=[str(x) for x in row.get("runtime_args") or []],
        )
    return out


def load_families(path: Path, prompts: dict[str, PromptSpec]) -> list[FamilySpec]:
    doc = _load_json(path)
    rows = doc.get("families")
    if not isinstance(rows, list):
        raise ValueError(f"family manifest must contain a 'families' list: {path}")
    out: list[FamilySpec] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("family entry must be an object")
        if not bool(row.get("enabled", True)):
            continue
        family_id = str(row.get("id") or "").strip()
        if not family_id:
            raise ValueError("family entry missing id")
        if family_id in seen:
            raise ValueError(f"duplicate family id: {family_id}")
        seen.add(family_id)
        model_env = str(row.get("model_env") or "").strip()
        model = (
            os.environ.get(model_env, "").strip()
            if model_env
            else ""
        ) or str(row.get("model") or "").strip()
        if not model:
            raise ValueError(f"family {family_id} missing model")
        smoke_prompts = [str(x) for x in row.get("smoke_prompts") or []]
        for prompt_id in smoke_prompts:
            if prompt_id not in prompts:
                raise ValueError(f"family {family_id} references unknown smoke prompt: {prompt_id}")
        out.append(
            FamilySpec(
                family_id=family_id,
                label=str(row.get("label") or family_id),
                model=model,
                context_len=int(row.get("context_len") or 1024),
                runtime_args=[str(x) for x in row.get("runtime_args") or []],
                smoke_prompts=smoke_prompts,
                response_contract=dict(row.get("response_contract") or {}),
                coherence_gate=bool(row.get("coherence_gate", True)),
                runtime_expect=dict(row.get("runtime_expect") or {}),
                repeatability=dict(row.get("repeatability") or {}),
            )
        )
    return out


def _extract_assistant_output(stdout: str) -> str:
    text = ANSI_ESCAPE_RE.sub("", str(stdout or ""))
    pattern = re.compile(
        r"(?ms)(?:^|\n)(?:Assistant|Response):[^\S\n]*(.*?)(?=\n\s*(?:prompt eval:|decode:|sample:|total:)|\nYou:|\Z)"
    )
    matches = list(pattern.finditer(text))
    if matches:
        return matches[-1].group(1).strip()
    # Compiler and timing logs are never evidence of generated text.
    return ""


def _strip_think_blocks(text: str) -> str:
    out = re.sub(r"<think>\s*.*?\s*</think>\s*", "", text, flags=re.S | re.I)
    if not re.search(r"<think>", out, flags=re.I):
        out = re.sub(r"\A.*?</think>\s*", "", out, count=1, flags=re.S | re.I)
    return re.sub(r"<think>\s*.*\Z", "", out, flags=re.S | re.I)


def normalize_assistant_output(text: str, response_contract: dict[str, Any]) -> str:
    out = ANSI_ESCAPE_RE.sub("", str(text or ""))
    contract = dict(response_contract or {})
    if bool(contract.get("strip_think_blocks")):
        out = _strip_think_blocks(out)
    for marker in contract.get("stop_text_markers") or []:
        marker_text = str(marker or "")
        if not marker_text:
            continue
        hit = out.find(marker_text)
        if hit >= 0:
            out = out[:hit]
            break
    if bool(contract.get("strip_trailing_metrics", True)):
        out = re.sub(r"\n(?:prompt eval:|decode:|sample:|total:).*$", "", out, flags=re.S)
    if bool(contract.get("trim_whitespace", True)):
        out = out.strip()
    return out


def _resolve_gguf_path(model_spec: str) -> Path | None:
    text = str(model_spec or "").strip()
    if not text:
        return None
    if text.startswith("hf://"):
        payload = text[len("hf://") :]
        if "/" not in payload:
            return None
        repo = payload.rsplit("/", 1)[0]
        filename = payload.rsplit("/", 1)[1]
        repo_dir = repo.replace("/", "--")
        for root in _cache_roots():
            for cache_dir in (root / "models" / repo_dir, root / repo_dir):
                candidate = cache_dir / filename
                if candidate.exists():
                    return candidate
        return None
    candidate = Path(text).expanduser()
    return candidate if candidate.exists() else None


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_+#.-]+", text.lower())


def _collect_keyword_hits(text: str, expected_keywords: list[str]) -> list[str]:
    text_lower = text.lower()
    token_set = {
        token.strip(".,!?;:()[]{}\"'`")
        for token in _tokenize_words(text)
        if token.strip(".,!?;:()[]{}\"'`")
    }
    hits: list[str] = []
    for kw in expected_keywords:
        kw_norm = str(kw).lower()
        if not kw_norm:
            continue
        if re.fullmatch(r"[a-z0-9_+#.-]+", kw_norm):
            if kw_norm in token_set:
                hits.append(kw_norm)
        elif kw_norm in text_lower:
            hits.append(kw_norm)
    return hits


def coherence_metrics(text: str, heuristics: dict[str, Any]) -> dict[str, Any]:
    text = str(text or "")
    stripped = text.strip()
    words = _tokenize_words(text)
    chars = len(text)
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\t")
    printable_ratio = float(printable / chars) if chars else 0.0
    literal_replacement_escapes = len(re.findall(r"\\u[fF]{3}[dD]", text))
    replacement_chars = text.count("\ufffd") + literal_replacement_escapes

    ngram_counts: Counter[tuple[str, ...]] = Counter()
    if len(words) >= 4:
        ngram_counts.update(tuple(words[i : i + 4]) for i in range(len(words) - 3))
    repeated_4gram = max(ngram_counts.values(), default=0)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    duplicate_lines = max(0, len(lines) - len(set(lines)))
    line_count = len(lines)

    expected_keywords = [str(x).lower() for x in heuristics.get("expected_keywords") or []]
    keyword_hits = _collect_keyword_hits(text, expected_keywords)
    required_markers = [str(x) for x in heuristics.get("required_substrings_any_of") or []]
    required_marker_hits = [marker for marker in required_markers if marker and marker in text]

    score = 1.0
    if replacement_chars:
        score -= min(0.4, 0.15 * replacement_chars)
    if repeated_4gram > 1:
        score -= min(0.35, 0.10 * float(repeated_4gram - 1))
    if duplicate_lines:
        score -= min(0.2, 0.08 * float(duplicate_lines))
    score -= max(0.0, float(heuristics.get("min_printable_ratio", 0.0)) - printable_ratio)
    score = max(0.0, min(1.0, score))

    return {
        "text": text,
        "chars": chars,
        "words": len(words),
        "printable_ratio": printable_ratio,
        "replacement_chars": replacement_chars,
        "literal_replacement_escapes": literal_replacement_escapes,
        "repeated_4gram": repeated_4gram,
        "duplicate_lines": duplicate_lines,
        "line_count": line_count,
        "keyword_hits": keyword_hits,
        "required_marker_hits": required_marker_hits,
        "score": score,
        "preview": stripped[:200],
    }


def assess_coherence(text: str, heuristics: dict[str, Any]) -> dict[str, Any]:
    metrics = coherence_metrics(text, heuristics)
    reasons: list[str] = []

    min_chars = int(heuristics.get("min_chars") or 0)
    min_words = int(heuristics.get("min_words") or 0)
    max_chars = int(heuristics.get("max_chars") or 0)
    max_words = int(heuristics.get("max_words") or 0)
    max_lines = int(heuristics.get("max_lines") or 0)
    min_printable_ratio = float(heuristics.get("min_printable_ratio") or 0.0)
    max_replacement_chars = int(heuristics.get("max_replacement_chars") or 0)
    max_repeated_4gram = int(heuristics.get("max_repeated_4gram") or 999999)
    max_duplicate_lines = int(heuristics.get("max_duplicate_lines") or 999999)
    min_keyword_hits = int(heuristics.get("min_keyword_hits") or 0)
    min_required_marker_hits = int(heuristics.get("min_required_substrings_any_of_hits") or 0)

    if metrics["chars"] < min_chars:
        reasons.append(f"too_short:{metrics['chars']}<{min_chars}")
    if metrics["words"] < min_words:
        reasons.append(f"too_few_words:{metrics['words']}<{min_words}")
    if max_chars and metrics["chars"] > max_chars:
        reasons.append(f"too_many_chars:{metrics['chars']}>{max_chars}")
    if max_words and metrics["words"] > max_words:
        reasons.append(f"too_many_words:{metrics['words']}>{max_words}")
    if max_lines and metrics["line_count"] > max_lines:
        reasons.append(f"too_many_lines:{metrics['line_count']}>{max_lines}")
    if metrics["printable_ratio"] < min_printable_ratio:
        reasons.append(f"printable_ratio:{metrics['printable_ratio']:.3f}<{min_printable_ratio:.3f}")
    if metrics["replacement_chars"] > max_replacement_chars:
        reasons.append(f"replacement_chars:{metrics['replacement_chars']}>{max_replacement_chars}")
    if metrics["repeated_4gram"] > max_repeated_4gram:
        reasons.append(f"repeated_4gram:{metrics['repeated_4gram']}>{max_repeated_4gram}")
    if metrics["duplicate_lines"] > max_duplicate_lines:
        reasons.append(f"duplicate_lines:{metrics['duplicate_lines']}>{max_duplicate_lines}")
    if len(metrics["keyword_hits"]) < min_keyword_hits:
        reasons.append(f"keyword_hits:{len(metrics['keyword_hits'])}<{min_keyword_hits}")
    if len(metrics["required_marker_hits"]) < min_required_marker_hits:
        reasons.append(f"required_markers:{len(metrics['required_marker_hits'])}<{min_required_marker_hits}")

    return {
        "status": PASS if not reasons else FAIL,
        "metrics": metrics,
        "reasons": reasons,
    }


def _raw_output_issues(assistant_raw: str, heuristics: dict) -> list[str]:
    # Inspect all rendered text, including reasoning omitted from answer scoring.
    integrity_rules = {key: heuristics[key] for key in ("min_printable_ratio", "max_replacement_chars")
                       if key in heuristics}
    return assess_coherence(assistant_raw, integrity_rules)["reasons"] if assistant_raw else []


def assess_reasoning_turn(coherence: dict, assistant_raw: str, assistant: str, stdout: str,
                          contract: dict, heuristics: dict) -> None:
    """Annotate greeting coherence with completion, integrity and verbosity evidence."""
    stop = re.search(r"(?:^|\n)stop: ([^\r\n]+)\s*\Z", ANSI_ESCAPE_RE.sub("", stdout))
    reason = stop.group(1).strip() if stop else "missing stop reason"
    coherence["stop_reason"] = reason
    issues = _raw_output_issues(assistant_raw, heuristics)
    capped = reason in {"max_tokens reached", "context window reached"}
    markers = contract.get("stop_text_markers") or []
    if not capped and not re.fullmatch(r"eos token [0-9]+", reason) and reason not in {
        f"text marker {marker!r}" for marker in markers
    }:
        issues.append(f"unrecognized_stop:{reason}")
    if capped and not assistant_raw.strip():
        issues.append("missing_generated_text_at_budget_limit")
    if assistant:
        coherence["generated_output"] = "visible_reply"
    elif re.search(r"<think>\s*\S", assistant_raw, re.I):
        coherence["generated_output"] = "reasoning_only"
    else:
        coherence["generated_output"] = "no_visible_reply"
    coherence["output_integrity"] = {"status": FAIL if issues else PASS, "reasons": issues}
    coherence["numerical_parity"] = "NOT_TESTED"
    verbosity = [r for r in coherence["reasons"] if r.startswith(("too_many_chars:", "too_many_words:", "too_many_lines:"))]
    coherence["verbosity_notes"] = verbosity
    coherence["reasons"] = [r for r in coherence["reasons"] if r not in verbosity]
    coherence["status"] = FAIL if coherence["reasons"] else PASS
    if capped:
        coherence["status"] = BUDGET_LIMITED
        coherence["reasons"] = []


def _resolve_runtime_dir(run_dir: Path) -> Path:
    candidates = [
        run_dir / "multimodal_bridge" / "decoder",
        run_dir / ".ck_build_v8",
        run_dir / ".ck_build",
        run_dir / "ck_build",
        run_dir,
    ]
    for candidate in candidates:
        has_runtime_lib = (candidate / "libmodel.so").exists() or (candidate / "libdecoder_v8.so").exists()
        if has_runtime_lib and (candidate / "weights.bump").exists():
            return candidate
    return run_dir


def _resolve_artifact(run_dir: Path, runtime_dir: Path, name: str) -> Path | None:
    fallback_names = {
        "lowered_decode_call.json": ["lowered_decode_call.json", "call_decode.json"],
    }
    candidate_names = fallback_names.get(name, [name])
    for base in (run_dir, runtime_dir):
        for candidate_name in candidate_names:
            path = base / candidate_name
            if path.exists():
                return path
    return None


def _load_bridge_report(run_dir: Path) -> tuple[Path | None, dict[str, Any] | None]:
    report_path = run_dir / "multimodal_bridge" / "bridge_report.json"
    if not report_path.exists():
        return None, None
    try:
        return report_path, _load_json(report_path)
    except Exception:
        return report_path, None


def _lookup_path(doc: Any, dotted_path: str) -> Any:
    current = doc
    for part in str(dotted_path or "").split("."):
        if not part:
            continue
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


def run_prompt(
    family: FamilySpec,
    prompt: PromptSpec,
    run_dir: Path,
    *,
    force_rebuild: bool,
    cache_dir: Path,
) -> dict[str, Any]:
    cached_gguf = _resolve_gguf_path(family.model)
    model_arg = str(cached_gguf) if cached_gguf is not None else family.model
    cmd = [
        str(CKS_RUN),
        "run",
        model_arg,
        "--run",
        str(run_dir),
        "--context-len",
        str(family.context_len),
        "--prompt",
        prompt.prompt,
        "--max-tokens",
        str(prompt.max_tokens),
    ]
    if force_rebuild:
        cmd.extend(["--force-convert", "--force-compile"])
    cmd.extend(family.runtime_args)
    cmd.extend(prompt.runtime_args)
    print(f"[{family.family_id}] smoke prompt={prompt.prompt_id} run={run_dir}", flush=True)
    env = os.environ.copy()
    env["CK_CACHE_DIR"] = str(cache_dir)
    proc = _run_stream(cmd, prefix=f"[{family.family_id}] ", env=env)
    bridge_report_path, bridge_report = _load_bridge_report(run_dir)
    assistant_raw = _extract_assistant_output(proc.stdout)
    if isinstance(bridge_report, dict):
        bridge_text = str(bridge_report.get("generated_text") or bridge_report.get("generated_text_raw") or "").strip()
        if bridge_text:
            assistant_raw = bridge_text
    assistant = normalize_assistant_output(assistant_raw, family.response_contract)
    coherence = (
        assess_coherence(assistant, prompt.heuristics)
        if proc.returncode == 0
        else {"status": SKIP, "metrics": {}, "reasons": []}
    )
    if proc.returncode == 0 and family.response_contract.get("reasoning_budget_diagnostics"):
        assess_reasoning_turn(coherence, assistant_raw, assistant, proc.stdout, family.response_contract, prompt.heuristics)
    elif proc.returncode == 0:
        issues = _raw_output_issues(assistant_raw, prompt.heuristics)
        if not assistant.strip():
            issues.append("missing_visible_reply")
        # Only score repetition on the visible reply. Keyword and length rules
        # retain their family-specific promotion policy.
        issues.extend(reason for reason in coherence["reasons"]
                      if reason.startswith(("repeated_4gram:", "duplicate_lines:")))
        coherence["output_integrity"] = {"status": FAIL if issues else PASS, "reasons": issues}
        coherence["numerical_parity"] = "NOT_TESTED"
    return {
        "status": PASS if proc.returncode == 0 else FAIL,
        "command": cmd,
        "model_arg": model_arg,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "assistant_raw": assistant_raw,
        "assistant": assistant,
        "coherence": coherence,
        "bridge_report_path": None if bridge_report_path is None else str(bridge_report_path),
        "bridge_report": bridge_report,
    }


def run_repeatability(
    family: FamilySpec,
    prompt: PromptSpec,
    baseline: dict[str, Any],
    run_dir: Path,
    *,
    cache_dir: Path,
) -> dict[str, Any]:
    config = family.repeatability
    runs = max(1, int(config.get("runs") or 1))
    rows = [baseline]
    for _ in range(1, runs):
        rows.append(
            run_prompt(
                family,
                prompt,
                run_dir,
                force_rebuild=False,
                cache_dir=cache_dir,
            )
        )

    outputs = [str(row.get("assistant") or "") for row in rows]
    hashes = [hashlib.sha256(output.encode("utf-8")).hexdigest() for output in outputs]
    reasons: list[str] = []
    if any(row.get("status") != PASS for row in rows):
        reasons.append("repeat_command_failed")
    if any(row.get("coherence", {}).get("output_integrity", {}).get("status") == FAIL for row in rows):
        reasons.append("repeat_output_integrity_failed")
    if bool(config.get("require_nonempty", True)) and any(not output.strip() for output in outputs):
        reasons.append("empty_output")
    if len(set(hashes)) != 1:
        reasons.append("output_mismatch")
    return {
        "status": FAIL if reasons else PASS,
        "prompt_id": prompt.prompt_id,
        "runs": runs,
        "output_sha256": hashes,
        "reasons": reasons,
        "rows": rows[1:],
    }


def audit_runtime_contract(
    run_dir: Path,
    runtime_dir: Path,
    prompt_rows: list[dict[str, Any]],
    expectations: dict[str, Any],
    report_path: Path,
) -> dict[str, Any]:
    expect = dict(expectations or {})
    if not expect:
        return {"status": SKIP}

    reasons: list[str] = []
    details: dict[str, Any] = {}
    stdout = "\n".join(str(row.get("stdout") or "") for row in prompt_rows)

    required_stdout = [str(x) for x in expect.get("stdout_contains") or []]
    required_stdout_any = [str(x) for x in expect.get("stdout_contains_any_of") or []]
    forbidden_stdout = [str(x) for x in expect.get("stdout_not_contains") or []]
    for needle in required_stdout:
        if needle and needle not in stdout:
            reasons.append(f"stdout_missing:{needle}")
    if required_stdout_any and not any(needle and needle in stdout for needle in required_stdout_any):
        reasons.append(f"stdout_missing_any_of:{required_stdout_any!r}")
    for needle in forbidden_stdout:
        if needle and needle in stdout:
            reasons.append(f"stdout_forbidden:{needle}")

    config_checks = dict(expect.get("config") or {})
    manifest_checks = dict(expect.get("manifest") or {})
    lowered_checks = list(expect.get("lowered_ops") or [])

    config_path = _resolve_artifact(run_dir, runtime_dir, "config.json")
    manifest_path = _resolve_artifact(run_dir, runtime_dir, "weights_manifest.json")
    lowered_path = _resolve_artifact(run_dir, runtime_dir, "lowered_decode_call.json")

    if config_checks:
        if config_path is None:
            reasons.append("missing_artifact:config.json")
        else:
            config_doc = _load_json(config_path)
            details["config_path"] = str(config_path)
            for dotted_path, expected in config_checks.items():
                actual = _lookup_path(config_doc, str(dotted_path))
                if actual is _MISSING:
                    reasons.append(f"config_missing:{dotted_path}")
                elif actual != expected:
                    reasons.append(f"config_mismatch:{dotted_path}:{actual!r}!={expected!r}")

    if manifest_checks:
        if manifest_path is None:
            reasons.append("missing_artifact:weights_manifest.json")
        else:
            manifest_doc = _load_json(manifest_path)
            details["manifest_path"] = str(manifest_path)
            for dotted_path, expected in manifest_checks.items():
                actual = _lookup_path(manifest_doc, str(dotted_path))
                if actual is _MISSING:
                    reasons.append(f"manifest_missing:{dotted_path}")
                elif actual != expected:
                    reasons.append(f"manifest_mismatch:{dotted_path}:{actual!r}!={expected!r}")

    if lowered_checks:
        if lowered_path is None:
            reasons.append("missing_artifact:lowered_decode_call.json")
        else:
            lowered_doc = _load_json(lowered_path)
            operations = lowered_doc.get("operations")
            if not isinstance(operations, list):
                reasons.append("lowered_missing:operations")
            else:
                details["lowered_path"] = str(lowered_path)
                lowered_summary: list[dict[str, Any]] = []
                for row in lowered_checks:
                    if not isinstance(row, dict):
                        continue
                    op_name = str(row.get("op") or "").strip()
                    function_prefix = str(row.get("function_prefix") or "").strip()
                    min_matches = int(row.get("min_matches") or 1)
                    matches = [
                        str(op.get("function") or op.get("kernel") or "")
                        for op in operations
                        if str(op.get("op") or op.get("name") or "") == op_name
                    ]
                    lowered_summary.append({"op": op_name, "functions": sorted(set(matches))})
                    if len(matches) < min_matches:
                        reasons.append(f"lowered_missing_op:{op_name}:{len(matches)}<{min_matches}")
                        continue
                    if function_prefix:
                        bad = sorted({fn for fn in matches if not fn.startswith(function_prefix)})
                        if bad:
                            reasons.append(f"lowered_function_mismatch:{op_name}:{bad!r}")
                details["lowered_summary"] = lowered_summary

    result = {
        "status": PASS if not reasons else FAIL,
        "reasons": reasons,
        "expectations": expect,
        "stdout_contains": required_stdout,
        "stdout_contains_any_of": required_stdout_any,
        "stdout_not_contains": forbidden_stdout,
    }
    result.update(details)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _is_environment_failure(prompt_rows: list[dict[str, Any]]) -> bool:
    """True when a failed prompt run shows the v8 download-failure marker."""
    for row in prompt_rows:
        if row.get("status") == PASS:
            continue
        output = f"{row.get('stdout') or ''}\n{row.get('stderr') or ''}"
        if ENVIRONMENT_FAILURE_MARKER in output:
            return True
    return False


def classify_family_result(
    *,
    build_status: str,
    smoke_status: str,
    coherence_status: str,
    coherence_gate: bool,
    contract_result: dict[str, Any],
    failure_reason: str,
    environment_failure: bool = False,
) -> tuple[str, str]:
    if environment_failure and (build_status != PASS or smoke_status != PASS):
        return (
            ENVIRONMENT_FAILURE_CLASS,
            "model/tokenizer download failed: HuggingFace rate limit (HTTP 429) "
            "or error page received; environment issue, not a code regression",
        )
    if build_status != PASS:
        return "build_failure", failure_reason or "build/runtime command failed"
    if smoke_status != PASS:
        return "smoke_failure", failure_reason or "prompt execution failed"
    if contract_result.get("status") == FAIL:
        return "contract_failure", "runtime contract/artifact audit failed"
    if coherence_gate and coherence_status not in (PASS, BUDGET_LIMITED):
        return "coherence_failure", failure_reason or "generated text failed coherence heuristics"
    return "pass", ""


def aggregate_family_status(family_results: list[dict[str, Any]]) -> str:
    """Fail on real regressions; report incomplete infrastructure as SKIP."""
    statuses = {str(row.get("status") or FAIL) for row in family_results}
    if FAIL in statuses:
        return FAIL
    if SKIP in statuses:
        return SKIP
    return PASS


def _display_rows(rows: list[tuple[str, ...]]) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in rows)


def audit_inference_visualizer(runtime_dir: Path) -> dict[str, Any]:
    # Keep the HTML (which can contain private samples) out of uploaded reports.
    if not (runtime_dir / "model_v8.c").is_file():
        return {"status": SKIP, "reason": "no standard generated decoder"}
    with tempfile.TemporaryDirectory() as output:
        result = subprocess.run(
            [sys.executable, str(V8_ROOT / "scripts/check_ir_visualizer_v8.py"),
             "--inference", str(runtime_dir), "--output", output],
            capture_output=True, text=True, cwd=ROOT,
        )
        if result.returncode:
            return {"status": FAIL, "reason": result.stderr[-500:]}
        evidence = json.loads((Path(output) / "ir-evidence.json").read_text())
        return {"status": PASS, **evidence["inference"]}


def render_terminal_matrix(summary: dict[str, Any]) -> str:
    rows: list[tuple[str, ...]] = [("Family", "Build", "Smoke", "Coherence", "Contract", "IR visualizer", "Status/Class")]
    for family in summary.get("families", []):
        rows.append(
            (
                str(family.get("family_id", "")),
                str(family.get("build_status", SKIP)),
                str(family.get("smoke_status", SKIP)),
                str(family.get("coherence_status", SKIP)),
                str(family.get("contract_status", SKIP)),
                str(family.get("visualizer_status", SKIP)),
                f"{family.get('status', SKIP)}/{family.get('failure_class', 'pass')}",
            )
        )
    return _display_rows(rows)


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# v8 Regression Report",
        "",
        "Runtime smoke and contract checks only. Workflow capability and numerical parity are untested.",
        "",
        f"- mode: `{summary.get('mode')}`",
        f"- generated_at: `{summary.get('generated_at')}`",
        f"- overall: `{summary.get('status')}`",
        f"- failure_classes: `{summary.get('failure_classes')}`",
        "",
        "| Family | Build | Smoke | Coherence | Contract | IR visualizer | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for family in summary.get("families", []):
        lines.append(
            "| {family_id} | {build_status} | {smoke_status} | {coherence_status} | {contract_status} | {visualizer_status} | {status} |".format(
                **{"visualizer_status": SKIP, **family}
            )
        )
    for family in summary.get("families", []):
        lines.extend(
            [
                "",
                f"## {family['family_id']}",
                "",
                f"- model: `{family['model']}`",
                f"- run_dir: `{family['run_dir']}`",
                f"- status: `{family['status']}`",
                f"- failure_class: `{family.get('failure_class', 'pass')}`",
                f"- contract_status: `{family.get('contract_status', SKIP)}`",
            ]
        )
        if family.get("failure_reason"):
            lines.append(f"- failure_reason: `{family['failure_reason']}`")
        if family.get("failure_detail"):
            lines.append(f"- failure_detail: `{family['failure_detail']}`")
        for prompt_row in family.get("prompts", []):
            coherence = prompt_row.get("coherence") or {}
            metrics = coherence.get("metrics") or {}
            lines.append(
                f"- prompt `{prompt_row['prompt_id']}`: smoke=`{prompt_row['status']}` coherence=`{coherence.get('status', SKIP)}` score=`{float(metrics.get('score', 0.0)):.2f}`"
            )
    return "\n".join(lines) + "\n"


def run_family(
    family: FamilySpec,
    prompts: dict[str, PromptSpec],
    *,
    mode: str,
    run_root: Path,
    report_dir: Path,
    force_rebuild: bool,
    cache_dir: Path,
) -> dict[str, Any]:
    print(f"\n=== [{family.family_id}] {family.label} ===", flush=True)
    run_dir = run_root / family.family_id
    run_dir.mkdir(parents=True, exist_ok=True)
    family_report_dir = report_dir / family.family_id
    family_report_dir.mkdir(parents=True, exist_ok=True)

    prompt_rows: list[dict[str, Any]] = []
    build_status = PASS
    smoke_status = PASS
    coherence_status = PASS
    failure_reason = ""

    for idx, prompt_id in enumerate(family.smoke_prompts):
        prompt = prompts[prompt_id]
        row = run_prompt(
            family,
            prompt,
            run_dir,
            force_rebuild=bool(force_rebuild and idx == 0),
            cache_dir=cache_dir,
        )
        row["prompt_id"] = prompt_id
        prompt_rows.append(row)
        if row["status"] != PASS:
            if idx == 0:
                build_status = FAIL
            smoke_status = FAIL
            failure_reason = f"smoke_failed:{prompt_id}:rc={row['returncode']}"
            break
        integrity = row["coherence"].get("output_integrity", {})
        if integrity.get("status") == FAIL:
            smoke_status = FAIL
            failure_reason = f"output_integrity_failed:{prompt_id}:" + ",".join(integrity["reasons"])
            break
        if row["coherence"]["status"] == BUDGET_LIMITED:
            if coherence_status == PASS:
                coherence_status = BUDGET_LIMITED
        elif row["coherence"]["status"] != PASS:
            coherence_status = FAIL
            reasons = ",".join(row["coherence"].get("reasons") or [])
            if family.coherence_gate:
                failure_reason = f"coherence_failed:{prompt_id}:{reasons}"

    repeatability_result: dict[str, Any] = {"status": SKIP}
    repeat_prompt_id = str(family.repeatability.get("prompt") or "")
    if smoke_status == PASS and repeat_prompt_id:
        baseline = next(
            (row for row in prompt_rows if row.get("prompt_id") == repeat_prompt_id),
            None,
        )
        if baseline is None or repeat_prompt_id not in prompts:
            repeatability_result = {
                "status": FAIL,
                "prompt_id": repeat_prompt_id,
                "reasons": ["unknown_repeatability_prompt"],
            }
        else:
            repeatability_result = run_repeatability(
                family,
                prompts[repeat_prompt_id],
                baseline,
                run_dir,
                cache_dir=cache_dir,
            )
        if repeatability_result["status"] != PASS:
            smoke_status = FAIL
            failure_reason = (
                f"repeatability_failed:{repeat_prompt_id}:"
                + ",".join(repeatability_result.get("reasons") or [])
            )

    runtime_dir = _resolve_runtime_dir(run_dir)
    contract_result: dict[str, Any] = {"status": SKIP}
    if build_status == PASS and smoke_status == PASS:
        contract_result = audit_runtime_contract(
            run_dir,
            runtime_dir,
            prompt_rows,
            family.runtime_expect,
            family_report_dir / "contract_audit.json",
        )

    failure_class, failure_detail = classify_family_result(
        build_status=build_status,
        smoke_status=smoke_status,
        coherence_status=coherence_status,
        coherence_gate=family.coherence_gate,
        contract_result=contract_result,
        failure_reason=failure_reason,
        environment_failure=_is_environment_failure(prompt_rows),
    )
    overall = (
        PASS
        if failure_class == "pass"
        else SKIP
        if failure_class == ENVIRONMENT_FAILURE_CLASS
        else FAIL
    )

    visualizer = {"status": SKIP}
    if build_status == PASS and smoke_status == PASS:
        visualizer = audit_inference_visualizer(runtime_dir)
        if visualizer["status"] == FAIL and overall == PASS:
            overall, failure_class, failure_detail = FAIL, "visualizer", visualizer["reason"]

    family_result = {
        "visualizer_status": visualizer["status"],
        "visualizer": visualizer,
        "family_id": family.family_id,
        "label": family.label,
        "model": family.model,
        "run_dir": str(run_dir),
        "runtime_dir": str(runtime_dir),
        "mode": mode,
        "build_status": build_status,
        "smoke_status": smoke_status,
        "coherence_status": coherence_status,
        "contract_status": contract_result.get("status", SKIP),
        "failure_reason": failure_reason,
        "failure_class": failure_class,
        "failure_detail": failure_detail,
        "coherence_gate": family.coherence_gate,
        "prompts": prompt_rows,
        "contract_audit": contract_result,
        "repeatability": repeatability_result,
        "status": overall,
    }
    (family_report_dir / "family_summary.json").write_text(json.dumps(family_result, indent=2), encoding="utf-8")
    return family_result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run v8 model-family regression checks")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--family", action="append", default=[], help="Limit to one or more family ids")
    parser.add_argument("--families-manifest", type=Path, default=REGRESSION_DIR / "families.json")
    parser.add_argument("--prompts-manifest", type=Path, default=REGRESSION_DIR / "prompts.json")
    parser.add_argument("--run-root", type=Path, default=_default_run_root())
    parser.add_argument("--report-root", type=Path, default=_default_report_root())
    parser.add_argument("--force-rebuild", action="store_true", help="Force convert/compile on the first smoke prompt")
    args = parser.parse_args()

    prompts = load_prompts(args.prompts_manifest)
    families = load_families(args.families_manifest, prompts)
    selected = {str(x).strip() for x in args.family if str(x).strip()}
    if selected:
        families = [family for family in families if family.family_id in selected]
    if not families:
        raise SystemExit("no families selected")

    report_dir = args.report_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir.mkdir(parents=True, exist_ok=True)
    run_root = args.run_root
    run_root.mkdir(parents=True, exist_ok=True)
    cache_dir = _cache_root() / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)

    family_results = [
        run_family(
            family,
            prompts,
            mode=args.mode,
            run_root=run_root,
            report_dir=report_dir,
            force_rebuild=bool(args.force_rebuild),
            cache_dir=cache_dir,
        )
        for family in families
    ]

    status = aggregate_family_status(family_results)
    summary = {
        "scope": "runtime_smoke_and_contracts",
        "workflow_capability": "NOT_TESTED",
        "numerical_parity": "NOT_TESTED",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": args.mode,
        "status": status,
        "run_root": str(run_root),
        "report_dir": str(report_dir),
        "families": family_results,
        "failure_classes": dict(Counter(row.get("failure_class", "pass") for row in family_results)),
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (report_dir / "summary.md").write_text(render_markdown_report(summary), encoding="utf-8")

    print("=" * 72)
    print("C-Kernel-Engine v8 Regression (runtime smoke only, workflows and parity untested)")
    print("=" * 72)
    print(f"mode      : {args.mode}")
    print(f"run_root  : {run_root}")
    print(f"report_dir: {report_dir}")
    print("")
    print(render_terminal_matrix(summary))
    print("")
    print(f"overall   : {status}")
    print(f"summary   : {report_dir / 'summary.json'}")
    if status == SKIP:
        print("SKIP: v8 regression incomplete because model/tokenizer downloads were unavailable")

    return 0 if status in {PASS, SKIP} else 1


if __name__ == "__main__":
    raise SystemExit(main())
