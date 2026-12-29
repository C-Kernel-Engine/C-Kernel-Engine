"""Build and initialize generated training libraries. Preserve snapshot and IR filenames."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Sequence
SCRIPTS_DIR = Path(__file__).resolve().parent  # version/v8/scripts/
PROJECT_ROOT = SCRIPTS_DIR.parents[2]  # C-Kernel-Engine/
BUILD_DIR = PROJECT_ROOT / "build"
C_RESET = "\033[0m"
C_RED = "\033[38;5;203m"


def log_error(msg: str):
    """Print error message."""
    print(f"{C_RED}Error:{C_RESET} {msg}", file=sys.stderr)


def run_cmd(cmd: list, cwd: Path = None, capture: bool = False) -> subprocess.CompletedProcess:
    """Run command with error handling."""
    try:
        if capture:
            return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
        else:
            return subprocess.run(cmd, cwd=cwd, check=True)
    except subprocess.CalledProcessError as e:
        log_error(f"Command failed: {' '.join(cmd)}")
        if e.stderr:
            print(e.stderr, file=sys.stderr)
        raise


def _hash_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _write_json_if_changed(path: Path, payload: Any) -> bool:
    """Write JSON only when semantic content changed to avoid false stale mtimes."""
    encoded = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    try:
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if _canonical_json_bytes(existing) == _canonical_json_bytes(payload):
                return False
    except Exception:
        pass
    path.write_text(encoded, encoding="utf-8")
    return True


def _hash_sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_json_dict(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _manifest_entries_map(manifest: dict) -> dict[str, dict]:
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Invalid manifest: missing entries[]")
    out: dict[str, dict] = {}
    for e in entries:
        if isinstance(e, dict) and e.get("name"):
            out[str(e.get("name"))] = e
    return out


def _build_ck_runtime_init_payload(run_dir: Path, runtime_summary: dict) -> dict:
    """Build flattened fp32 weight payload for ck_train_init from run_dir bump+manifest."""
    manifest_path = run_dir / "weights_manifest.json"
    bump_path = run_dir / "weights.bump"
    if not manifest_path.exists() or not bump_path.exists():
        raise RuntimeError(f"Missing run_dir weights artifacts: {manifest_path} / {bump_path}")

    order = runtime_summary.get("init_weight_order") if isinstance(runtime_summary, dict) else None
    expected_numel = runtime_summary.get("init_weight_numel") if isinstance(runtime_summary, dict) else None
    if not isinstance(order, list) or not order:
        raise RuntimeError("generated_train_runtime_summary_v7.json missing init_weight_order")
    if not isinstance(expected_numel, list):
        expected_numel = [0] * len(order)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = _manifest_entries_map(manifest)
    bump_blob = bump_path.read_bytes()

    payload = bytearray()
    manifest_sizes: list[int] = []
    loaded: list[dict] = []

    for i, wname_raw in enumerate(order):
        wname = str(wname_raw)
        entry = entries.get(wname)
        if entry is None and ("tiny." + wname) in entries:
            entry = entries.get("tiny." + wname)
        if entry is None:
            raise RuntimeError(f"Runtime init weight not found in manifest: {wname}")

        dtype = str(entry.get("dtype", "")).lower()
        if dtype not in ("fp32", "f32"):
            raise RuntimeError(f"Runtime init only supports fp32 weights ({wname}: {dtype})")

        off = int(entry.get("offset", 0) or 0)
        size = int(entry.get("size", 0) or 0)
        if off < 0 or size <= 0 or (off + size) > len(bump_blob):
            raise RuntimeError(f"Invalid bump span for {wname}: off={off} size={size}")

        src_numel = size // 4
        exp = 0
        if i < len(expected_numel):
            try:
                exp = int(expected_numel[i] or 0)
            except Exception:
                exp = 0
        copy_numel = src_numel
        if exp > 0:
            copy_numel = min(src_numel, exp)

        payload.extend(bump_blob[off:off + copy_numel * 4])
        manifest_sizes.append(int(copy_numel))
        loaded.append({
            "weight": wname,
            "manifest_name": str(entry.get("name", wname)),
            "src_numel": int(src_numel),
            "copy_numel": int(copy_numel),
        })

    total_floats = len(payload) // 4
    if total_floats <= 0:
        float_buf = (ctypes.c_float * 1)(0.0)
    else:
        float_buf = (ctypes.c_float * total_floats).from_buffer_copy(payload)

    if manifest_sizes:
        sizes_buf = (ctypes.c_int * len(manifest_sizes))(*manifest_sizes)
    else:
        sizes_buf = (ctypes.c_int * 1)(0)

    return {
        "float_buffer": float_buf,
        "sizes_buffer": sizes_buf,
        "num_params": len(manifest_sizes),
        "total_floats": int(total_floats),
        "loaded": loaded,
    }


def _normalize_compile_define(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        text = f"{value:.9g}"
        return text if ("." in text or "e" in text.lower()) else text + ".0"
    return str(value)


def _resolve_training_provider_sources(summary: dict, registry: dict, lib_ck: Path) -> list[Path]:
    """Resolve declared providers not supplied by the packaged engine from maps."""
    symbols = subprocess.check_output(
        ["nm", "-D", "--defined-only", str(lib_ck)], text=True
    )
    available = {line.split()[-1].split("@", 1)[0]
                 for line in symbols.splitlines() if line.split()}
    providers = {item["id"]: item for item in registry["kernels"]}
    declarations = summary.get("declared_kernel_providers")
    if not isinstance(declarations, dict):
        raise ValueError("training codegen did not declare provider dependencies")
    # Standalone provider maps can list the engine's process-wide state owners.
    # Compiling them again into train.so splits strict parity and pool state
    # when a host already loaded the engine. Fresh processes then bind a
    # different copy on reload. Keep one owner for each exported singleton.
    state_owners = {
        (PROJECT_ROOT / "src/ckernel_strict.c").resolve(): "ck_set_strict_parity",
        (PROJECT_ROOT / "src/ck_threadpool.c").resolve(): "ck_threadpool_global",
    }
    sources = set()
    for kid, function in declarations.items():
        if function in available:
            continue
        paths = providers.get(kid, {}).get("impl", {}).get("sources", [])
        if not paths:
            raise ValueError(f"missing source contract for training provider {kid}: {function}")
        for name in paths:
            path = (PROJECT_ROOT / name).resolve()
            if not path.is_relative_to(PROJECT_ROOT.resolve()) or path.suffix != ".c" or not path.is_file():
                raise ValueError(f"invalid source contract for training provider {kid}: {name}")
            if state_owners.get(path) not in available:
                sources.add(path)
    return sorted(sources)


def _train_runtime_build_identity_payload(
    c_src: Path,
    lib_ck: Path,
    *,
    cc: str,
    cflags: Sequence[str],
    defines: dict[str, Any],
    relocatable: bool = False,
    extra_sources: Sequence[Path] = (),
    optimization: str = "-O3",
) -> dict[str, Any]:
    resolved_cc = shutil.which(cc)
    cc_version = subprocess.run(
        [cc, "--version"],
        cwd=str(PROJECT_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    codegen_script = SCRIPTS_DIR / "codegen_train_runtime_v8.py"
    identity_inputs = {
        "generated_source_sha256": _hash_sha256_file(c_src),
        "codegen_source_sha256": _hash_sha256_file(codegen_script),
        "kernel_library_sha256": _hash_sha256_file(lib_ck),
        "compiler": {
            "requested": cc,
            "resolved": str(Path(resolved_cc).resolve()) if resolved_cc else None,
            "version": cc_version.stdout.splitlines()[0] if cc_version.returncode == 0 and cc_version.stdout else None,
        },
        "compile_flags": ["-shared", "-fPIC", optimization, *[str(flag) for flag in cflags]],
        "defines": {str(key): _normalize_compile_define(value) for key, value in sorted(defines.items())},
        "include_dirs": [str(PROJECT_ROOT / "include"), str(PROJECT_ROOT)],
        "library_dirs": [str(lib_ck.parent)],
        "libraries": ["ckernel_engine", "m"],
        "rpath": "$ORIGIN" if relocatable else str(lib_ck.parent),
        "extra_source_sha256": {str(path): _hash_sha256_file(path) for path in extra_sources},
    }
    return {
        "schema": "cke.v7.train_runtime_build_identity.v1",
        "build_identity_sha256": _hash_sha256_bytes(_canonical_json_bytes(identity_inputs)),
        "inputs": identity_inputs,
    }


def _compile_train_runtime_with_identity(
    c_src: Path,
    output: Path,
    *,
    lib_ck: Path,
    cflags: Sequence[str],
    defines: dict[str, Any],
    identity_out: Optional[Path] = None,
    relocatable: bool = False,
    extra_sources: Sequence[Path] = (),
    optimization: str = "-O3",
    compiler: Optional[str] = None,
) -> dict[str, Any]:
    if type(relocatable) is not bool or optimization not in ("-O2", "-O3"):
        raise ValueError("invalid training runtime build policy")
    extra_sources = tuple(Path(path).resolve() for path in extra_sources)
    if any(path.suffix != ".c" or not path.is_file() for path in extra_sources):
        raise ValueError("training runtime extra sources must be existing C files")
    output = Path(output).resolve()
    lib_ck = Path(lib_ck).resolve()
    if relocatable:
        output.parent.mkdir(parents=True, exist_ok=True)
        bundled_engine = output.parent / "libckernel_engine.so"
        if bundled_engine != lib_ck:
            temporary = bundled_engine.with_name(bundled_engine.name + f".{os.getpid()}.tmp")
            try:
                shutil.copyfile(lib_ck, temporary)
                os.replace(temporary, bundled_engine)
            finally:
                temporary.unlink(missing_ok=True)
        lib_ck = bundled_engine
    cc = os.environ.get("CC") or compiler or "gcc"
    identity = _train_runtime_build_identity_payload(
        c_src,
        lib_ck,
        cc=cc,
        cflags=cflags,
        defines=defines, relocatable=relocatable,
        extra_sources=extra_sources, optimization=optimization,
    )
    digest = str(identity["build_identity_sha256"])
    cmd = [
        cc,
        "-shared",
        "-fPIC",
        optimization,
        *[str(flag) for flag in cflags],
        str(c_src),
        *[str(path) for path in extra_sources],
        "-o",
        str(output),
        "-I",
        str(PROJECT_ROOT / "include"),
        "-I",
        str(PROJECT_ROOT),
        "-L",
        str(lib_ck.parent),
        "-lckernel_engine",
        "-lm",
        *(["-Wl,--no-undefined"] if relocatable else []),
        "-Wl,-rpath,$ORIGIN" if relocatable else f"-Wl,-rpath,{lib_ck.parent}",
    ]
    for key, value in sorted(defines.items()):
        cmd.append(f"-D{key}={_normalize_compile_define(value)}")
    cmd.append(f'-DCK_TRAIN_BUILD_IDENTITY_SHA256="{digest}"')
    run_cmd(cmd, cwd=PROJECT_ROOT)
    identity["output_library"] = str(output.resolve())
    identity["output_library_sha256"] = _hash_sha256_file(output)
    identity["compile_command"] = cmd
    if identity_out is not None:
        _write_json_if_changed(identity_out, identity)
    return identity


def _ensure_train_runtime_artifacts(
    run_dir: Path,
    python_exec: str,
    strict: bool,
    runtime_defines: Optional[dict] = None,
    train_tokens: int = 1,
    bridge_lowering: str = "legacy",
    checkpoint_policy: str = "none",
    extra_cflags: Optional[Sequence[str]] = None,
) -> tuple[Path, Path]:
    """Ensure run_dir has IR1/IR2/layout/audits and compiled libtrain.so."""
    # This is the train-runtime artifact chain in one place:
    # manifest -> IR1 -> IR2 -> invariants -> layout -> layout audit -> codegen -> libtrain.so
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = run_dir / "weights_manifest.json"
    if not manifest.exists():
        raise RuntimeError(f"Missing run_dir manifest: {manifest} (run `tests/init_tiny_train_model_v8.py` first)")

    ir1 = run_dir / "ir1_train_forward.json"
    ir1_report = run_dir / "ir1_train_report.json"
    ir2 = run_dir / "ir2_train_backward.json"
    ir2_summary = run_dir / "ir2_train_summary.json"
    inv = run_dir / "ir_train_invariants.json"
    layout_train = run_dir / "layout_train.json"
    layout_audit = run_dir / "layout_train_audit.json"
    exec_plan = run_dir / "train_exec_plan.json"
    c_src = run_dir / "generated_train_runtime_v7.c"
    c_summary = run_dir / "generated_train_runtime_summary_v7.json"

    build_ir_script = SCRIPTS_DIR / "build_ir_train_v8.py"
    lower_ir_script = SCRIPTS_DIR / "lower_ir2_backward_v8.py"
    inv_script = SCRIPTS_DIR / "validate_ir_train_invariants_v8.py"
    layout_script = SCRIPTS_DIR / "generate_train_layout_v8.py"
    layout_audit_script = SCRIPTS_DIR / "validate_train_memory_layout_v8.py"
    exec_plan_script = SCRIPTS_DIR / "generate_train_exec_plan_v8.py"

    desired_tokens = max(1, int(train_tokens or 1))
    desired_bridge_lowering = str(bridge_lowering or "legacy").strip().lower()
    if desired_bridge_lowering not in {"legacy", "explicit"}:
        raise RuntimeError(f"Unsupported train bridge lowering: {desired_bridge_lowering}")
    desired_checkpoint_policy = str(checkpoint_policy or "none").strip().lower()
    if desired_checkpoint_policy not in {"none", "recompute_attn"}:
        raise RuntimeError(f"Unsupported train checkpoint policy: {desired_checkpoint_policy}")

    def _read_ir1_tokens(path: Path) -> Optional[int]:
        if not path.exists():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            tensors = doc.get("tensors") if isinstance(doc, dict) else None
            if isinstance(tensors, dict):
                for tid, meta in tensors.items():
                    if not isinstance(tid, str) or not tid.startswith("act.Sheader.dense_embedding_lookup"):
                        continue
                    if isinstance(meta, dict):
                        shape = meta.get("shape")
                        if isinstance(shape, list) and shape:
                            tok = int(shape[0])
                            if tok > 0:
                                return tok
            cfg = doc.get("config") if isinstance(doc, dict) else None
            if isinstance(cfg, dict):
                tok = cfg.get("train_tokens", cfg.get("tokens"))
                if tok is not None:
                    tok = int(tok)
                    if tok > 0:
                        return tok
        except Exception:
            return None
        return None

    def _read_ir1_bridge_lowering(path: Path) -> Optional[str]:
        if not path.exists():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            raw = str(doc.get("bridge_lowering", "") or "").strip().lower()
            return raw or None
        except Exception:
            return None

    def _read_ir2_checkpoint_policy(path: Path) -> Optional[str]:
        if not path.exists():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            raw = str(doc.get("checkpoint_policy", "") or "").strip().lower()
            return raw or None
        except Exception:
            return None

    # Each stage only regenerates when inputs are newer. This keeps CLI reruns fast
    # while still guaranteeing that libtrain is rebuilt after contract changes.
    existing_ir1_tokens = _read_ir1_tokens(ir1)
    existing_ir1_bridge_lowering = _read_ir1_bridge_lowering(ir1)
    needs_ir1 = (
        (not ir1.exists())
        or (manifest.exists() and manifest.stat().st_mtime > ir1.stat().st_mtime)
        or (build_ir_script.exists() and build_ir_script.stat().st_mtime > ir1.stat().st_mtime)
        or (existing_ir1_tokens is None or int(existing_ir1_tokens) != int(desired_tokens))
        or (existing_ir1_bridge_lowering != desired_bridge_lowering)
    )
    if needs_ir1:
        cmd = [
            python_exec,
            str(build_ir_script),
            "--manifest", str(manifest),
            "--output", str(ir1),
            "--report-out", str(ir1_report),
            "--tokens", str(desired_tokens),
            "--bridge-lowering", desired_bridge_lowering,
        ]
        if strict:
            cmd.append("--strict")
        run_cmd(cmd, cwd=PROJECT_ROOT)

    needs_ir2 = (
        (not ir2.exists())
        or strict
        or (ir1.exists() and ir1.stat().st_mtime > ir2.stat().st_mtime)
        or (lower_ir_script.exists() and lower_ir_script.stat().st_mtime > ir2.stat().st_mtime)
        or (_read_ir2_checkpoint_policy(ir2) != desired_checkpoint_policy)
    )
    if needs_ir2:
        cmd = [
            python_exec,
            str(lower_ir_script),
            "--ir1", str(ir1),
            "--output", str(ir2),
            "--summary-out", str(ir2_summary),
            "--checkpoint-policy", desired_checkpoint_policy,
        ]
        if strict:
            cmd.append("--strict")
        else:
            cmd.append("--allow-partial")
        run_cmd(cmd, cwd=PROJECT_ROOT)

    needs_inv = (
        (not inv.exists())
        or strict
        or (ir2.exists() and ir2.stat().st_mtime > inv.stat().st_mtime)
        or (inv_script.exists() and inv_script.stat().st_mtime > inv.stat().st_mtime)
    )
    if needs_inv:
        cmd = [
            python_exec,
            str(inv_script),
            "--ir1", str(ir1),
            "--ir2", str(ir2),
            "--output", str(inv),
        ]
        if strict:
            cmd.append("--strict-unresolved")
        else:
            cmd.append("--allow-partial")
        run_cmd(cmd, cwd=PROJECT_ROOT)

    needs_layout = (
        (not layout_train.exists())
        or (ir2.exists() and ir2.stat().st_mtime > layout_train.stat().st_mtime)
        or (manifest.exists() and manifest.stat().st_mtime > layout_train.stat().st_mtime)
        or (layout_script.exists() and layout_script.stat().st_mtime > layout_train.stat().st_mtime)
    )
    if needs_layout:
        cmd = [
            python_exec,
            str(layout_script),
            "--ir2", str(ir2),
            "--manifest", str(manifest),
            "--output", str(layout_train),
            "--align-bytes", "64",
        ]
        if strict:
            cmd.append("--strict")
        run_cmd(cmd, cwd=PROJECT_ROOT)

    needs_layout_audit = (
        (not layout_audit.exists())
        or strict
        or (layout_train.exists() and layout_train.stat().st_mtime > layout_audit.stat().st_mtime)
        or (ir2.exists() and ir2.stat().st_mtime > layout_audit.stat().st_mtime)
        or (layout_audit_script.exists() and layout_audit_script.stat().st_mtime > layout_audit.stat().st_mtime)
    )
    if needs_layout_audit:
        cmd = [
            python_exec,
            str(layout_audit_script),
            "--layout", str(layout_train),
            "--ir2", str(ir2),
            "--output", str(layout_audit),
        ]
        if strict:
            cmd.append("--strict")
        run_cmd(cmd, cwd=PROJECT_ROOT)

    needs_exec_plan = (
        (not exec_plan.exists())
        or (ir2.exists() and ir2.stat().st_mtime > exec_plan.stat().st_mtime)
        or (exec_plan_script.exists() and exec_plan_script.stat().st_mtime > exec_plan.stat().st_mtime)
    )
    if needs_exec_plan:
        cmd = [
            python_exec,
            str(exec_plan_script),
            "--ir2", str(ir2),
            "--output", str(exec_plan),
            "--mode", "deterministic",
        ]
        run_cmd(cmd, cwd=PROJECT_ROOT)

    codegen_script = SCRIPTS_DIR / "codegen_train_runtime_v8.py"
    regen_codegen = (
        (not c_src.exists())
        or (not c_summary.exists())
        or (ir2.exists() and ir2.stat().st_mtime > c_src.stat().st_mtime)
        or (exec_plan.exists() and exec_plan.stat().st_mtime > c_src.stat().st_mtime)
        or (codegen_script.exists() and codegen_script.stat().st_mtime > c_src.stat().st_mtime)
    )
    if regen_codegen:
        cmd = [
            python_exec,
            str(codegen_script),
            "--ir2", str(ir2),
            "--manifest", str(manifest),
            "--layout", str(layout_train),
            "--exec-plan", str(exec_plan),
            "--output", str(c_src),
            "--summary-out", str(c_summary),
        ]
        run_cmd(cmd, cwd=PROJECT_ROOT)

    lib_ck = BUILD_DIR / "libckernel_engine.so"
    if not lib_ck.exists():
        try:
            make_target = str(lib_ck.relative_to(PROJECT_ROOT))
        except ValueError:
            make_target = str(lib_ck)
        run_cmd(["make", "--no-print-directory", make_target], cwd=PROJECT_ROOT)

    libtrain_so = run_dir / "libtrain.so"
    build_identity_path = run_dir / "generated_train_build_identity_v7.json"
    defines = dict(runtime_defines or {})
    cflags = [str(f) for f in (extra_cflags or []) if str(f).strip()]
    cc = os.environ.get("CC") or "gcc"
    expected_build_identity = _train_runtime_build_identity_payload(
        c_src,
        lib_ck,
        cc=cc,
        cflags=cflags,
        defines=defines,
    )
    needs_compile = (not libtrain_so.exists()) or (c_src.stat().st_mtime > libtrain_so.stat().st_mtime)
    existing_build_identity = _load_json_dict(build_identity_path)
    if (
        not isinstance(existing_build_identity, dict)
        or existing_build_identity.get("build_identity_sha256")
        != expected_build_identity.get("build_identity_sha256")
    ):
        needs_compile = True
    if defines:
        needs_compile = True
    if cflags:
        needs_compile = True
    if needs_compile:
        _compile_train_runtime_with_identity(
            c_src,
            libtrain_so,
            lib_ck=lib_ck,
            cflags=cflags,
            defines=defines,
            identity_out=build_identity_path,
        )

    return c_src, libtrain_so
