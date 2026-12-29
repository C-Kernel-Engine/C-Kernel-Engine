"""Require measured native-vs-external evidence for new production dependency signals."""
import argparse
import ast
from datetime import date, timedelta
from functools import lru_cache
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import tokenize

PACKS = "version/v8/reports/external-runtime/"
SYSTEM_LINKS = {"c", "m", "dl", "rt", "pthread"}
PREFLIGHT_CATALOG = "server/serving_bundle.py"
# Provider-to-symbol ownership verified by the v8 runtime dependency sweep.
AUDITED_PREFLIGHT = {
    "attention_cross_sgemm_checked_f32": ("blas_cblas_sgemm", "cblas_sgemm"),
    "attention_cross_sgemm_pool_checked_f32": ("blas_cblas_sgemm", "cblas_sgemm"),
    "linear_rows_sgemm_checked_f32": ("blas_cblas_sgemm", "cblas_sgemm"),
    "gelu_rows_vector_erf_checked_f32": ("blas_vs_erf", "vsErf"),
    "gelu_rows_vector_erf_pool_checked_f32": ("blas_vs_erf", "vsErf"),
    "linear_rows_bf16_blas_checked": ("blas_dgemm", "dgemm_"),
    "linear_rows_bf16_cblas_checked": ("blas_bf16_cblas", "cblas_gemm_bf16bf16f32"),
    "routed_geglu_bf16_cblas_checked": ("blas_bf16_cblas", "cblas_gemm_bf16bf16f32"),
}
SIGNALS = {
    "link": re.compile(r"(?<![\w-])-l([A-Za-z_][\w.+-]*)"),
    "loader": re.compile(r'\b(dlopen|LoadLibrary[AW]?|ctypes\.CDLL|C\.CDLL)\s*\(\s*([^,)\n]+)'),
    "symbol": re.compile(r'\b(?:dlsym|GetProcAddress)\s*\(\s*[^,]+,\s*([^,)\n]+)'),
    "backend": re.compile(r"\b(CK_(?:BLAS|MKL|ONEDNN|DNNL|SLEEF)_LIBRARY|(?:dnnl|cblas|mkl|openblas|Sleef)_\w+|[ds]gemm_)\b"),
    "cmake": re.compile(r"\bfind_package\s*\(\s*([\w.+-]+)", re.I),
}
FIELDS = ("dependency", "scope", "native_provider", "external_provider", "hardware",
          "workload", "controls", "reproduce", "hotspot", "bottleneck", "native_trials",
          "remaining_headroom", "parity", "deployment_cost", "fallback")


def in_scope(path):
    if path.startswith("server/tests/"):
        return False
    p = PurePosixPath(path)
    first_party = path.startswith(("src/", "include/", "server/", "version/v8/", "scripts/"))
    build = p.name in {"Makefile", "CMakeLists.txt"} or p.suffix in {".cmake", ".mk"}
    return ((build and (first_party or len(p.parts) == 1)) or
            (path.startswith("version/v8/kernel_maps/") and p.suffix == ".json" and not p.name.startswith("KERNEL_")) or
            (path.startswith("version/v8/circuits/") and p.suffix == ".json") or
            (path.startswith(("src/", "include/", "server/", "version/v8/"))
             and p.suffix in {".c", ".cpp", ".h", ".cc", ".py"}))


def signals(path, body, external_providers=frozenset(), *, candidate=False):
    if not body or (not candidate and not in_scope(path)):
        return set()
    if path.startswith("version/v8/kernel_maps/") and path.endswith(".json"):
        if PurePosixPath(path).name.startswith("KERNEL_"):
            return set()
        doc = json.loads(body)
        if not isinstance(doc, dict):
            return set()
        deps = doc.get("runtime_dependencies", [])
        if not isinstance(deps, list):
            raise ValueError(f"{path}: runtime_dependencies must be an array")
        deps = deps.copy()
        external = doc.get("constraints", {}).get("external_runtime")
        if external:
            deps.extend(external if isinstance(external, list) else [external])
        return {"map:" + str(d) for d in deps}
    # Builders and circuit declarations can select an existing external implementation
    # without introducing a loader or link flag in that file.
    identifiers = re.findall(r"""["']([A-Za-z_]\w*)["']""", body)
    found = {"provider:" + name for name in external_providers.intersection(identifiers)}
    link_sources = [body]
    if path.endswith(".py"):
        # Python code can spell unary negation as -len(...). Link arguments
        # appear in strings or comments, so scan only those tokens for -l flags.
        link_sources = [
            token.string for token in tokenize.generate_tokens(StringIO(body).readline)
            if tokenize.tok_name[token.type] in {"STRING", "FSTRING_MIDDLE", "COMMENT"}
        ]
        for node in ast.walk(ast.parse(body)):
            names = ([item.name for item in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                package = name.split(".")[0]
                if package in {"torch", "onnxruntime", "tensorflow", "jax", "scipy", "numpy", "tokenizers", "safetensors"}:
                    found.add("import:" + package)
    for kind, pattern in SIGNALS.items():
        sources = link_sources if kind == "link" else [body]
        for m in (match for source in sources for match in pattern.finditer(source)):
            name = " ".join(m[0].split()) if kind == "loader" else " ".join(m[1].split())
            if kind == "link" and (name in SYSTEM_LINKS or name.startswith("ckernel_")):
                continue
            found.add(f"{kind}:{name}")
    return found


def git(*args):
    return subprocess.check_output(["git", *args])


def blob(rev, path):
    return git("show", f"{rev}:{path}").decode("utf-8", errors="replace")


@lru_cache(maxsize=4)
def declared_external_providers(rev):
    registry = "version/v8/kernel_maps/KERNEL_REGISTRY.json"
    if not git("ls-tree", rev, "--", registry):
        return frozenset()
    kernels = json.loads(blob(rev, registry))["kernels"]
    return frozenset(entry["id"] for entry in kernels if entry.get("runtime_dependencies")
                     or entry.get("constraints", {}).get("external_runtime"))


def preflight_catalog_entries(body):
    for node in ast.parse(body).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "RUNTIME_DEPENDENCIES"
                and isinstance(node.value, ast.Dict)):
            return {key.value: value for key, value in zip(node.value.keys, node.value.values, strict=True)
                    if isinstance(key, ast.Constant) and isinstance(key.value, str)}
    return {}


def existing_preflight_declarations(base, head, changed):
    """Verify metadata for audited providers with the same maps and native sources."""
    confirmed = {}
    for provider, (dependency, symbol) in AUDITED_PREFLIGHT.items():
        path = f"version/v8/kernel_maps/{provider}.json"
        if changed.get(path) != "M":
            continue
        old, new = (json.loads(blob(rev, path)) for rev in (base, head))
        old_deps = old.pop("runtime_dependencies", [])
        new_deps = new.pop("runtime_dependencies", [])
        if old != new or dependency in old_deps or new_deps != [*old_deps, dependency]:
            continue
        sources = old.get("impl", {}).get("sources", [])
        if not sources or git("diff", "--name-only", base, head, "--", *sources):
            continue
        lookup = f'symbol:"{symbol}"'
        if any({lookup, "backend:CK_BLAS_LIBRARY"} <= signals(source, blob(base, source)) for source in sources):
            confirmed[path] = (dependency, symbol)
    if not confirmed:
        return {}, {}
    entries = preflight_catalog_entries(blob(head, PREFLIGHT_CATALOG))
    matched = {}
    for path, (dependency, symbol) in confirmed.items():
        entry = entries.get(dependency)
        if (isinstance(entry, ast.Tuple) and all(isinstance(item, ast.Constant) for item in entry.elts)
                and tuple(item.value for item in entry.elts) == ("CK_BLAS_LIBRARY", symbol)):
            matched[path] = dependency
    return matched, {dependency: entries[dependency] for dependency in matched.values()}


def preflight_catalog_signals(body, entries, external_providers):
    """Scan the catalog with only the proven preflight tuple values omitted."""
    lines = body.encode().splitlines(keepends=True)
    for entry in sorted(entries.values(), key=lambda node: (node.lineno, node.col_offset), reverse=True):
        if entry.lineno == entry.end_lineno:
            index = entry.lineno - 1
            line = lines[index]
            lines[index] = line[:entry.col_offset] + b"()" + line[entry.end_col_offset:]
    return signals(PREFLIGHT_CATALOG, b"".join(lines).decode(), external_providers)


def evidence(pack, head, path):
    digest = pack.get("artifacts", {}).get(path)
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"missing SHA-256 for {path}")
    entry = git("ls-tree", "-z", head, "--", ":(literal)" + path)
    if not entry.startswith((b"100644 blob ", b"100755 blob ")):
        raise ValueError(f"{path} must reference a nonempty file")
    data = git("show", f"{head}:{path}")
    if not data or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"missing or changed evidence: {path}")
    return data


def verify_signature(head, path):
    # Trust is configured by repository administrators, outside the proposed change.
    allowed = os.environ.get("CK_PERF_ALLOWED_SIGNERS", "").strip()
    if not allowed:
        raise ValueError("configure CK_PERF_ALLOWED_SIGNERS with the independent reviewer's SSH public key")
    data = git("show", f"{head}:{path}")
    signer = json.loads(data).get("reviewer")
    if not isinstance(signer, str) or not re.fullmatch(r"[A-Za-z0-9_.@-]+", signer):
        raise ValueError("missing independent reviewer identity")
    with TemporaryDirectory() as directory:
        keys = Path(directory) / "allowed_signers"
        keys.write_text(allowed + "\n")
        signature = Path(directory) / "signature"
        signature.write_bytes(git("show", f"{head}:{path}.sig"))
        subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(keys), "-I", signer,
                        "-n", "cke-runtime-evidence", "-s", str(signature)], input=data, check=True)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def validate_matrix(pack, head, series_key):
    refs = pack.get(series_key)
    targets = pack.get("target_cpus")
    if not isinstance(targets, list) or not targets or len(set(targets)) != len(targets):
        raise ValueError("declare each measured target CPU model")
    if not isinstance(refs, list) or not refs:
        raise ValueError("attach collector series")
    matrix = {}
    for path in refs:
        rec = json.loads(evidence(pack, head, path))
        key = (rec["cpu"], rec["physical_cores"], rec["backend"])
        if key in matrix or rec["cpu"] not in targets:
            raise ValueError(f"duplicate series or undeclared target {key}")
        if (rec["schema"] != 1 or not rec["isa"] or not rec["kernel"] or not rec["command"]
                or len(set(rec["cpus"])) != rec["physical_cores"] or rec["warmups"] < 1
                or not re.fullmatch(r"[0-9a-f]{40}", rec["revision"])
                or rec["workload_sha256"] != pack["workload_sha256"]):
            raise ValueError(f"incomplete or unmatched machine/workload metadata: {key}")
        if not isinstance(rec["command"], list) or not all(isinstance(arg, str) for arg in rec["command"]):
            raise ValueError("record executable and arguments separately")
        if any(rec["thread_env"].get(k) != str(rec["physical_cores"])
               for k in ("CK_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
            raise ValueError("thread settings disagree with core sweep")
        rows = rec["runs"]
        if len(rows) < 3 or not all(row["backend"] == rec["backend"]
                                    and all(positive(row[k]) for k in ("kernel_ms", "request_ms", "process_ms"))
                                    and re.fullmatch(r"[0-9a-f]{64}", row["stdout_sha256"])
                                    for row in rows):
            raise ValueError(f"insufficient valid raw samples for {key}")
        matrix[key] = rec
    comparisons = pack.get("comparators", {})
    for label in ("llama.cpp", "oneDNN", "MKL", "PyTorch"):
        choice = comparisons.get(label, {})
        if not (choice.get("backend") or choice.get("inapplicable_reason", "").strip()):
            raise ValueError(f"benchmark {label} or explain why it is inapplicable")
    external = pack["external_provider"]
    native = pack["native_provider"]
    if native == external:
        raise ValueError("baseline and candidate must differ")
    for cpu in targets:
        approved = pack.get("approved_cores", {}).get(cpu, [])
        if not approved or not set(approved) <= {1, 2, 8}:
            raise ValueError(f"declare promoted core counts for {cpu}")
        for cores in (1, 2, 8):
            base = matrix.get((cpu, cores, native))
            for backend in {external, *(c["backend"] for c in comparisons.values() if c.get("backend"))}:
                candidate = matrix.get((cpu, cores, backend))
                if not base or not candidate or base["cpus"] != candidate["cpus"] or base["thread_env"] != candidate["thread_env"]:
                    raise ValueError(f"missing matched {cores}-core comparison on {cpu}: {backend}")
                if backend == external and cores in approved:
                    if base["revision"] != candidate["revision"] or len(base["runs"]) != len(candidate["runs"]):
                        raise ValueError("native and external must share a tested revision and repetition count")
                    native_times = [r["request_ms"] for r in base["runs"]]
                    external_times = [r["request_ms"] for r in candidate["runs"]]
                    baseline, promoted = median(native_times), median(external_times)
                    native_mad = median(abs(t - baseline) for t in native_times)
                    external_mad = median(abs(t - promoted) for t in external_times)
                    if baseline - promoted <= native_mad + external_mad:
                        raise ValueError(f"no end-to-end gain above observed timing variation for {cpu} at {cores} cores")
    return matrix


def validate(pack, head):
    if not isinstance(pack, dict):
        raise ValueError("expected an evidence object")
    covered = pack.get("covers")
    if not isinstance(covered, list) or not covered or not all(isinstance(s, str) and s.strip() for s in covered):
        raise ValueError("covers must list the exact reported file and dependency signals")
    classification = pack.get("classification")
    if classification == "no_new_runtime_dependency":
        if any(" map:" in finding or " provider:" in finding for finding in covered):
            raise ValueError("new map dependencies require performance evidence")
        fields = ("scope", "reason", "reproduce")
        artifacts = ("verification_artifact",)
    elif classification == "external_runtime":
        fields = FIELDS
        artifacts = ("profile_artifact", "headroom_artifact", "timing_artifact", "parity_artifact")
    else:
        raise ValueError("specify external_runtime or no_new_runtime_dependency")
    for key in fields:
        value = pack.get(key)
        if not isinstance(value, str) or not value.strip() or value.strip().lower() in {"todo", "tbd", "n/a", "unknown"}:
            raise ValueError(f"missing substantive answer: {key}")
    for key in artifacts:
        path = pack.get(key)
        if not isinstance(path, str) or not path or path.startswith("/") or ".." in PurePosixPath(path).parts:
            raise ValueError(f"{key} must name a checked-in evidence file")
        if path.startswith(PACKS) and path.endswith(".json") and path.count("/") == PACKS.count("/"):
            raise ValueError(f"{key} must point to evidence outside the pack records")
        evidence(pack, head, path)
    if classification == "no_new_runtime_dependency":
        return set(covered)
    ceiling = pack.get("native_ceiling")
    if not isinstance(ceiling, dict) or not isinstance(ceiling.get("unit"), str) or not ceiling["unit"].strip():
        raise ValueError("native_ceiling needs a measured rate and unit, e.g. GB/s")
    for key in ("achieved", "attainable"):
        value = ceiling.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"native_ceiling.{key} must be a positive measured rate")
    if ceiling["achieved"] > ceiling["attainable"]:
        raise ValueError("recheck the ceiling: achieved exceeds attainable")
    expiry = date.fromisoformat(pack.get("expires", ""))
    if not date.today() < expiry <= date.today() + timedelta(days=90):
        raise ValueError("exception must expire within the next 90 days")
    if not pack.get("owner") or not pack.get("native_followup"):
        raise ValueError("name the owner and native follow-up")
    if not re.fullmatch(r"[0-9a-f]{64}", pack.get("workload_sha256", "")):
        raise ValueError("record a workload fingerprint")
    comparison = pack.get("numerical_check", {})
    error, limit = comparison.get("max_error"), comparison.get("limit")
    if (not comparison.get("metric") or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                                            for x in (error, limit)) or error > limit):
        raise ValueError("parity error exceeds limit or measurement is absent")
    manifest_hash = hashlib.sha256(evidence(pack, head, pack["workload_manifest"])).hexdigest()
    if manifest_hash != pack["workload_sha256"]:
        raise ValueError("workload fingerprint differs from the attached manifest")
    original = validate_matrix(pack, head, "series")
    replicate = validate_matrix(pack, head, "independent_series")
    if original.keys() != replicate.keys() or any(
        record["revision"] != replicate[key]["revision"] for key, record in original.items()
    ):
        raise ValueError("independent rerun must reproduce the same providers and tested revisions")
    primary = {pack["artifacts"][p] for p in pack["series"]}
    if any(pack["artifacts"][p] in primary for p in pack["independent_series"]):
        raise ValueError("independent rerun must supply distinct collector records")
    return set(covered)


def pack_paths(rev):
    files = git("ls-tree", "-rz", "--name-only", rev, "--", PACKS).decode().split("\0")
    return [p for p in files if p.endswith(".json") and str(PurePosixPath(p).parent) + "/" == PACKS]


def check(base, head):
    base = git("merge-base", base, head).decode().strip()
    delta = git("diff", "--name-status", "-z", "--no-renames", base, head).decode().split("\0")[:-1]
    needed, covered = set(), set()
    changed = dict(zip(delta[1::2], delta[::2]))
    for path in pack_paths(head):
        pack = json.loads(blob(head, path))
        if (path in changed or path + ".sig" in changed
                or set(pack.get("artifacts", {})).intersection(changed)):
            covered.update(validate(pack, head))
            verify_signature(head, path)
    for path in pack_paths(base):
        if path not in changed:
            continue
        old_pack = json.loads(blob(base, path))
        for finding in old_pack["covers"]:
            source, _, trigger = finding.partition(" ")
            if in_scope(source) and git("ls-tree", head, "--", ":(literal)" + source):
                if trigger in signals(source, blob(head, source), declared_external_providers(head)):
                    needed.add(finding)
    confirmed, preflight_entries = existing_preflight_declarations(base, head, changed)
    for path, status in changed.items():
        if status == "D":
            continue
        if not in_scope(path):
            continue
        old = signals(path, blob(base, path), declared_external_providers(base)) if status != "A" else set()
        source = blob(head, path)
        providers = declared_external_providers(head)
        current = signals(path, source, providers)
        if path == PREFLIGHT_CATALOG and preflight_entries:
            current = preflight_catalog_signals(source, preflight_entries, providers)
        elif path in confirmed:
            current.discard(f"map:{confirmed[path]}")
        for signal in current - old:
            needed.add(f"{path} {signal}")
    return needed - covered


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-active", action="store_true", help="recheck all signed exceptions, including expiry")
    parser.add_argument("base", nargs="?")
    parser.add_argument("head", nargs="?", default="HEAD")
    args = parser.parse_args()
    try:
        if args.audit_active:
            for path in pack_paths(args.head):
                validate(json.loads(blob(args.head, path)), args.head)
                verify_signature(args.head, path)
            missing = set()
        else:
            if not args.base:
                parser.error("provide a base revision")
            missing = check(args.base, args.head)
    except (KeyError, ValueError, TypeError, AttributeError, subprocess.CalledProcessError) as err:
        parser.exit(1, f"Invalid runtime evidence: {err}\n")
    if missing:
        parser.exit(1, "Add a measured dependency review pack (docs/site/external-runtime-evidence.html):\n"
                    + "\n".join(sorted(missing)) + "\n")
