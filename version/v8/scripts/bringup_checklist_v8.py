"""Run the v8 bring-up gates. Only pass trusted local build artifacts."""

import argparse
import hashlib
import math
import os
import signal
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from functools import lru_cache

V8 = Path(__file__).resolve().parents[1]
ROOT = V8.parents[1]
sys.path[:0] = [str(ROOT), str(V8), str(V8 / "scripts")]
from dsl_compiler.configuration import _load_builtin_template_doc, _expand_numerical_operations
from dsl_compiler.reduction_preflight import missing_reductions, check_circuit_reductions
from version.v8.scripts import resolve_attention_contracts_v8 as attention
from version.v8.scripts import resolve_numerical_execution_contracts_v8 as numerical
from version.v8.scripts.audit_template_circuit_v8 import audit_template_explicit_edges
from version.v8.scripts.validate_generated_entry_v8 import load, validate_entry, memory_html
from version.v8.scripts.xray_numerical_parity_v8 import compare_manifests

CONTEXTS = (1024, 2048, 4096, 8192, 10240, 32768, 65536)
ORACLES = ("llama.cpp", "pytorch", "vllm", "sglang")
NANO = "nemochonk_nano"
CHECKED = {"lfm2_350m": ("lfm2", ("base",)),
           "glm4v_flash_text": ("glm4v", ("base",)),
           "deepseek_v2_lite_chat": ("deepseek_lite", ("base",)), "lfm2_5_1_2b": ("lfm2", ("base",)), NANO: ("nemochonk_nano", ("base", "draft")),
           "gpt_oss_20b": ("gpt_oss", ("base",)),
           "gpt_oss_120b": ("gpt_oss", ("base",))}


def checked_decoder(name, context, variant="base"):
    if variant not in CHECKED[name][1]:
        raise ValueError("unsupported checked entry")
    if name == NANO:
        from version.v8.scripts.nemochonk_nano_v8 import decoder
        return decoder(context=context, draft=True) if variant == "draft" else decoder(context=context)
    if CHECKED[name][0] == "glm4v":
        from version.v8.scripts.glm4v_v8 import decoder
        return decoder(context=context)
    if CHECKED[name][0] == "deepseek_lite":
        from version.v8.scripts.deepseek_lite_v8 import decoder
        return decoder(context=context)
    if CHECKED[name][0] == "lfm2":
        from version.v8.scripts.lfm2_v8 import decoder
        return decoder(context=context, model=name)
    from version.v8.scripts.gpt_oss_v8 import decoder
    return decoder(name.removeprefix("gpt_oss_"), context=context)


@lru_cache(None)
def catalog(module):
    return module.load_json(module.DEFAULT_CONTRACTS), module.load_kernel_capabilities()


def declaration(doc, providers, path):
    check_circuit_reductions(doc, providers)
    edges = audit_template_explicit_edges(doc)
    gaps = missing_reductions(doc, providers)
    plans = []
    faults = []
    for key, module in [("required_contracts", attention), ("required_numerical_contracts", numerical)]:
        for op, rule in doc.get(key, {}).items():
            for phase in rule["phases"]:
                try:
                    p = module.resolve_contract(
                        doc,
                        *catalog(module),
                        mode="production",
                        operation=op,
                        phase=phase,
                        source_circuit_path=path,
                    )
                    plans.append([op, phase, p["kernel"]["id"], (p.get("contract") or p["reduction"])["id"]])
                except module.ContractError as exc:
                    faults.append(str(exc))
    return dict(
        circuit=dict(
            status="fail" if gaps or edges["missing"] else "pass",
            missing_reductions=gaps,
            missing_edges=edges["missing"],
        ),
        arithmetic=dict(
            status="fail" if faults else "pass" if plans else "blocked", resolved=plans, faults=faults
        ),
    )


def verify_profile(doc, bundle):
    from version.v8.scripts.checked_bundle_evidence_v8 import digest_json

    identity = load(bundle / 'build-identity.json')
    inputs = identity['identity_inputs']
    if digest_json(inputs) != identity['build_identity_sha256']:
        raise ValueError('build identity mismatch')
    if load(bundle / 'circuit.json') != doc:
        raise ValueError('circuit does not match requested variant and context')
    for name, field in [('circuit.json', 'circuit_sha256'), ('generated.c', 'generated_source_sha256'),
                        ('layout.json', 'layout_sha256'), ('call.json', 'call_ir_sha256'),
                        ('generated.so', 'library_sha256')]:
        expected = identity if name == 'generated.so' else inputs
        actual = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        if actual != expected[field] or identity.get(field, actual) != actual:
            raise ValueError(f'{name}: build hash mismatch')
    return identity['build_identity_sha256']


def trace(doc, bundle, *, profile=False):
    if not (bundle / "generated.c").is_file() or not (bundle / "layout.json").is_file():
        return dict(structure="blocked", memory="blocked", reason="generated.c and layout.json required")
    if not doc.get("checked_native_entry"):
        return dict(structure="blocked", memory="blocked", reason="entry format unsupported")
    try:
        if profile:
            build_id = verify_profile(doc, bundle)
        report = validate_entry(doc, bundle)
    except (OSError, KeyError, TypeError) as exc:
        return dict(structure="blocked", memory="blocked", reason=str(exc))
    except ValueError as exc:
        return dict(
            structure="pass" if str(exc).startswith(("memory:", "state:", "argument:")) else "fail",
            memory="fail" if str(exc).startswith(("memory:", "state:", "argument:")) else "blocked",
            reason=str(exc),
        )
    from version.v8.scripts.native_execution_v8 import verify
    try:
        if not profile:
            build_id = verify_profile(doc, bundle)
        native = verify(bundle, report["calls"])
    except FileNotFoundError as exc:
        native = dict(status="blocked", reason=str(exc))
    except (OSError, KeyError, TypeError, AttributeError, ValueError, subprocess.SubprocessError) as exc:
        native = dict(status="fail", reason=str(exc))
    if not profile:
        (bundle / "verification.html").write_text(memory_html(report))
    return dict(
        structure="pass",
        memory="pass",
        native=native,
        calls=len(report["calls"]),
        regions=len(report["regions"]),
        sha256=report["source_sha256"],
        **({'build_identity_sha256': build_id} if profile else {}),
    )


def xray(folder, name, backend, length):
    directory = folder / backend / str(length)
    files = [directory / (k + ".json") for k in ("subject", "oracle", "profile", "tokens")]
    if directory.exists() and not all(f.is_file() for f in files):
        raise ValueError("incomplete capture: " + ", ".join(f.name for f in files if not f.is_file()))
    if not directory.exists():
        return dict(status="blocked", reason="capture missing")
    subject, oracle, profile, tokens = map(load, files)
    if (
        subject["run"]["model"] != name
        or oracle["run"]["model"] != name
        or subject["run"]["phase"] != oracle["run"]["phase"]
        or subject["backend"].lower() not in ("ck", "cke", "ckernel")
        or oracle["backend"].lower() != backend
        or len(tokens["subject"]) != length
        or tokens["subject"] != tokens["oracle"]
        or any(type(t) != int or t < 0 for t in tokens["subject"])
    ):
        raise ValueError("model, phase, backend or input token mismatch")
    result = compare_manifests(subject, oracle, profile)
    if not result["comparisons"]:
        raise ValueError("no comparable checkpoints")

    # X-Ray compares canonical values. Compare raw capture hashes separately so
    # signed zero and different physical representations cannot appear bit exact.
    def fingerprints(manifest):
        return {
            item["checkpoint_id"]: (item["sha256"], item["exported_dtype"], item["physical_shape"])
            for item in manifest["checkpoints"]
        }

    a, b = fingerprints(subject), fingerprints(oracle)
    first = next(
        (
            r["checkpoint_id"]
            for r in result["comparisons"]
            if a.get(r["checkpoint_id"]) != b.get(r["checkpoint_id"])
        ),
        None,
    )
    ranking_path = directory / "ranking.json"
    ranking = load(ranking_path)["top1_match"] if ranking_path.exists() else None
    return dict(
        build_identity_sha256=load(directory / "build.json")["build_identity_sha256"]
        if (directory / "build.json").is_file() else None,
        ranking=ranking,
        bit_exact=first is None and a == b and result["status"] == "pass",
        first_storage_difference=first,
        status="fail" if ranking is not None and ranking is not True else result["status"],
        checkpoints=len(result["comparisons"]),
        first_non_exact=result["first_non_exact_checkpoint"],
        first_divergence=result["first_divergence"],
        unresolved=result["unresolved_contract_checkpoints"],
    )


def capture_checked_prefixes(folder, name, lengths):
    """Verify the checkpoint once and walk a shared prefix with independent states."""
    import tempfile
    from version.v8.scripts.xray_checked_sequence_v8 import inspect_sequence, capture_prefixes, verify_weights

    config = load(folder / "capture.json")
    runtime = Path(config["runtime"]).resolve()
    if (runtime / "base").is_dir():
        runtime = runtime / "base"
    seq, ir, identity = inspect_sequence(runtime, lambda context: checked_decoder(name, context))
    limit, vocab = seq.d["context"], seq.d["vocab"]
    rows, outputs = {}, {}
    for n in lengths:
        if type(n) is not int or n <= 0:
            raise ValueError("invalid capture length")
        if n > min(limit, len(config["tokens"])):
            rows[str(n)] = dict(status="blocked", reason="insufficient runtime capacity or token prefix", capacity=limit)
        else:
            outputs[n] = folder / "pytorch" / str(n)
    if not outputs:
        return rows
    tokens = config["tokens"][:max(outputs)]
    if any(type(t) is not int or not 0 <= t < vocab for t in tokens):
        raise ValueError("invalid capture token")
    print(f"Checking {name} packed weights for prefixes {sorted(outputs)}", flush=True)
    verify_weights(runtime, seq, ir["memory"], Path(config["checkpoint"]).resolve())
    print(f"Verified {name} weights, build {identity}", flush=True)
    runs = {}
    for n, target in outputs.items():
        target.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(dir=target, prefix="capture-")).resolve()
        (run / "ids.json").write_text(json.dumps(tokens[:n]))
        runs[n] = run

    def record(n, data):
        for key, value in data.items():
            (outputs[n] / (key + ".json")).write_text(json.dumps(value, allow_nan=False))
        rows[str(n)] = dict(xray(folder, name, "pytorch", n), capture=str(runs[n]))
        print(f"{name} prefix {n} {rows[str(n)]['status']}", flush=True)

    capture_prefixes(runtime, seq, ir, identity, tokens, runs, name, on_capture=record)
    return rows


def capture_pytorch(folder, name, length):
    """Run the repository's decoder oracle on a trusted, provisioned prefix."""
    from version.v8.scripts.xray_decoder_pytorch_v8 import profile

    if name in CHECKED:
        return capture_checked_prefixes(folder, name, [length])[str(length)]
    config = load(folder / "capture.json")
    runtime = Path(config["runtime"]).resolve()
    checkpoint = Path(config["checkpoint"]).resolve()
    call = runtime / "lowered_prefill_call.json"
    metadata = load(call)["config"]
    if metadata["model"] != name:
        raise ValueError("runtime model does not match requested circuit")
    limit = min(metadata["context_length"], metadata["max_seq_len"])
    vocab = metadata["vocab_size"]
    if length > limit or length > len(config["tokens"]):
        return dict(status="blocked", reason="insufficient runtime capacity or token prefix", capacity=limit)
    tokens = config["tokens"][:length]
    if any(type(t) != int or not 0 <= t < vocab for t in tokens):
        raise ValueError("invalid capture token")
    target = folder / "pytorch" / str(length)
    target.mkdir(parents=True, exist_ok=True)
    import tempfile

    run = Path(tempfile.mkdtemp(dir=target, prefix="capture-")).resolve()
    ids = run / "ids.json"
    ids.write_text(json.dumps(tokens))
    with (run / "capture.log").open("w") as log:
        result = subprocess.run(
            [
                sys.executable,
                str(V8 / "scripts/xray_decoder_pytorch_v8.py"),
                "--model-name",
                name,
                "--checkpoint",
                str(checkpoint),
                "--runtime",
                str(runtime),
                "--call-ir",
                str(call),
                "--token-ids",
                str(ids),
                "--threads",
                "4",
                "--output-dir",
                str(run),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise ValueError(f"PyTorch capture failed, see {run / 'capture.log'}")
    subject = load(run / "ck_all.checkpoints.json")
    oracle = load(run / "pytorch_all.checkpoints.json")
    count = load(runtime / "config.json")["num_hidden_layers"]
    order = [f"decoder.layer.{i}.layer_out" for i in range(count)]
    if any([x["checkpoint_id"] for x in m["checkpoints"]] != order for m in (subject, oracle)):
        raise ValueError("incomplete layer output capture")
    for key, data in (
        ("subject", subject),
        ("oracle", oracle),
        ("profile", profile(order, {})),
        ("tokens", dict(subject=tokens, oracle=tokens)),
    ):
        (target / (key + ".json")).write_text(json.dumps(data))
    (target / "ranking.json").write_text(json.dumps(load(run / "ranking.json")))
    row = xray(folder, name, "pytorch", length)
    row["capture"] = str(run)
    return row


def attempt(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        return dict(status="fail", reason=f"{type(e).__name__} {e}")


def check(name, providers, root, generate=False, nano_context=2048, nano_bundle=None, declarations_only=False):
    base = root / name
    entries = {}
    if name in CHECKED:
        from version.v8.scripts.checked_sequence_v8 import compile_sequence

        for variant in CHECKED[name][1]:
            seq = checked_decoder(name, nano_context, variant)
            doc, _ = seq.finish()
            folder = (nano_bundle or base) / variant
            entry = declaration(doc, providers, V8 / f"circuits/components/{CHECKED[name][0]}.json")
            entries[variant] = dict(**entry, context=nano_context)
            if not declarations_only:
                if generate:
                    compile_sequence(folder, seq)
                entries[variant]["generated"] = trace(doc, folder, profile=True)
    else:
        path = V8 / "circuits" / (name + ".json")
        doc = _expand_numerical_operations(_load_builtin_template_doc(name))
        entries["builtin"] = declaration(doc, providers, path)
        if not declarations_only:
            entries["builtin"]["generated"] = trace(doc, base)
    return entries


def preflight(names, providers, context):
    """Check every requested variant before any artifact creation or compilation."""
    from version.v8.scripts import audit_kernel_map_interfaces_v8 as interfaces

    audit = interfaces.build_report()
    interfaces.validate_ratchet(audit, load(interfaces.BASELINE))
    report = {"stage": "preflight", "interfaces": audit["counts"], "models": {}}
    passed = True
    for name in names:
        checks = attempt(check, name, providers, Path("."), False, context, None, True)
        report["models"][name] = checks
        if checks.get("status") == "fail":
            print(name, checks["reason"])
            passed = False
            continue
        for variant, entry in checks.items():
            circuit, arithmetic = entry["circuit"], entry["arithmetic"]
            print(name, variant, "circuit", circuit["status"], "arithmetic", arithmetic["status"])
            if circuit["status"] != "pass" or arithmetic["status"] != "pass":
                passed = False
                for label, items in (("declare reduction", circuit["missing_reductions"]),
                                     ("wire input", circuit["missing_edges"]),
                                     ("resolve provider", arithmetic["faults"])):
                    for item in items:
                        print(" ", label, item)
                if arithmetic["status"] == "blocked":
                    print("  declare phase requirements before generation")
    report["status"] = "pass" if passed else "fail"
    return report


WORKER_TIMEOUT = 240
MAX_WORKER_TIMEOUT = 7200


def run_worker_replay(command, timeout):
    """Run in a private process group so timeout also stops native descendants."""
    if type(timeout) is not int or not 1 <= timeout <= MAX_WORKER_TIMEOUT:
        raise ValueError("worker timeout outside supported range")
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


def worker_probe(bundle, context, timeout=WORKER_TIMEOUT):
    executable = bundle / 'ck-chat'
    if not executable.is_file():
        return dict(status='blocked', reason='ck-chat missing')
    digest = hashlib.sha256(executable.read_bytes()).hexdigest()
    command = [sys.executable, '-m', 'tests.replay_nano_session', str(bundle.resolve()), '--worker']
    result = run_worker_replay(command, timeout)
    if result.returncode:
        return dict(status='fail', reason=result.stderr[-500:])
    evidence = json.loads(result.stdout)
    if evidence.get('context') != context or hashlib.sha256(executable.read_bytes()).hexdigest() != digest:
        return dict(status='fail', reason='worker context or executable mismatch')
    if evidence.get('utf8_cases') != 4 or evidence.get('matching') != 2 or evidence.get('reused', 0) <= 0:
        return dict(status='fail', reason='incomplete tokenizer or warm/cold evidence')
    return dict(status='pass', evidence=evidence, executable_sha256=digest)


def nano_profile(checks, xray, context, worker):
    required = {'worker': worker['status']}
    for variant in ('base', 'draft'):
        entry = checks.get(variant, {})
        for gate in ('circuit', 'arithmetic'):
            required[f'{variant}.{gate}'] = entry.get(gate, {}).get('status', 'blocked')
        for gate in ('structure', 'memory'):
            required[f'{variant}.{gate}'] = entry.get('generated', {}).get(gate, 'blocked')
    lengths = [n for n in CONTEXTS if n <= context]
    if not lengths:
        required['xray'] = 'blocked'
    for n in lengths:
        runs = [results[str(n)] for results in xray.values()]
        identity = checks.get("base", {}).get("generated", {}).get("build_identity_sha256")
        failed = any(r['status'] == 'fail' or r.get('unresolved') or (
            r["status"] == "pass" and (not identity or r.get("build_identity_sha256") != identity
                                      or r.get("ranking") is not True)
        ) for r in runs)
        required[f'xray.{n}'] = 'fail' if failed else 'pass' if any(r['status'] == 'pass' for r in runs) else 'blocked'
    states = set(required.values())
    return dict(scope='nano-worker', context=context, required=required, worker=worker,
                outside_capacity=[n for n in CONTEXTS if n > context],
                status='fail' if 'fail' in states else 'pass' if states == {'pass'} else 'blocked')


# Keep workload certification separate from X-Ray context lengths. A raw
# Responses API replay measures service behaviour, not numerical accuracy.
WORKLOADS = ((256, 1024), (10000, 128), (16384, 128), (32768, 128), (100000, 128))


def workflow_scope(names):
    from version.v8.scripts.build_serving_coverage_inventory_v8 import inventory

    components = {Path(row["circuit_path"]).stem for row in inventory()["rows"]
                  if row["chat_scope"] == "component"}
    return set(names) - components


def validate_workflow(rows, target, budget, capacity):
    from benchmarks.replay_repo_workflow import summarize

    result = summarize(rows)
    for row in rows:
        if (row["target"], row["budget"], row["capacity"]) != (target, budget, capacity):
            raise ValueError("workload identity mismatch")
        state = row["state"]
        if (not 0 < row["output_tokens"] <= budget
                or row["input_tokens"] + budget > capacity
                or state["suffix_tokens"] + state["reused_tokens"] != row["input_tokens"]
                or not 0 <= state["decode_prompt_rows"] <= state["suffix_tokens"]
                or not 0 <= state["committed_generated_tokens"] <= row["output_tokens"]
                or state["committed_tokens"] != row["input_tokens"] + state["committed_generated_tokens"]
                or any(not math.isfinite(row[key]) or row[key] <= 0 for key in ("prefill_ms", "wall_ms"))
                or not math.isfinite(row["decode_ms"]) or row["decode_ms"] < 0):
            raise ValueError("invalid execution receipt or timing")
    if not target - 8 <= rows[0]["input_tokens"] <= target:
        raise ValueError("shortened scan")
    if rows[0]["state"]["reused_tokens"] or not rows[1]["state"]["reused_tokens"]:
        raise ValueError("expected cold scan and resident tool continuation")
    if not result["equal_outputs"]:
        raise ValueError("resident output differs from cold control")
    if target >= 10000 and result["resident"]["wall_ms"] > 1.05 * result["cold"]["wall_ms"]:
        return dict(status="fail", reason="resident workflow over 5% slower than cold", **result)
    return dict(status="pass", **result)


def workflow_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_workflow(database, name, report, folder):
    """Keep historical runs, including failures, outside the runtime."""
    from contextlib import closing
    import sqlite3
    import platform

    hardware = dict(machine=platform.machine(), processor=platform.processor(),
                    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)
    if Path("/proc/cpuinfo").is_file():
        hardware["processor"] = next((line.partition(":")[2].strip() for line in
                                      Path("/proc/cpuinfo").read_text().splitlines()
                                      if line.startswith("model name")), hardware["processor"])
    traces = {}
    for target, case in report["cases"].items():
        if "trace_sha256" in case:
            data = (folder / f"{target}.jsonl").read_bytes()
            if hashlib.sha256(data).hexdigest() != case["trace_sha256"]:
                raise ValueError("workflow trace changed before archival")
            traces[target] = [json.loads(line) for line in data.splitlines()]
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database, timeout=15)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS repo_workflows_v1 (
            id INTEGER PRIMARY KEY, recorded_utc TEXT DEFAULT CURRENT_TIMESTAMP,
            model TEXT, hardware TEXT, report TEXT, traces TEXT)""")
        return db.execute("""INSERT INTO repo_workflows_v1 (model, hardware, report, traces)
                           VALUES (?, ?, ?, ?)""", (name, json.dumps(hardware), json.dumps(report),
                                                     json.dumps(traces))).lastrowid


def run_workflow(name, bundle, folder, threads, database=None):
    """Execute one trusted model per subprocess. Do not accept stale reports."""
    if bundle is None or not bundle.is_dir():
        return dict(status="blocked", reason="supply a trusted --workflow-bundle for this model")
    if load(bundle / "weights_manifest.json")["model"] != name:
        raise ValueError("workflow bundle model mismatch")
    capacity = load(bundle / "layout_decode.json")["config"]["context_length"]
    if type(capacity) is not int or capacity < 1:
        raise ValueError("invalid compiled capacity")
    folder.mkdir(parents=True, exist_ok=True)
    cases = {}
    for target, budget in WORKLOADS:
        if target + budget > capacity:
            cases[str(target)] = dict(status="outside_capacity")
            continue
        with tempfile.TemporaryDirectory(dir=folder) as work:
            path = Path(work) / "requests.jsonl"
            process = subprocess.run(
                [sys.executable, "-m", "benchmarks.replay_repo_workflow", str(bundle.resolve()),
                 "--prompt", str(target), "--output-tokens", str(budget), "--threads", str(threads),
                 "--out", str(path)], cwd=ROOT)
            if process.returncode:
                cases[str(target)] = dict(status="fail", reason=f"workflow exit {process.returncode}")
            else:
                path = path.replace(folder / f"{target}.jsonl")
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                cases[str(target)] = attempt(validate_workflow, rows, target, budget, capacity)
                cases[str(target)]["trace_sha256"] = workflow_digest(path)
    status = "pass"
    if any(v["status"] == "fail" for v in cases.values()):
        status = "fail"
    elif cases["10000"]["status"] != "pass":
        status = "blocked"
    report = dict(status=status, capacity=capacity, threads=threads, cases=cases,
                weights_sha256=workflow_digest(bundle / "weights.bump"),
                model_sha256=workflow_digest(bundle / "libmodel.so"),
                engine_sha256=workflow_digest(bundle / "libckernel_engine.so"))
    if database:
        report["ledger_id"] = archive_workflow(database, name, report, folder)
    return report


def check_native_stage(bundle):
    """Admit a trusted generated stage directly, independent of the model catalog."""
    if not (bundle / "circuit.json").is_file():
        return dict(status="blocked", reason="missing generated bundle circuit.json")
    doc = load(bundle / "circuit.json")
    result = trace(doc, bundle, profile=True)
    result["status"] = result.get("native", {}).get("status", "blocked")
    if "fail" in (result["structure"], result["memory"]):
        result["status"] = "fail"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["verify", "inventory", "preflight", "workflow", "native"])
    p.add_argument("--model")
    p.add_argument(
        "--capture-pytorch", action="store_true", help="execute trusted local decoder capture.json plans"
    )
    p.add_argument("--artifacts", type=Path, default=ROOT / "build/bringup")
    p.add_argument("--generate", action="store_true", help="build supported checked entries")
    p.add_argument("--nano-context", "--checked-context", type=int, default=2048)
    p.add_argument('--nano-worker', action='store_true', help='execute trusted bundle tokenizer and cache replay')
    p.add_argument("--nano-worker-timeout", type=int, default=None, metavar="SECONDS",
                   help="wall clock limit for --nano-worker replay (default 240 seconds)")
    p.add_argument("--nano-bundle", "--checked-bundle", type=Path, help="inspect existing base/draft bundle read-only")
    p.add_argument("--output", type=Path, default=ROOT / "build/bringup-report.json")
    p.add_argument("--native-tool-port", type=int, help="check both tool turns on a disposable raw resident worker")
    p.add_argument("--native-tool-bundle", type=Path, help="bundle with its pinned publisher template")
    bundles = p.add_mutually_exclusive_group()
    bundles.add_argument("--workflow-root", type=Path, help="trusted bundles by circuit name")
    bundles.add_argument("--workflow-bundle", type=Path, help="trusted generated text bundle for one model")
    p.add_argument("--workflow-ledger", type=Path, default=os.environ.get("CK_PERFORMANCE_LEDGER"),
                   help="append report and request metrics to this SQLite performance ledger")
    p.add_argument("--workflow-threads", type=int, default=8)
    args = p.parse_args()
    if args.native_tool_port is not None or args.native_tool_bundle is not None:
        if (args.action != "verify" or args.native_tool_bundle is None or
                not 1 <= (args.native_tool_port or 0) <= 65535 or args.model in ("all", "gemma")):
            p.error("tool verification requires one circuit, verify, --native-tool-bundle and --native-tool-port")
    if args.action == "native":
        if (not args.nano_bundle or args.model or args.generate or args.capture_pytorch or
                args.nano_worker or args.nano_worker_timeout is not None or args.workflow_bundle or args.workflow_root):
            p.error("native requires a trusted --checked-bundle DIR and no model or generation options")
        result = attempt(check_native_stage, args.nano_bundle)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(result.get("reason") or result.get("native", {}).get("reason") or result["status"], args.output)
        return int(result["status"] != "pass")
    if not args.model:
        p.error("--model is required for this action")
    if args.nano_worker_timeout is not None and (not args.nano_worker or not 1 <= args.nano_worker_timeout <= MAX_WORKER_TIMEOUT):
        p.error(f'--nano-worker-timeout requires --nano-worker and 1..{MAX_WORKER_TIMEOUT} seconds')
    if args.nano_worker and (not args.nano_bundle or args.action != 'verify' or args.model != NANO):
        p.error('--nano-worker requires verify --model nemochonk_nano --nano-bundle DIR')
    if args.nano_bundle and args.generate:
        p.error("--nano-bundle is read-only; cannot combine with --generate")
    names = sorted([x.stem for x in (V8 / "circuits").glob("*.json")] + list(CHECKED))
    requested = [
        n
        for n in names
        if args.model == "all" or n == args.model or (args.model == "gemma" and n.startswith("gemma"))
    ]
    if not requested:
        p.error("unknown model. Choose all, gemma or " + ", ".join(names))
    if args.workflow_threads < 1 or (args.workflow_bundle and
            (len(requested) != 1 or args.action not in ("verify", "workflow"))):
        p.error("use a positive worker count and one model per trusted workflow bundle")
    if args.workflow_root and args.action not in ("workflow", "verify"):
        p.error("workflow root requires workflow or verify")

    def bundle_for(name):
        return args.workflow_root / name if args.workflow_root else args.workflow_bundle

    scope = workflow_scope(requested) if args.action in ("verify", "workflow") else set()
    if args.action == "workflow":
        if not scope or args.generate or args.capture_pytorch or args.nano_bundle:
            p.error("workflow requires a text decoder and a prebuilt bundle")
        gate = {name: attempt(run_workflow, name, bundle_for(name),
                              args.artifacts / name / "workflow", args.workflow_threads, args.workflow_ledger)
                for name in sorted(scope)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(gate, indent=2) + "\n")
        print(args.output)
        return int(any(v["status"] != "pass" for v in gate.values()))
    providers = load(V8 / "kernel_maps/KERNEL_REGISTRY.json")["kernels"]
    if args.action == "preflight" and (args.generate or args.capture_pytorch or args.nano_bundle):
        p.error("preflight only inspects declarations and maps")
    if args.action == "preflight" or args.generate:
        gate = attempt(preflight, requested, providers, args.nano_context)
        if args.action == "preflight" or gate["status"] != "pass":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(gate, indent=2) + "\n")
            print(gate.get("reason", gate["status"]), args.output)
            return int(gate["status"] != "pass")
    report = {"models": {}}
    if args.action == "verify":
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/test_v8_translation_validation.py",
                "tests/test_v8_wide_decoder.py",
                "tests/test_v8_gpt_oss.py",
                "tests/test_v8_lfm2.py",
                "tests/test_v8_deepseek_lite.py",
                "tests/test_v8_glm4v.py",
                "tests/test_v8_kernel_call_abi.py",
            ],
            cwd=ROOT,
        )
        report["shared_regression"] = "pass" if not result.returncode else "fail"
    for name in requested:
        checks = attempt(check, name, providers, args.artifacts, args.generate, args.nano_context, args.nano_bundle)
        row = {"checks": checks}
        if args.action == "verify":
            folder = args.artifacts / name
            if name in scope:
                row["workflow"] = attempt(run_workflow, name, bundle_for(name),
                                          folder / "workflow", args.workflow_threads, args.workflow_ledger)
                print(name, "workflow:", row["workflow"]["status"])
            run_capture = args.capture_pytorch and (folder / "capture.json").is_file()
            row["xray"] = {}
            for backend in ORACLES:
                if run_capture and backend == "pytorch" and name in CHECKED:
                    results = attempt(capture_checked_prefixes, folder, name, CONTEXTS)
                    if results.get("status") == "fail":
                        results = {str(n): results.copy() for n in CONTEXTS}
                    row["xray"][backend] = results
                else:
                    row["xray"][backend] = {
                        str(n): (attempt(capture_pytorch, folder, name, n)
                                 if run_capture and backend == "pytorch"
                                 else attempt(xray, folder, name, backend, n))
                        for n in CONTEXTS
                    }
            if name == NANO:
                worker = dict(status='blocked', reason='requires --nano-worker and matching checked bundle')
                if args.nano_worker and all(checks.get(v, {}).get('generated', {}).get('memory') == 'pass'
                                            for v in ('base', 'draft')):
                    limit = args.nano_worker_timeout or WORKER_TIMEOUT
                    worker = attempt(worker_probe, args.nano_bundle, args.nano_context, limit)
                    worker['timeout_seconds'] = limit
                row['profile'] = nano_profile(checks, row['xray'], args.nano_context, worker)
                print(name, 'worker profile:', row['profile']['status'])
            for backend, runs in row["xray"].items():
                print(
                    name, backend, " ".join(f"{length}={result['status']}" for length, result in runs.items())
                )
        if args.native_tool_bundle:
            from server.native.tool_parity import probe
            try:
                row["native_tools"] = dict(status="pass", **probe(args.native_tool_bundle, args.native_tool_port, name))
            except Exception as error:
                row["native_tools"] = dict(status="fail", reason=str(error))
        report["models"][name] = row
        print(
            name,
            checks.get("reason")
            or ", ".join(
                f"{k} circuit={v['circuit']['status']} arithmetic={v['arithmetic']['status']} C={v['generated']['structure']} memory={v['generated']['memory']} native={v['generated'].get('native', {}).get('status', 'blocked')}"
                for k, v in checks.items()
            ),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)
    if args.action == "inventory":
        return 0
    for row in report["models"].values():
        if args.native_tool_bundle and row["native_tools"]["status"] != "pass":
            return 1
        if "workflow" in row and row["workflow"]["status"] != "pass":
            return 1
        if args.nano_worker and row['profile']['status'] != 'pass':
            return 1
        if "status" in row["checks"]:
            return 1
        for entry in row["checks"].values():
            if any(
                v != "pass"
                for v in [
                    entry["circuit"]["status"],
                    entry["arithmetic"]["status"],
                    entry["generated"]["structure"],
                    entry["generated"]["memory"],
                    entry["generated"].get("native", {}).get("status"),
                ]
            ):
                return 1
        for length in CONTEXTS:
            results = [b[str(length)] for b in row["xray"].values()]
            if not any(x["status"] == "pass" for x in results) or any(
                x["status"] == "fail" or x.get("unresolved") for x in results
            ):
                return 1
    return int(report["shared_regression"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
