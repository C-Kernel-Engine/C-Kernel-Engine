"""Read-only Q6 calibration and one cold generated prefill, or a multi-host Markdown table.

Run as a fresh process on trusted local v8 build artifacts. The generated model
is rebuilt in a temporary directory so that its call list and layout are known.
"""
import argparse
import base64
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from plan_q6_prefill import ROOT, bench, digest, target
from version.v8.scripts.xray_performance_attribution_v8 import build_report, check_call_coverage

SCHEMA = "cke.q6.xray.v1"
CALLS = "lowered_prefill_call.json"
LAYOUT = "layout_prefill.json"
Q6 = "gemm_nt_q6_k_q8_k"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def correlate(ir, trace, plan, tokens):
    rows = trace["entries"]
    if trace.get("dropped_entries") != 0 or trace.get("total_entries") != len(rows):
        raise ValueError("incomplete profile")
    check_call_coverage(rows, ir, "prefill")
    build_report(rows, mode="prefill", ck_wall_ms=None, llama_wall_ms=None)
    cases = {}
    for case in plan["cases"]:
        shape = tuple(case["plan"]["shape"])
        if shape in cases or case["row_byte_exact"] is not True:
            raise ValueError("duplicate case or failed schedule replay")
        cases[shape] = case["measurements"]["default"]
    result = []
    for call, row in zip(ir["operations"], rows, strict=True):
        # Last-token GEMV is not an M-row GEMM calibration case.
        if call["function"] != Q6 or row["kernel"] != Q6:
            continue
        execution = call["resolved_execution"]
        if execution["kernel_id"] != Q6 or execution["numerical_contract"] != plan["map_contract"]:
            raise ValueError("planner contract differs from final call")
        dims = {arg["name"]: arg["expr"] for arg in call["args"]}
        item = dict(call_idx=call["idx"], layer=call["layer"], op=call["op"],
                    function=Q6, contract=plan["map_contract"], measured_us=row["time_us"],
                    estimate_us=None, status="UNRESOLVED")
        if all(str(dims.get(key)).isdecimal() for key in ("N", "K")):
            shape = (tokens, int(dims["N"]), int(dims["K"]))
            item["shape"] = shape
            match = cases.get(shape)
            if match is not None:
                estimate = match["hierarchy"]["warm_estimate_ms"] * 1000
                if not math.isfinite(estimate) or estimate <= 0:
                    raise ValueError("invalid warm model estimate")
                item.update(estimate_us=estimate, observed_over_warm=row["time_us"] / estimate,
                            synthetic_route=match["route"], status="ESTIMATED")
        result.append(item)
    if not result:
        raise ValueError("no Q6 calls in this replay")
    return result


def verify_artifacts(plan, fingerprints):
    if plan.get("lowered_sha256") != fingerprints[CALLS]:
        raise ValueError("stale call IR")
    if plan.get("layout_sha256") != fingerprints[LAYOUT]:
        raise ValueError("missing or stale prefill layout")


def capture(run, plan_path, ids):
    if not isinstance(ids, list) or len(ids) < 2 or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("expected a nonempty multi-token prefill")
    if any(os.getenv(name) for name in ("CK_DEBUG_IMPORT_HIDDEN", "CK_V8_FORCE_DECODE_PREFILL")):
        raise ValueError("disable hidden-state injection and decode overrides for a prefill replay")
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if (plan["schema"] != "cke.q6.plan.v1" or plan["advisory_only"] is not True
            or not plan["calibration"].get("profile_sha256") or target() != plan["target"]
            or len(os.sched_getaffinity(0)) != plan["threads"]):
        raise ValueError("expected calibrated plan on the current CPU placement")
    build = ROOT / "build"
    engine = build / "libckernel_engine.so"
    tokenizer = build / "libckernel_tokenizer.so"
    kernel = ROOT / "version/v8/kernel_maps/gemm_nt_q6_k_q8_k.json"
    for path in (engine, build / "q6_plan_dispatch.so", kernel):
        if digest(path) != plan["sha256"][path.name]:
            raise ValueError(f"stale benchmark identity for {path.name}")
    files = [run / name for name in (CALLS, LAYOUT, "lowered_decode_call.json",
             "layout_decode.json", "init_call.json", "weights.bump", "weights_manifest.map")]
    fingerprints = {p.name: sha(p) for p in files}
    verify_artifacts(plan, fingerprints)
    ir = json.loads((run / CALLS).read_text())
    if (ir.get("mode") != "prefill" or ir.get("errors")
            or ir["operations"][-1]["op"] != "logits"
            or json.loads((run / LAYOUT).read_text())["mode"] != "prefill"):
        raise ValueError("expected complete prefill IR and layout")
    config = ir["config"]
    if len(ids) > config["context_length"] or max(ids) >= config["vocab_size"]:
        raise ValueError("tokens outside generated model bounds")
    os.environ.update(CK_NUM_THREADS=str(plan["threads"]), OMP_NUM_THREADS="1")
    ct.CDLL(str(tokenizer), mode=ct.RTLD_GLOBAL)
    if bench._q6_provider_name(engine) != plan["provider"]:
        raise ValueError("changed Q6 provider")
    with tempfile.TemporaryDirectory() as folder:
        source, library, trace = (Path(folder) / name for name in ("model.c", "model.so", "trace.json"))
        subprocess.run([sys.executable, "version/v8/scripts/codegen_v8.py",
                        "--ir", run / "lowered_decode_call.json", "--layout", run / "layout_decode.json",
                        "--prefill", run / CALLS, "--prefill-layout", run / LAYOUT,
                        "--init", run / "init_call.json", "--profile", "--output", source],
                       cwd=ROOT, check=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-fPIC", "-shared", "-DCK_PROFILE=1",
                        "-Iinclude", "-Iversion/v8/include", "-Iversion/v8/src", source,
                        "version/v8/src/ck_parallel_prefill_v8.c", "version/v8/src/ckernel_model_load_v8.c",
                        "-Lbuild", "-lckernel_tokenizer", "-lckernel_engine", "-lm", "-lpthread",
                        f"-Wl,-rpath,{build}", "-o", library], cwd=ROOT, check=True)
        os.environ["CK_PROFILE_JSON"] = str(trace)
        model = ct.CDLL(str(library))
        model.ck_model_init_with_manifest.argtypes = [ct.c_char_p, ct.c_char_p]
        model.ck_model_embed_tokens.argtypes = [ct.POINTER(ct.c_int32), ct.c_int]
        model.ck_model_free.restype = None
        if model.ck_model_init_with_manifest(os.fsencode(run / "weights.bump"),
                                             os.fsencode(run / "weights_manifest.map")):
            raise RuntimeError("model initialization failed")
        model.ck_model_get_logits.restype = ct.POINTER(ct.c_float)
        model.ck_model_get_vocab_size.restype = ct.c_int
        try:
            if model.ck_model_get_vocab_size() != config["vocab_size"]:
                raise ValueError("compiled vocabulary differs from IR")
            if model.ck_model_embed_tokens((ct.c_int32 * len(ids))(*ids), len(ids)):
                raise RuntimeError("generated prefill failed")
            logits = np.ctypeslib.as_array(model.ck_model_get_logits(), (config["vocab_size"],)).copy()
            if not np.isfinite(logits).all():
                raise ValueError("non-finite final logits")
        finally:
            model.ck_model_free()
        data = json.loads(trace.read_text())
        calls = correlate(ir, data, plan, len(ids))
        if any(sha(path) != fingerprints[path.name] for path in files):
            raise ValueError("runtime inputs changed during replay")
        return dict(schema=SCHEMA, phase="prefill", provider=plan["provider"], target=plan["target"],
                    threads=plan["threads"], artifacts=fingerprints, engine_sha256=sha(engine),
                    library_sha256=sha(library), tokenizer_sha256=sha(tokenizer),
                    calibration=plan["calibration"], plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
                    prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    logits_f32le=base64.b64encode(logits.astype("<f4").tobytes()).decode("ascii"),
                    trace=data, calls=calls)


def dashboard(reports):
    lines = ["# Q6 prefill evidence", "",
             "Synthetic row equivalence and generated call timings. Model quality remains unassessed.", "",
             "| CPU | CPUs | Engine SHA | Q6 provider | Calls estimated | Measured Q6 µs | Warm model µs | Noisy probes | Top ID | Max logits Δ vs first | Bytes vs first |",
             "|---|---|---|---|---:|---:|---:|---|---:|---:|---|"]
    baseline = None
    for report in reports:
        key = (report["artifacts"], report["prompt_sha256"], report["phase"])
        if report["schema"] != SCHEMA or (baseline is not None and key != baseline):
            raise ValueError("different workload, layout or call list")
        values = np.frombuffer(base64.b64decode(report["logits_f32le"], validate=True), "<f4")
        if not values.size or not np.isfinite(values).all() or not report["calls"]:
            raise ValueError("missing or non-finite logits")
        if baseline is None:
            reference = values
        if values.shape != reference.shape:
            raise ValueError("different logit counts")
        delta = np.max(np.abs(values.astype(np.float64) - reference))
        match = "equal" if values.tobytes() == reference.tobytes() else "different"
        baseline = key
        calls = report["calls"]
        estimated = [c["estimate_us"] for c in calls if c["estimate_us"] is not None]
        total = f"{sum(estimated):.2f}" if len(estimated) == len(calls) else "unresolved"
        measured = sum(c["measured_us"] for c in calls)
        noisy = ", ".join(report["calibration"]["noisy_probes"]) or "none"
        host = report["target"]
        lines.append(f"| {host['cpu']['model name']} | {host['affinity']} | {report['engine_sha256'][:12]} | {report['provider']} | "
                     f"{len(estimated)}/{len(calls)} | {measured:.2f} | {total} | {noisy} |"
                     f" {values.argmax()} | {delta:.6g} | {match} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    replay = modes.add_parser("capture")
    for option in ("run", "plan", "out"):
        replay.add_argument("--" + option, required=True, type=Path)
    replay.add_argument("--ids", type=int, nargs="+", required=True)
    modes.add_parser("dashboard").add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "dashboard":
        print(dashboard([json.loads(p.read_text()) for p in args.reports]))
    else:
        result = capture(args.run.resolve(), args.plan.resolve(), args.ids)
        with args.out.open("x") as stream:
            json.dump(result, stream, allow_nan=False, indent=2)
