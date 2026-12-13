"""Compare generated C prefill with a local checkpoint or a local completion server."""
import argparse
import hashlib
import importlib.metadata
import http.client
import json
import math
from pathlib import Path
import os
import statistics
import sys
import time
import tempfile
from unittest.mock import patch

from compare_runtime_baseline import fp32_drift_increases
from runtime_operator_trace import capture_trace, layer_drift

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
sys.path.insert(0, str(ROOT / "scripts"))
from validate_submodule_pins import runtime_pin
from compare_first_token_logits_v8 import load_ck_logits, compare_logits, logits_sha256


def verify_server(runtime, pin, info):
    if runtime == "ktransformers":
        # The host can be SGLang. Its version is not the KT kernel revision.
        revision = info.get("kt_kernel_commit")
        if revision != pin["source_sha"]:
            raise ValueError("missing or mismatched kt_kernel_commit in /server_info")
        return {"match": "reported_backend_commit", "backend_commit": revision}
    version = info.get("version")
    if version not in (pin["release"], pin["release"].removeprefix("v")):
        raise ValueError(f"server version {version!r} differs from {pin['release']}")
    revision = info.get("git_commit")
    if revision is not None and revision != pin["source_sha"]:
        raise ValueError("reported server commit differs from pin")
    return {"match": "reported_commit" if revision else "release_only",
            "server_version": version, "server_commit": revision}


def runtime_evidence(args):
    if args.runtime == "pytorch":
        import torch
        pin = runtime_pin(ROOT, "pytorch")
        if torch.version.git_version != pin["source_sha"]:
            raise ValueError(f"PyTorch build {torch.version.git_version} differs from {pin['source_sha']}")
        return {**pin, "match": "reported_commit", "torch": torch.__version__,
                "transformers": importlib.metadata.version("transformers"), "numpy": np.__version__}
    if args.runtime == "local":
        return {"match": "unpinned"}
    pin = runtime_pin(ROOT, args.runtime)
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout)
    try:
        client.request("GET", "/version" if args.runtime == "vllm" else "/server_info")
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"runtime identity HTTP {response.status}")
        return {**pin, **verify_server(args.runtime, pin, json.load(response))}
    finally:
        client.close()


def winner(logits):
    if logits.ndim != 1 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("invalid logits")
    token = int(np.argmax(logits))
    return token, -math.log(float(np.exp(logits.astype(np.float64) - logits[token]).sum()))


def completion_result(response, model, length):
    if response.get("model") != model or response["usage"]["prompt_tokens"] != length:
        raise ValueError("served model or prompt length mismatch")
    choice, = response["choices"]
    scores = choice["logprobs"]
    logp, = scores["token_logprobs"]
    if isinstance(logp, bool) or not math.isfinite(logp) or logp > 0:
        raise ValueError("invalid log probability")
    if "token_ids" in choice:
        token, = choice["token_ids"]
    else:
        name, = scores["tokens"]
        if not name.startswith("token_id:"):
            raise ValueError("need token IDs, text cannot establish token parity")
        token = int(name.removeprefix("token_id:"))
    if type(token) is not int or token < 0:
        raise ValueError("invalid token ID")
    return token, float(logp)


def local_completion(args, tokens):
    payload = dict(model=args.model, prompt=tokens, max_tokens=1, temperature=0,
                   logprobs=1, stream=False)
    if args.runtime in ("vllm", "sglang", "ktransformers"):
        payload["return_token_ids"] = True
    if args.runtime == "vllm":
        payload.update(return_tokens_as_token_ids=True, add_special_tokens=False)
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout)
    try:
        client.request("POST", "/v1/completions", json.dumps(payload),
                       {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"completion HTTP {response.status}")
        data = json.load(response)
        prompt = data["choices"][0].get("prompt_token_ids")
        if prompt is not None and prompt != tokens:
            raise ValueError("server changed prompt IDs")
        return completion_result(data, args.model, len(tokens))
    finally:
        client.close()


def torch_reference(args):
    import torch
    from transformers import AutoModelForCausalLM
    path = Path(args.model).resolve(strict=True)
    kwargs = {"gguf_file": path.name} if path.suffix == ".gguf" else {}
    model, info = AutoModelForCausalLM.from_pretrained(
        path.parent if kwargs else path, local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, output_loading_info=True, **kwargs)
    for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"checkpoint {key}: {str(info[key])[:240]}")
    model.eval()

    projection = {"logits_to_keep": 1} if args.last_token_only else {}

    @torch.inference_mode()
    def run(tokens):
        result = model(input_ids=torch.tensor([tokens]), use_cache=False, **projection)
        if args.last_token_only and result.logits.shape[:2] != (1, 1):
            raise ValueError("reference ignored logits_to_keep=1")
        return result.logits[0, -1].float().cpu().numpy().copy()
    return run, model


def measure(fn, tokens, repeats):
    def sample():
        start = time.perf_counter_ns()
        result = fn(tokens)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        signature = logits_sha256(result) if isinstance(result, np.ndarray) else result
        return result, signature, elapsed

    result, signature, _ = sample()
    times = []
    for _ in range(repeats):
        _, current, elapsed = sample()
        if current != signature:
            raise ValueError("nondeterministic output on identical tokens")
        times.append(elapsed)
    return result, dict(samples_ms=times, median_ms=statistics.median(times))


def compare(ck, external, args):
    token, logp = winner(ck)
    row = {"ck_token": token, "ck_logits_sha256": logits_sha256(ck)}
    if isinstance(external, np.ndarray):
        other, score = winner(external)
        comparison = compare_logits(ck, external, 10)
        idx = int(np.argmax(np.abs(ck.astype(np.float64) - external)))
        row["worst_logit"] = dict(token=idx, ck=float(ck[idx]), reference=float(external[idx]))
        row.update(max_abs=comparison["max_abs_diff"], rmse=comparison["rmse"],
                   overlap=comparison["topk_overlap_ratio"], reference_logits_sha256=logits_sha256(external))
    else:
        other, score = external
    delta = abs(score - logp)
    row.update(reference_token=other, logprob_delta=delta,
               passed=token == other and delta <= args.max_logprob_delta
               and ("max_abs" not in row or row["max_abs"] <= args.max_abs))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ck-dir", type=Path, required=True)
    parser.add_argument("--runtime", choices=["pytorch", "vllm", "sglang", "ktransformers", "local"], required=True)
    parser.add_argument("--model", required=True, help="Local checkpoint path or exact served model ID")
    parser.add_argument("--port", type=int)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--tokens", type=Path, required=True, help="JSON array of explicit token IDs")
    parser.add_argument("--lengths", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-logprob-delta", type=float, required=True)
    parser.add_argument("--max-abs", type=float, help="Required for full-logit PyTorch comparisons")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, help="Separate profiled replay, shared server trace directory")
    parser.add_argument("--layer-max-abs", type=float, help="Check last-token decoder block boundaries")
    parser.add_argument("--probe", action="append", default=[], metavar="CK_EXPORT=TORCH_MODULE",
                        help="Also compare a token-major export with a decoder submodule output")
    parser.add_argument("--last-token-only", action="store_true",
                        help="Require PyTorch to project a single vocabulary row")
    parser.add_argument("--fp32-drift-baseline", type=Path, help="Require no per-case or boundary regression against a PyTorch report")
    args = parser.parse_args()
    if args.fp32_drift_baseline and (args.runtime != "pytorch" or args.fp32_drift_baseline.resolve() == args.output.resolve()):
        parser.error("--fp32-drift-baseline requires PyTorch and a separate output path")
    if args.last_token_only and args.runtime != "pytorch":
        parser.error("--last-token-only requires PyTorch")
    if args.probe and args.layer_max_abs is None:
        parser.error("--probe requires --layer-max-abs")
    if args.trace_dir and args.runtime == "local":
        parser.error("profiling requires a named runtime")
    if args.layer_max_abs is not None and (args.runtime != "pytorch" or
            not math.isfinite(args.layer_max_abs) or args.layer_max_abs < 0):
        parser.error("layer checks require PyTorch and a finite nonnegative budget")
    full = args.runtime == "pytorch"
    if full != (args.max_abs is not None) or (not full and not args.port):
        parser.error("provide --max-abs for PyTorch or --port for a local server")
    for value in [args.max_logprob_delta, args.max_abs or 0]:
        if not math.isfinite(value) or value < 0:
            parser.error("thresholds must be finite and nonnegative")
    tokens = json.loads(args.tokens.read_text())
    config = json.loads((args.ck_dir / "weights_manifest.json").read_text())["config"]
    if args.output.exists() and not args.output.is_file():
        parser.error("output must be a file")
    if (not isinstance(tokens, list) or not tokens or args.repeats < 2 or
            any(type(i) is not int or not 0 <= i < config["vocab_size"] for i in tokens) or
            min(args.lengths) <= 0 or max(args.lengths) > min(len(tokens), config["context_length"])):
        parser.error("invalid tokens, prefix lengths or repeat count")
    report = dict(schema=1, ck_threads=os.getenv("CK_NUM_THREADS"), runtime=args.runtime, model=args.model, ck_dir=str(args.ck_dir), status="fail",
                  scope="full_logits" if full else "winner_and_logprob",
                  max_abs=args.max_abs, max_logprob_delta=args.max_logprob_delta, cases=[])
    try:
        report["runtime_evidence"] = runtime_evidence(args)
        for file in ("weights_manifest.json", "libmodel.so"):
            report[file + "_sha256"] = hashlib.sha256((args.ck_dir / file).read_bytes()).hexdigest()
        if full:
            reference, model = torch_reference(args)
            report["reference_projection"] = "logits_to_keep=1" if args.last_token_only else "model_default"
        else:
            def reference(ids):
                return local_completion(args, ids)
        for length in args.lengths:
            ids = tokens[:length]
            case = dict(length=length, token_sha256=hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest())
            report["cases"].append(case)
            def capture(t):
                result = load_ck_logits(args.ck_dir, t)
                case["prefill_policy"] = result["prefill_policy"]
                return result["logits"]

            ck, case["ck_replay"] = measure(capture, ids, args.repeats)
            other, case["reference"] = measure(reference, ids, args.repeats)
            case.update(compare(ck, other, args))
            if args.layer_max_abs is not None:
                report["layer_max_abs"] = args.layer_max_abs
                with tempfile.TemporaryDirectory() as folder:
                    with patch.dict(os.environ, CK_DEBUG_EXPORT_HIDDEN=folder):
                        if not np.array_equal(capture(ids), ck):
                            raise ValueError("CK boundary export changed the logits")
                    drift = layer_drift(model, reference, ids, other, Path(folder), args.layer_max_abs, args.probe,
                                        policy=case["prefill_policy"])
                case["decoder_drift"] = drift
                case["passed"] &= drift["first_over_budget"] is None
            if args.trace_dir:
                case["reference_traces"] = capture_trace(args, reference, ids, other)
            print(f"length={length} winner={case['ck_token']}/{case['reference_token']} "
                  f"logprob_delta={case['logprob_delta']:.6g} passed={case['passed']}")
        if runtime_evidence(args) != report["runtime_evidence"]:
            raise ValueError("runtime identity changed during replay")
        if args.fp32_drift_baseline:
            report["fp32_drift_increases"] = fp32_drift_increases(json.loads(args.fp32_drift_baseline.read_text()), report)
            print(f"fp32_drift_increases={len(report['fp32_drift_increases'])}")
        if not report.get("fp32_drift_increases") and all(c["passed"] for c in report["cases"]):
            report["status"] = "pass"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(report["error"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(report["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
