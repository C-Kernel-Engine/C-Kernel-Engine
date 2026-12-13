"""No model required for runtime verdict and completion protocol tests."""
import argparse
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_runtime_prefill_v8 as gate


def response():
    return {"model": "fixture", "usage": {"prompt_tokens": 2},
            "choices": [{"logprobs": {"token_logprobs": [-0.25], "tokens": ["token_id:7"]}}]}


class RuntimePrefillTests(unittest.TestCase):
    def test_release_and_backend_identity(self):
        pin = {"source_sha": "a" * 40, "release": "v1.2.3"}
        for name in ("vllm", "sglang"):
            with self.assertRaises(ValueError):
                gate.verify_server(name, pin, {"version": "1.2.4"})
            with self.assertRaises(ValueError):
                gate.verify_server(name, pin, {"version": "1.2.3", "git_commit": "b" * 40})
            self.assertEqual(gate.verify_server(name, pin, {"version": "1.2.3"})["match"], "release_only")
        with self.assertRaises(ValueError):
            gate.verify_server("ktransformers", pin, {"version": "1.2.3"})
        result = gate.verify_server("ktransformers", pin, {"kt_kernel_commit": pin["source_sha"]})
        self.assertEqual(result["match"], "reported_backend_commit")

    def test_empty_directory_cannot_impersonate_checkout(self):
        from tempfile import TemporaryDirectory
        import validate_submodule_pins as pins
        with TemporaryDirectory() as tmp, patch.object(pins, "pinned_gitlink_sha", return_value="a"*40):
            (Path(tmp) / "empty").mkdir()
            self.assertFalse(pins.validate_submodule(Path(tmp), "HEAD", {"path": "empty"}, False)[0])

    def test_release_pin_checks_peeled_commit(self):
        import validate_submodule_pins as pins
        with patch.object(pins, "run") as remote:
            remote.return_value.stdout = "tag refs/tags/v1.2.3\nactual refs/tags/v1.2.3^{}\n"
            self.assertEqual(pins.release_sha("url", "v1.2.3"), "actual")
            with patch.object(pins, "pinned_gitlink_sha", return_value="different"):
                ok, _ = pins.validate_submodule(Path("."), "HEAD",
                    {"release": "v1.2.3", "path": "runtime", "url": "url"}, True)
                self.assertFalse(ok)

    def test_local_protocol(self):
        for name in ("vllm", "sglang", "ktransformers", "local"):
            with self.subTest(name=name), patch.object(gate.http.client, "HTTPConnection") as http:
                args = argparse.Namespace(runtime=name, port=1234, timeout=5, model="fixture")
                client = http.return_value
                reply = client.getresponse.return_value
                reply.status = 200
                data = response()
                if name != "vllm":
                    data["choices"][0]["token_ids"] = [7]
                reply.read.return_value = json.dumps(data).encode()
                self.assertEqual(gate.local_completion(args, [5, 9]), (7, -0.25))
                self.assertEqual(json.loads(client.request.call_args.args[2])["prompt"], [5, 9])
                client.close.assert_called_once()

    def test_reject_ambiguous_or_nonfinite_results(self):
        for key, value in (("tokens", ["hello"]), ("token_logprobs", [float("nan")]),
                           ("token_logprobs", [0.5]), ("tokens", ["token_id:-3"])):
            data = response()
            data["choices"][0]["logprobs"][key] = value
            with self.assertRaises(ValueError):
                gate.completion_result(data, "fixture", 2)
        for model, length in (("wrong", 2), ("fixture", 3)):
            with self.assertRaises(ValueError):
                gate.completion_result(response(), model, length)

    def test_reject_drift(self):
        args = argparse.Namespace(max_abs=0.001, max_logprob_delta=0.01)
        logits = np.arange(12, dtype=np.float32)
        self.assertTrue(gate.compare(logits, logits.copy(), args)["passed"])
        self.assertFalse(gate.compare(logits, logits + 1, args)["passed"])
        self.assertFalse(gate.compare(logits, (11, -2.0), args)["passed"])
        self.assertFalse(gate.compare(logits, (10, gate.winner(logits)[1]), args)["passed"])
        with self.assertRaises(ValueError):
            gate.compare(logits, logits[1:], args)
        with self.assertRaises(ValueError):
            gate.winner(np.array([np.nan]))

    def test_reject_nondeterminism(self):
        values = iter([(2, -0.3), (2, -0.3), (3, -0.3)])
        with self.assertRaisesRegex(ValueError, "nondeterministic"):
            gate.measure(lambda ids: next(values), [1, 2], 2)


class RuntimeTraceTests(unittest.TestCase):
    def test_loopback_profile_protocol_and_cleanup(self):
        import gzip
        import http.server
        import tempfile
        import threading
        import runtime_operator_trace as trace

        requests = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, data))
                if self.path == "/stop_profile":
                    prefix = requests[-2][1]["profile_prefix"]
                    event = dict(ph="X", cat="cpu_op", name="aten::cat", dur=2.5,
                                 args={"Input Dims": [[[1, 4], [1, 4]], []]})
                    with gzip.open(folder / (prefix + ".trace.json.gz"), "wt") as out:
                        json.dump({"traceEvents": [event, event]}, out)
                self.send_response(200)
                self.end_headers()

        with tempfile.TemporaryDirectory() as tmp, http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
            folder = Path(tmp)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                for runtime in ("vllm", "sglang", "ktransformers"):
                    args = argparse.Namespace(trace_dir=folder, runtime=runtime,
                                              port=server.server_port, timeout=3)
                    result, = trace.capture_trace(args, lambda _: (7, -0.25), [1, 3], (7, -0.25))
                    self.assertEqual(result["operators"][0]["inclusive_cpu_us"], 5)
                    self.assertEqual(requests[-2][0], "/start_profile")
                    self.assertEqual(requests[-2][1].get("record_shapes", False), runtime != "vllm")
                with self.assertRaises(ZeroDivisionError):
                    trace.capture_trace(args, lambda _: 1 / 0, [1], (7, -0.25))
                self.assertEqual(requests[-1][0], "/stop_profile")
                with self.assertRaisesRegex(ValueError, "changed"):
                    trace.capture_trace(args, lambda _: (9, -0.25), [1], (7, -0.25))
            finally:
                server.shutdown()
                worker.join()

    def test_invalid_and_stale_traces(self):
        import tempfile
        import runtime_operator_trace as trace
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.trace.json"
            args = argparse.Namespace(runtime="vllm", trace_dir=Path(tmp))
            for dims, duration in [([], 1), ([[1, -2]], 1), ([[1, 2]], float("nan"))]:
                path.write_text(json.dumps(dict(traceEvents=[dict(ph="X", cat="cpu_op", name="mm",
                    dur=duration, args={"Input Dims": dims})])))
                with self.assertRaises(ValueError):
                    trace.summarize(path)
            with patch.object(trace, "control"), self.assertRaisesRegex(ValueError, "missing fresh"):
                trace.capture_trace(args, lambda _: (7, -0.25), [1], (7, -0.25))

    def test_layer_drift_localizes_first_failure_and_removes_hooks(self):
        import tempfile
        import torch
        from types import SimpleNamespace
        from runtime_operator_trace import layer_drift

        layer = torch.nn.Sequential(torch.nn.Identity())
        model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        x = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
        def run(ids):
            return layer(x).numpy()

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            prefix = "tok_0000_layer_000_"
            x.numpy().tofile(folder / (prefix + "layer_input.f32"))
            last = x.numpy()[0, -1]
            (last + 1).tofile(folder / (prefix + "inner_last.f32"))
            (last + 2).tofile(folder / (prefix + "layer_out_last.f32"))
            args = model, run, [1, 2], x.numpy(), folder, 0.1
            report = layer_drift(*args, ["inner_last=0"])
            self.assertEqual(report["first_over_budget"]["checkpoint"], "inner_last")
            self.assertEqual(len(report["boundaries"]), 3)
            with self.assertRaises(AttributeError):
                layer_drift(*args, ["inner_last=missing"])
            self.assertFalse(layer._forward_pre_hooks)
            self.assertFalse(layer._forward_hooks)
            self.assertFalse(layer[0]._forward_hooks)
            np.array([0], dtype=np.float32).tofile(folder / (prefix + "layer_input.f32"))
            with self.assertRaisesRegex(ValueError, "unexpected shape"):
                layer_drift(*args)

    def test_sequential_final_token_and_missing_in_both_runs(self):
        import tempfile
        from runtime_operator_trace import compare_captures, read_boundary
        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "first", Path(tmp) / "second"
            name = "tok_0001_layer_000_q_proj.f32"
            for folder in (left, right):
                folder.mkdir()
                for token in (0, 1):
                    for key in ("layer_input", "layer_out", "q_proj"):
                        np.array([token, token + 1], np.float32).tofile(
                            folder / f"tok_{token:04d}_layer_000_{key}.f32")
            args = left, right, "sequential_decode", 2, 1, 2, ["q_proj"]
            self.assertEqual(compare_captures(*args)["exports"], 6)
            np.testing.assert_array_equal(read_boundary(left, "sequential_decode", 2, 0,
                                                        "layer_out_last", 2), [1, 2])
            with self.assertRaises(ValueError):
                read_boundary(left, "batched", 2, 0, "layer_out_last", 2)
            for value, reason in [(3, "element 1"), (float("inf"), "finite")]:
                np.array([1, value], np.float32).tofile(right / name)
                with self.assertRaisesRegex(ValueError, reason):
                    compare_captures(*args)
            for folder in (left, right):
                (folder / name).unlink()
            with self.assertRaisesRegex(ValueError, "missing expected export"):
                compare_captures(*args)


class RuntimeBaselineTests(unittest.TestCase):
    def setUp(self):
        import copy
        boundary = dict(layer=0, checkpoint="q_proj", module="self_attn.q_proj",
                        width=1024, max_abs=0.05, rmse=0.01)
        cases = [dict(length=n, token_sha256=str(n), prefill_policy="batched",
                      reference_logits_sha256=str(n), reference_token=7, ck_token=7,
                      rmse=rmse, max_abs=4, overlap=1.0, logprob_delta=0.005,
                      decoder_drift=dict(boundaries=[boundary.copy()]))
                 for n, rmse in [(4, 0.499), (16, 2.258)]]
        self.old = dict(schema=1, runtime="pytorch", runtime_evidence={"source_sha": "a"},
                        scope="full_logits", reference_projection="logits_to_keep=1",
                        ck_threads="6", max_abs=5, max_logprob_delta=0.01,
                        layer_max_abs=0.1, cases=cases, status="pass")
        self.old["weights_manifest.json_sha256"] = "weights"
        self.new = copy.deepcopy(self.old)

    def test_improved_mean_cannot_hide_prefix_or_boundary_regression(self):
        self.assertEqual(gate.fp32_drift_increases(self.old, self.new), [])
        short, long = self.new["cases"]
        short["rmse"], long["rmse"] = 0.751, 0.835
        long["decoder_drift"]["boundaries"][0]["max_abs"] = 0.06
        rows = gate.fp32_drift_increases(self.old, self.new)
        self.assertEqual([(r["length"], r["metric"]) for r in rows], [(4, "rmse"), (16, "max_abs")])
        self.assertEqual(rows[1]["checkpoint"], "q_proj")
        short["overlap"] = 0.9
        short["ck_token"] = 1
        self.assertEqual({r["metric"] for r in gate.fp32_drift_increases(self.old, self.new)},
                         {"winner", "rmse", "overlap", "max_abs"})

    def test_incomparable_reports_cannot_pass(self):
        import copy
        for mutate in [lambda r: r["cases"].pop(),
                       lambda r: r["cases"].append(r["cases"][0]),
                       lambda r: r.update(max_abs=9),
                       lambda r: r["cases"][0].update(reference_logits_sha256="changed"),
                       lambda r: r["cases"][0].update(rmse=float("nan")),
                       lambda r: r["cases"][0]["decoder_drift"]["boundaries"].clear()]:
            new = copy.deepcopy(self.old)
            mutate(new)
            with self.assertRaises(ValueError):
                gate.fp32_drift_increases(self.old, new)

    def test_unrelated_variant_requires_identical_ck_bits(self):
        from compare_runtime_baseline import unchanged_outputs
        for report in (self.old, self.new):
            for case in report["cases"]:
                case["ck_logits_sha256"] = "a" * 64
        self.new["cases"][0]["rmse"] = 0.01
        self.assertEqual(unchanged_outputs(self.old, self.new), [])
        self.new["cases"][0]["ck_logits_sha256"] = "b" * 64
        change, = unchanged_outputs(self.old, self.new)
        self.assertEqual(change["length"], 4)
        self.new["weights_manifest.json_sha256"] = "other-precision"
        with self.assertRaisesRegex(ValueError, "changed CKE contract"):
            unchanged_outputs(self.old, self.new)
