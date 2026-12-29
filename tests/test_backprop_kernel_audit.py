"""Check dtype accounting, reviewed numerical evidence and scoped verification."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import backprop_kernel_audit as audit


class BackpropAuditTests(unittest.TestCase):
    def test_mixed_roles(self):
        row = audit.formats({"quant": {"weight": "q5_1|Q5_1|i8", "activation": "bf16"},
                             "outputs": [{"dtype": "F16"}, {"dtype": "fp16"}]})
        self.assertEqual(row["weight"], ["INT8", "Q5_1"])
        self.assertEqual(set(audit.group([row], "any")), {"INT8", "Q5_1", "BF16", "FP16"})
        self.assertEqual(audit.group([row], "output"), {"FP16": [row]})
        row["weight"] = ["BF16"]
        self.assertEqual(audit.group([row], "any")["BF16"], [row])

    def test_explicit_rewrite_and_exclusion(self):
        rules = dict(training_provider_rules={}, bf16_projection_rewrites={"dense": "projection"},
                     non_differentiable_providers={"index": "discrete"})
        for name, status in [("dense", "bound"), ("index", "excluded"), ("other", "review")]:
            self.assertEqual(audit.binding({"id": name}, rules)[0], status)

    def test_current_report_and_missing_measurements(self):
        with mock.patch.object(audit.oracles.runner, "_repository_commit", return_value="head"):
            _, _, rows = audit.collect({})
            totals = audit.counts(rows)
            self.assertEqual(totals["infer"], totals["bound"] + totals["review"] + totals["excl"])
            self.assertEqual(totals["verify"], totals["bwd"])
            row = next(r for r in rows if r["id"] == "gradient_accumulate_f32")
            case = dict(case_id=row["oracle"]["cases"][0], status="pass",
                        metadata=dict(symbol=row["symbol"], oracle="numpy"), c_time_us=4,
                        evidence_kind="numerical_and_performance", tolerance=1e-5, max_diff=0)
            run = dict(execution_kind="make", execution_id="test-provider-matrix",
                       status="pass", sub_tests=[case])
            report = dict(run_identity=dict(repository_commit="head"), results=[run])
            _, _, current = audit.collect(report)
            self.assertEqual(audit.counts(current)["passed"], 1)
            self.assertEqual(audit.counts(current)["timed"], 1)
            passed = next(r for r in current if r["samples"])
            for change in [dict(c_time_us=float("nan")), dict(c_time_us=-1),
                           dict(max_diff=2), dict(metadata={}), dict(status="skip"),
                           dict(case_id="other"), dict(evidence_kind="test_execution")]:
                with self.subTest(change=change):
                    run["sub_tests"] = [{**case, **change}]
                    self.assertFalse(audit.timings(passed, report))
            run["sub_tests"] = [case]
            report["run_identity"]["repository_commit"] = "old"
            _, _, stale = audit.collect(report)
            self.assertEqual(audit.counts(stale)["passed"], 0)
            self.assertEqual(audit.counts(stale)["timed"], 0)

    def test_verification_fails_without_evidence(self):
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            args = ["audit", "--out", out, "--dtype", "q5_1", "--role", "weight", "--verify"]
            with mock.patch("sys.argv", args), mock.patch.object(audit, "verify", return_value=({}, 0)):
                self.assertEqual(audit.main(), 1)
            result = json.loads((Path(out) / "audit.json").read_text())
            self.assertGreater(result["totals"]["verify"], 0)
            self.assertTrue(all("Q5_1" in r["weight"] for r in result["providers"]))
            self.assertTrue((Path(out) / "providers.csv").is_file())

    def test_scoped_runner_rejects_unknown_and_mixed_modes(self):
        for extra in (["missing"], ["gradient_scale_f32", "--reviewed-oracles"],
                      ["gradient_scale_f32", "--no-fail"]):
            argv = ["runner", "--json", "unused", "--oracle-providers", *extra]
            with mock.patch("sys.argv", argv), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                audit.oracles.runner.main()
            self.assertEqual(error.exception.code, 2)

    def test_training_goal_excludes_discrete_and_optimizer_steps(self):
        _, _, rows = audit.collect({})
        eligible = [r for r in rows if r["train"] and r["training_binding"] != "excluded"]
        excluded = {r["id"] for r in rows if r["training_binding"] == "excluded"}
        self.assertTrue({"adamw_update_f32", "muon_prepare_f32",
                         "expand_group_row_indices_checked_i32"} <= excluded)
        goal = audit.training_goal(rows)
        self.assertEqual(goal["eligible"], len(eligible))
        self.assertEqual(goal["missing"], sum(r["unsupported"] for r in eligible))
        self.assertEqual(goal["bound"] + goal["missing"], goal["eligible"])
        self.assertIsNone(audit.training_goal([])["percent"])
        for row in rows:
            if row["review_peers"]:
                self.assertEqual(row["binding"], "review")
                self.assertNotIn(row["id"], row["review_peers"])
                self.assertIn("review", row["actions"])

    def test_strict_target_and_independent_queues(self):
        _, _, rows = audit.collect({})
        paired = next(r for r in rows if r["training_binding"] == "bound")
        gap = dict(paired, id="unbound", training_binding="review", actions=["bind"])
        discrete = next(r for r in rows if r["training_binding"] == "excluded")
        pending = next(r for r in rows if r["backward"])
        measured = dict(pending, id="measured", samples=[{"case": "one", "us": 3}],
                        evidence="pass", actions=["profile"])
        waiting = dict(pending, id="untimed", evidence="pass", actions=["benchmark"])
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            args = ["audit", "--out", out, "--require-training-coverage"]
            for selection, code in [([discrete], 1), ([paired, discrete, pending], 0),
                                    ([paired, gap, pending, measured, waiting], 1)]:
                with mock.patch("sys.argv", args), mock.patch.object(
                        audit, "collect", return_value=("head", "digest", selection)):
                    self.assertEqual(audit.main(), code)
            plan = json.loads((Path(out) / "audit.json").read_text())["roadmap"]
            self.assertEqual(plan["training"]["percent"], 50)
            self.assertEqual(plan["training_gaps"], ["unbound"])
            self.assertEqual(plan["profile"], ["measured"])
            self.assertEqual(plan["benchmark"], ["untimed"])
            for name in ("training-gaps", "inference-review", "backward-performance"):
                self.assertTrue((Path(out) / f"{name}.csv").is_file())
