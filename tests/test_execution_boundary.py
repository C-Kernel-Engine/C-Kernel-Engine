"""Exercise the PR gate against real Git revisions without running model code."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_execution_boundary as gate
from scripts.audit_model_runtime_dependencies import local_candidate_imports


def partial():
    return {
        "model": "example",
        "capability": "caption",
        "stages": ["encode", "decode"],
        "status": "partial",
        "remaining": "Decoder still uses an external target",
    }


def complete():
    row = partial()
    del row["remaining"]
    row["status"] = "generated-e2e"
    row["evidence"] = {
        "candidate_sources": ["model.c"],
        "source_commit": "a" * 40,
        "artifact_kind": "real_model",
        "artifact_sha256": "b" * 64,
        "oracle": "reference",
        "oracle_only": True,
        "precision": "bf16",
        "reproduce": "run test",
        "output_boundary": "caption ids",
        "compared": 7,
        "parity_passed": True,
        "host_math": [],
        "fallbacks": [],
        "skipped_ops": [],
        "execution": {
            k: {
                "entry": "ck_" + k,
                "generated_c_sha256": "c" * 64,
                "calls": 1,
                "failure_propagated": True,
                "native": dict(status="pass", providers=["linear"], isolated=True, entry="ck_" + k,
                               generated_c_sha256="c" * 64, library_sha256="d" * 64,
                               failure_propagated=True),
                "planned": {"linear": 2},
                "observed": {"linear": 2},
            }
            for k in row["stages"]
        },
    }
    return row


class ExecutionTest(unittest.TestCase):
    def test_stage_coverage_and_ownership(self):
        gate.check_record(complete(), partial(), {"linear"})
        for field, value in [
            ("artifact_kind", "synthetic_fixture"),
            ("oracle_only", False),
            ("fallbacks", ["pytorch"]),
            ("host_math", ["argmax"]),
            ("skipped_ops", ["loss"]),
            ("parity_passed", False),
            ("compared", True),
            ("execution", {}),
        ]:
            row = complete()
            row["evidence"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                gate.check_record(row, partial(), {"linear"})
        for key, value in [
            ("native", {}),
            ("planned", {"unknown": 2}),
            ("calls", 0),
            ("observed", {"linear": 1}),
            ("observed", {"linear": True}),
            ("failure_propagated", False),
            ("generated_c_sha256", "missing"),
        ]:
            row = complete()
            row["evidence"]["execution"]["decode"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.check_record(row, partial(), {"linear"})

    def test_registry_external_ownership(self):
        providers = gate.native_providers({"kernels": [
            {"id": "linear", "runtime_dependencies": ["blas"]},
            {"id": "attention", "constraints": {"external_runtime": "vendor"}},
            {"id": "fft", "operation_interface": "fft.external_lp64.v1"},
            {"id": "native_pytorch_rounding"},
        ]})
        self.assertEqual(providers, {"native_pytorch_rounding"})
        with self.assertRaisesRegex(ValueError, "provider counts"):
            gate.check_record(complete(), partial(), providers)

    def test_local_untracked_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = root / "anything.py"
            runner.write_text("from projection import apply")
            (root / "projection.py").write_text("from torch import matmul")
            self.assertEqual(local_candidate_imports(root, [runner]), {"projection.py": ["torch"]})

    def test_separate_oracle_and_transitive_dependencies(self):
        sources = {
            "runner.py": "from engine import forward",
            "engine/__init__.py": "from .stage import forward",
            "engine/stage.py": "from .. import helpers",
            "helpers.py": "import importlib; importlib.import_module('jax.numpy')",
            "oracle.py": "import torch",
        }
        self.assertEqual(gate.candidate_imports(["runner.py"], sources, sources.get),
                         {"helpers.py": ["jax"]})
        sources["helpers.py"] = "import ctypes"
        self.assertEqual(gate.candidate_imports(["runner.py"], sources, sources.get), {})

    def test_no_switch_or_scope_reduction(self):
        gate.check_record(dict(partial(), model="second"), complete(), set())
        for update in (
            {"model": "second"},
            {"capability": "other"},
            {"stages": ["decode"]},
            {"remaining": ""},
            {"stages": ["decode", "decode"]},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                gate.check_record(dict(partial(), **update), partial(), set())

    def test_git_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def git(*args):
                return subprocess.check_output(["git", "-C", tmp, *args])

            git("init", "-q")

            def commit():
                git("add", ".")
                git(
                    "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "test"
                )
                return git("rev-parse", "HEAD").decode().strip()

            reg = root / gate.REGISTRY
            reg.parent.mkdir(parents=True)
            reg.write_text(json.dumps({"kernels": [{"id": "linear"}]}))
            path = root / gate.DIRECTORY / "caption.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(partial()))
            base = commit()
            source = root / "model.c"
            source.write_text("model")
            revision = commit()
            with patch.object(gate, "git", git):
                for body in (
                    "",
                    "<!-- Execution: partial caption -->",
                    "Execution: partial caption\nExecution: partial caption",
                    "Execution: generated-e2e caption",
                    "Execution: partial unknown",
                ):
                    with self.subTest(body=body), self.assertRaises(ValueError):
                        gate.check(body, base, revision)
                gate.check("Execution: partial caption", base, revision)
                gate.check("Execution: infrastructure shared helper maintenance", base, revision)
                runner = root / "benchmarks" / "arbitrary" / "run.py"
                runner.parent.mkdir(parents=True)
                runner.write_text("from torch import stack")
                mixed = commit()
                with self.assertRaisesRegex(ValueError, "torch"):
                    gate.check("Execution: infrastructure shared helper maintenance", base, mixed)
                gate.check("Execution: partial caption", base, mixed)
                with self.assertRaisesRegex(ValueError, "torch"):
                    gate.verify_candidates(mixed, ["benchmarks/arbitrary/run.py"])
                runner.unlink()
                duplicate = path.with_name("other.json")
                duplicate.write_text(json.dumps(dict(partial(), model="second")))
                with self.assertRaisesRegex(ValueError, "continue unfinished"):
                    gate.check("Execution: partial other", base, commit())
                duplicate.unlink()
                final = complete()
                final["evidence"]["source_commit"] = revision
                path.write_text(json.dumps(final))
                head = commit()
                claim = "Execution: generated-e2e caption"
                gate.check(claim, base, head)
                source.write_text("changed")
                with self.assertRaisesRegex(ValueError, "code changed"):
                    gate.check(claim, base, commit())
                path.unlink()
                with self.assertRaises(ValueError):
                    gate.check("Execution: infrastructure unrelated maintenance", base, commit())

    def test_link_migration_cannot_change_capability(self):
        path = gate.DIRECTORY + "old.json"

        def committed(command, *args):
            if command == "diff":
                return (path + "\0").encode()
            if command == "ls-tree":
                return b"100644 blob id"
            raise AssertionError(command)

        body = "Execution: infrastructure attach circuit identifiers"
        before = partial()
        linked = dict(before, circuit="tiny", related_circuits=["vision/test"])
        with patch.object(gate, "git", committed):
            with patch.object(gate, "read", side_effect=[before, linked]):
                gate.check(body, "base", "head")
            for prev, current in [(linked, dict(linked, circuit="other")),
                                  (before, dict(linked, status="generated-e2e")),
                                  (before, dict(linked, remaining="hidden")),
                                  (before, dict(linked, stages=["encode"])),
                                  (before, dict(linked, evidence={}))]:
                with patch.object(gate, "read", side_effect=[prev, current]), self.assertRaises(ValueError):
                    gate.check(body, "base", "head")
