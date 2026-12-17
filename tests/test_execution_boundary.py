"""Exercise the PR gate against real Git revisions without running model code."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_execution_boundary as gate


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
