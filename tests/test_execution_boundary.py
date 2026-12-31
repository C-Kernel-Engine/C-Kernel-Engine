"""Exercise the PR gate against real Git revisions without running model code."""

import os
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from version.v8.scripts import audit_dsl_policy_v8 as audit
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


CIRCUIT = "version/v8/circuits/requests/example.json"
SOURCE = b'{"name":"example","request":{"body":[{"stage":"encode"},{"stage":"decode"}]}}'


def composition():
    edge = dict(tensor="hidden", dtype="fp32", shape=[2], numel=2)
    ir = dict(
        tensors={"hidden": dict(edge, kind="activation")},
        ops=[
            dict(op="encode", phase="forward", dataflow=dict(inputs={}, outputs=dict(y=edge))),
            dict(
                op="decode",
                phase="forward",
                dataflow=dict(inputs=dict(x=edge), outputs=dict(y=dict(tensor="ids"))),
            ),
        ],
    )
    return dict(
        ir=ir,
        boundaries=[dict(producer="encode", consumer="decode", tensor="hidden")],
        output="ids",
        codegen_report=dict(skipped_ops=[]),
        generated_composition=dict(
            mode="inference",
            structural="PASS",
            execution="PASS",
            numerical_parity="PASS",
            export_reload="PASS",
            host_component_handoff=False,
        ),
    )


def complete():
    row = partial()
    del row["remaining"]
    row["status"] = "generated-e2e"
    row["evidence"] = {
        "request": dict(
            composition=composition(),
            circuit=CIRCUIT,
            circuit_sha256=hashlib.sha256(SOURCE).hexdigest(),
            entry="generated_request",
            generated_c_sha256="e" * 64,
            library_sha256="f" * 64,
            calls=1,
            failure_propagated=True,
            stage_calls={"encode": 1, "decode": 1},
        ),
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
                "native": dict(
                    status="pass",
                    providers=["linear"],
                    isolated=True,
                    entry="ck_" + k,
                    generated_c_sha256="c" * 64,
                    library_sha256="d" * 64,
                    failure_propagated=True,
                ),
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
            ("request", {}),
            ("request", dict(complete()["evidence"]["request"], stage_calls={"encode": 1})),
            ("request", dict(complete()["evidence"]["request"], failure_propagated=False)),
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

    def test_host_handoff_or_disconnected_ir_blocks_completion(self):
        for change in ("host", "missing", "dead"):
            row = complete()
            proof = row["evidence"]["request"]["composition"]
            if change == "host":
                proof["generated_composition"]["host_component_handoff"] = True
            if change == "missing":
                proof["boundaries"] = []
            if change == "dead":
                proof["ir"]["ops"][1]["dataflow"]["inputs"] = {}
            with self.subTest(change=change), self.assertRaises(ValueError):
                gate.check_record(row, partial(), {"linear"})

    def test_registry_external_ownership(self):
        providers = gate.native_providers(
            {
                "kernels": [
                    {"id": "linear", "runtime_dependencies": ["blas"]},
                    {"id": "attention", "constraints": {"external_runtime": "vendor"}},
                    {"id": "fft", "operation_interface": "fft.external_lp64.v1"},
                    {"id": "native_pytorch_rounding"},
                ]
            }
        )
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
        self.assertEqual(
            gate.candidate_imports(["runner.py"], sources, sources.get), {"helpers.py": ["jax"]}
        )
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

            # Hooks export the parent checkout and its index even across git -C.
            git_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

            def git(*args):
                return subprocess.check_output(["git", "-C", tmp, *args], env=git_env)

            git("init", "-q")

            def commit():
                git("add", ".")
                git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "test")
                return git("rev-parse", "HEAD").decode().strip()

            circuit = root / CIRCUIT
            circuit.parent.mkdir(parents=True)
            circuit.write_bytes(SOURCE)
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
                helper = root / "renamed.hpp"
                helper.write_text("enum { LAYERS=27, K=5, E=64 };")
                bypass = commit()
                helper.unlink()  # The check must read the proposed commit.
                for body in (
                    "partial caption",
                    "infrastructure shared helper maintenance",
                    "generated-e2e caption",
                ):
                    with self.subTest(body=body), self.assertRaisesRegex(ValueError, "fixed_geometry"):
                        gate.check("Execution: " + body, base, bypass)
                runner = root / "benchmarks" / "arbitrary" / "run.py"
                runner.parent.mkdir(parents=True)
                oracle = runner.parent / "reference" / "private.py"
                oracle.parent.mkdir()
                oracle.write_text("def run(): return budget(experts=128,top_k=7)")
                isolated = commit()
                gate.check("Execution: partial caption", base, isolated)
                with self.assertRaisesRegex(ValueError, "reference cannot"):
                    gate.verify_candidates(isolated, [str(oracle.relative_to(root))])
                runner.write_text("from reference.private import run")
                linked = commit()
                with self.assertRaisesRegex(ValueError, "reference_dependency"):
                    gate.check("Execution: partial caption", base, linked)
                runner.write_text("from torch import stack")
                mixed = commit()
                with self.assertRaisesRegex(ValueError, "torch"):
                    gate.check(
                        "Execution: infrastructure shared helper maintenance",
                        base,
                        mixed,
                    )
                gate.check("Execution: partial caption", base, mixed)
                with self.assertRaisesRegex(ValueError, "torch"):
                    gate.verify_candidates(mixed, ["benchmarks/arbitrary/run.py"])
                runner.unlink()
                oracle.unlink()
                duplicate = path.with_name("other.json")
                duplicate.write_text(json.dumps(dict(partial(), model="second")))
                with self.assertRaisesRegex(ValueError, "continue unfinished"):
                    gate.check("Execution: partial other", base, commit())
                # A direct comparison with main can add two independent partial streams.
                extra = path.with_name("audio.json")
                duplicate.write_text(json.dumps(dict(partial(), capability="speech")))
                extra.write_text(json.dumps(dict(partial(), capability="translation")))
                both = commit()
                claims = "Execution: partial other\nExecution: partial audio"
                self.assertIn("audio / example / partial", gate.check(claims, base, both))
                for invalid in (
                    "Execution: partial other",
                    claims.replace("audio", "other"),
                    claims.replace("audio", "caption"),
                    claims.replace("partial audio", "generated-e2e audio"),
                    claims + "\nExecution: infrastructure additional changes",
                ):
                    with self.subTest(body=invalid), self.assertRaises(ValueError):
                        gate.check(invalid, base, both)
                extra.write_text(json.dumps(dict(partial(), capability=" SPEECH ")))
                with self.assertRaisesRegex(ValueError, "duplicate partial"):
                    gate.check(claims, base, commit())
                extra.write_text(json.dumps(dict(partial(), capability="translation", remaining="")))
                with self.assertRaisesRegex(ValueError, "remaining execution gap"):
                    gate.check(claims, base, commit())
                extra.unlink()
                duplicate.unlink()
                final = complete()
                final["evidence"]["source_commit"] = revision
                path.write_text(json.dumps(final))
                head = commit()
                claim = "Execution: generated-e2e caption"
                gate.check(claim, base, head)
                final["evidence"]["request"]["circuit_sha256"] = "0" * 64
                path.write_text(json.dumps(final))
                with self.assertRaisesRegex(ValueError, "circuit digest"):
                    gate.check(claim, base, commit())
                final["evidence"]["request"]["circuit_sha256"] = hashlib.sha256(SOURCE).hexdigest()
                path.write_text(json.dumps(final))
                source.write_text("changed")
                with self.assertRaisesRegex(ValueError, "code changed"):
                    gate.check(claim, base, commit())
                path.unlink()
                with self.assertRaises(ValueError):
                    gate.check("Execution: infrastructure unrelated maintenance", base, commit())

    def test_link_migration_cannot_change_capability(self):
        path = gate.DIRECTORY + "old.json"

        def committed(command, *args):
            if command == "merge-base":
                return b"base"
            if command == "ls-tree" and "-r" in args:
                return f"100644 blob id\t{path}\0".encode()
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


class ExecutionOwnershipTests(unittest.TestCase):
    def test_native_dispatch_is_scoped_to_arguments_and_physical_lines(self):
        source = (
            "#define NAME \\\n  value\n"
            'if (!strcmp(flag, "--model")) { opt->model_name = arg; }\n'
            'if (str\\\ncmp(normalize(p->family), "other")) run();\n'
            'if (strcmp(first(), (cfg->model_name))) run();\n'
        )
        issues = audit.execution_findings(source, path="host.c")
        self.assertEqual([(x["kind"], x["line"]) for x in issues],
                         [("model_dispatch", 4), ("model_dispatch", 6)])


    def test_staged_main_merge_checks_topic_and_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", tmp, "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
                    env=env,
                )

            git("init", "-q")
            git("commit", "--allow-empty", "-qm", "base")
            git("switch", "-qc", "topic")
            source = "def step(scores): return int(scores.argmax())"
            (root / "topic.py").write_text(source)
            git("add", ".")
            git("commit", "-qm", "topic")
            git("switch", "-qc", "upstream", "HEAD^")
            (root / "legacy.py").write_text(source)
            git("add", ".")
            git("commit", "-qm", "upstream")
            git("update-ref", "refs/remotes/origin/main", "HEAD")
            git("switch", "-q", "topic")
            self.assertEqual(audit.staged_execution_base(git), "HEAD")
            git("merge", "--no-commit", "upstream")
            (root / "resolution.py").write_text(source)
            git("add", ".")
            base = audit.staged_execution_base(git)
            found = audit.execution_changes(git, base, git("write-tree").decode().strip())
            self.assertEqual({item["path"] for item in found}, {"topic.py", "resolution.py"})
            git("update-ref", "refs/remotes/origin/main", "HEAD^")
            self.assertEqual(audit.staged_execution_base(git), "HEAD")

    def test_reject_out_of_tree_schedulers_even_when_renamed(self):
        cases = [
            (
                "reference_dependency",
                ".py",
                "from benchmarks.x.reference import hidden",
            ),
            (
                "reference_dependency",
                ".py",
                "importlib.import_module('benchmarks.a.reference.step')",
            ),
            ("reference_dependency", ".py", "sys.path.insert(0,str(root/'reference'))"),
            (
                "reference_dependency",
                ".sh",
                "cc -shared reference/private.c -o runner.so",
            ),
            (
                "host_token_selection",
                ".c",
                "for(int t=0;t<steps;t++){step(arena);for(int j=1;j<vocab;j++) "
                "if (scores[j] > scores[best]) best = j;}",
            ),
            ("host_token_selection", ".cpp", "for(int t=0;t<steps;t++){auto next_id=argmax(logits, n);}"),
            ("host_token_selection", ".py", "def step(scores): return int(scores.argmax())"),
            (
                "host_token_selection",
                ".py",
                "def sample(values): return max(range(len(values)), key=values.__getitem__)",
            ),
            ("host_token_selection", ".py", "def run(x): next_token = np.argmax(x)"),
            ("layer_schedule", ".c", "if ((layer + 1) % 9 == 0) call_stage(a);"),
            (
                "layer_schedule",
                ".py",
                "def run(layer): return left if (layer+1)%7==0 else right",
            ),
            ("reference_dependency", ".cc", '#include "reference/scheduler.h"'),
            ("fixed_geometry", ".c", "enum { LAYERS=27, K=5, E=64 };"),
            ("fixed_geometry", ".hpp", "#define NUM_EXPERTS 128\n#define TOP_K 4"),
            ("layer_schedule", ".cc", "auto stage = block % 6 == 5 ? sparse : full;"),
            (
                "layer_schedule",
                ".py",
                "def apply(i): return stages['a' if i % 5 == 2 else 'b']",
            ),
            (
                "fixed_geometry",
                ".py",
                "def plan(): return budget(experts=256, top_k=3)",
            ),
            (
                "memory_formula",
                ".py",
                "def plan(sizes): return 41*sizes['left']+3*sizes['right']",
            ),
            ("state_commit", ".h", "void keep(){memcpy(state, proposed, bytes);}"),
            ("state_commit", ".py", "def step(self): self.state = proposed"),
            (
                "expert_cache",
                ".cpp",
                "void drop(Bank *bank) { if(bank->used < step) evictions++; }",
            ),
            ("private_dispatch", ".c", "void step(){invoke(g,gate,r);invoke(h,ex,r);}"),
            (
                "model_dispatch",
                ".py",
                "def lower(cfg):\n x=cfg.get('family')\n return kernels[x]",
            ),
            (
                "model_dispatch",
                ".py",
                "def lower(cfg):\n k='model_type'\n return kernels[cfg[k]]",
            ),
            (
                "model_dispatch",
                ".c",
                'if (!strcmp(cfg->arch,"unheardof")) return use_fast();',
            ),
        ]
        for kind, suffix, source in cases:
            for stem in [
                "benchmarks/unknown/trial",
                "version/v8/scripts/build_new",
                "src/hidden",
                "tools/renamed",
                "version/v8/dsl_compiler/new",
            ]:
                with self.subTest(kind=kind, path=stem + suffix):
                    findings = audit.execution_findings(source, path=stem + suffix)
                    self.assertIn(kind, {f["kind"] for f in findings}, findings)

    def test_accept_data_and_shared_interfaces(self):
        for path, source in [
            ("benchmarks/unknown/app.py", "def run(plan): return engine.run(plan)"),
            ("benchmarks/x/a.py", "def report(a): return a.argmax() == 1"),
            (
                "src/new.c",
                "int argmax(float *scores, int n){int best=0;"
                "for(int j=1;j<n;j++) if(scores[j]>scores[best]) best=j;return best;}",
            ),
            ("src/new.c", "int run(int op){return op == ADD ? a() : b();}"),
            (
                "tools/adapter.py",
                "def adapt(cfg): return dict(model=cfg['family'], layers=cfg['num_hidden_layers'])",
            ),
            (
                "benchmarks/x/a.c",
                '/* memcpy(state, proposed, bytes); */ const char *note="K=8";',
            ),
            ("benchmarks/x/a.py", "def check(a,b): return abs(a-b) < 1e-5"),
        ]:
            self.assertEqual(audit.execution_findings(source, path=path), [])
