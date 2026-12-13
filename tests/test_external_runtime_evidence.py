import hashlib
import json
from datetime import date, timedelta
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from unittest.mock import patch

from scripts import check_external_runtime_evidence as gate


class RuntimeEvidenceTests(unittest.TestCase):
    def test_detection_boundaries(self):
        self.assertEqual(gate.signals("src/kernels/project.c", 'dlsym(lib, "dgemm_");'),
                         {'symbol:"dgemm_"', 'backend:dgemm_'})
        self.assertEqual(gate.signals("src/runtime/Makefile", "LDLIBS += -lm -lpthread -lcustom"),
                         {"link:custom"})
        self.assertEqual(gate.signals("version/v8/scripts/run_model.py", "from torch import einsum"),
                         {"import:torch"})
        providers = {"projection_external"}
        for path in ("version/v8/tts/tower.py", "version/v8/decision/model.py",
                     "version/v8/circuits/model.json"):
            self.assertEqual(gate.signals(path, '{"kernel": "projection_external"}', providers),
                             {"provider:projection_external"})
        for path in ("tests/test_model.py", "server/tests/test_serving.py", "llama.cpp/CMakeLists.txt", "docs/notes/model.md"):
            self.assertEqual(gate.signals(path, "find_package(vendor)"), set())

    def test_python_link_flags_are_distinct_from_unary_negation(self):
        path = "version/v8/scripts/build_model.py"
        source = 'key = value[:-len("_suffix")]\nrank = lambda entry: -len(entry)\n'
        self.assertEqual(gate.signals(path, source), set())
        self.assertEqual(gate.signals(path, source + 'link_args = ["-lcustom"]\n'),
                         {"link:custom"})
        self.assertEqual(gate.signals(path, source + '# Link with -lvendor\n'),
                         {"link:vendor"})

    def test_existing_preflight_requires_same_map_sources_and_symbol(self):
        provider = "linear_rows_sgemm_checked_f32"
        map_path = f"version/v8/kernel_maps/{provider}.json"
        source_path = "src/kernels/linear_rows_sgemm_checked.c"
        catalog_path = gate.PREFLIGHT_CATALOG
        dependency = "blas_cblas_sgemm"
        native = 'getenv("CK_BLAS_LIBRARY"); dlsym(handle, "cblas_sgemm");'
        original_map = {"id": provider, "impl": {"sources": [source_path]}}
        catalog = 'RUNTIME_DEPENDENCIES = {"blas_cblas_sgemm": ("CK_BLAS_LIBRARY", "cblas_sgemm")}\n'
        base = {
            source_path: native,
            map_path: json.dumps(original_map),
            catalog_path: "RUNTIME_DEPENDENCIES = {}\n",
        }
        head = dict(base)
        head[map_path] = json.dumps(dict(original_map, runtime_dependencies=[dependency]))
        head[catalog_path] = catalog

        def git(*args):
            if args[0] == "merge-base":
                return b"base"
            if args[:2] == ("diff", "--name-status"):
                return b"".join(f"M\0{path}\0".encode() for path in head if head[path] != base[path])
            if args[:2] == ("diff", "--name-only"):
                return b"".join(path.encode() for path in args[5:] if head[path] != base[path])
            self.fail(f"Unexpected Git argument vector: {args}")

        def blob(revision, path):
            return (base if revision == "base" else head)[path]

        with (patch.object(gate, "git", side_effect=git), patch.object(gate, "blob", side_effect=blob),
              patch.object(gate, "pack_paths", return_value=[]),
              patch.object(gate, "declared_external_providers", return_value={provider})):
            self.assertEqual(gate.check("base", "head"), set())
            head[catalog_path] = catalog + 'backend = "cblas_sgemm"\n'
            self.assertEqual(gate.check("base", "head"), {f"{catalog_path} backend:cblas_sgemm"})
            head[catalog_path] = catalog.replace('"cblas_sgemm"', '"dgemm_"')
            self.assertIn(f"{map_path} map:{dependency}", gate.check("base", "head"))
            head[catalog_path] = catalog
            head[source_path] += ' dlsym(handle, "dgemm_");'
            self.assertIn(f"{map_path} map:{dependency}", gate.check("base", "head"))
            head[source_path] = native
            head[map_path] = json.dumps(dict(original_map, variant="different", runtime_dependencies=[dependency]))
            self.assertIn(f"{map_path} map:{dependency}", gate.check("base", "head"))

    def test_compare_commits_and_require_measured_pack(self):
        def git(*args):
            return subprocess.check_output(["git", *args], text=True).strip()

        def commit():
            git("add", ".")
            git("-c", "user.name=Test", "-c", "user.email=test@example.com",
                "-c", "core.hooksPath=/dev/null", "commit", "-qm", "fixture")
            return git("rev-parse", "HEAD")

        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            os.chdir(tmp)
            try:
                git("init", "-q")
                path = Path("version/v8/kernel_maps/model.json")
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"runtime_dependencies": ["old"]}))
                base = commit()
                path.write_text(json.dumps({"runtime_dependencies": ["old", "vendor"]}, indent=2))
                head = commit()
                signal = f"{path} map:vendor"
                self.assertEqual(gate.check(base, head), {signal})
                log = Path("benchmark.txt")
                log.write_text("unit test measurement fixture")
                destination = Path(gate.PACKS) / "model.json"
                destination.parent.mkdir(parents=True)
                pack = dict.fromkeys(gate.FIELDS, "tested on fixture")
                pack.update(classification="external_runtime", covers=[signal],
                            native_ceiling={"achieved": 8.1, "attainable": 9, "unit": "GB/s"},
                            numerical_check={"max_error": 0, "limit": 0.01, "metric": "max abs"},
                            owner="provider team", expires=str(date.today() + timedelta(days=30)),
                            native_followup="test packing", target_cpus=["test CPU"], series=[],
                            workload_manifest=str(log), independent_series=[],
                            workload_sha256=hashlib.sha256(log.read_bytes()).hexdigest(), native_provider="native", external_provider="vendor",
                            comparators={name: {"inapplicable_reason": "fixture has no equivalent"}
                                         for name in ("llama.cpp", "oneDNN", "MKL", "PyTorch")},
                            artifacts={str(log): hashlib.sha256(log.read_bytes()).hexdigest()})
                for cores in (1, 2, 8):
                    for backend in ("native", "vendor"):
                        path = Path(f"{cores}-{backend}.json")
                        run = dict(kernel_ms=1, request_ms=2 if backend == "native" else 1,
                                   process_ms=3, stdout_sha256="a"*64, backend=backend)
                        path.write_text(json.dumps(dict(schema=1, cpu="test CPU", isa="avx2", kernel="linux",
                            physical_cores=cores, backend=backend, cpus=list(range(cores)), thread_env=dict.fromkeys(
                                ("CK_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), str(cores)),
                            revision=base, command=["bench", backend], warmups=1,
                            workload_sha256=pack["workload_sha256"], runs=[run]*3)))
                        pack["artifacts"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
                        pack["series"].append(str(path))
                        rerun = path.with_suffix(".repeat.json")
                        rerun.write_text(json.dumps(dict(json.loads(path.read_text()), started="repeat")))
                        pack["artifacts"][str(rerun)] = hashlib.sha256(rerun.read_bytes()).hexdigest()
                        pack["independent_series"].append(str(rerun))
                pack["approved_cores"] = {"test CPU": [8]}
                for key in ("profile_artifact", "timing_artifact", "parity_artifact", "headroom_artifact"):
                    pack[key] = str(log)
                pack["reviewer"] = "test-reviewer"
                destination.write_text(json.dumps(pack))
                head = commit()
                with patch.dict(os.environ, {"CK_PERF_ALLOWED_SIGNERS": ""}):
                    with self.assertRaisesRegex(ValueError, "independent reviewer"):
                        gate.check(base, head)
                self.assertEqual(gate.validate(pack, head), {signal})
                with self.assertRaisesRegex(ValueError, "distinct collector records"):
                    gate.validate(dict(pack, independent_series=pack["series"]), head)
                # A nominal median gain smaller than run-to-run dispersion is inconclusive.
                raw_evidence = gate.evidence
                def noisy_evidence(record, revision, filename):
                    data = raw_evidence(record, revision, filename)
                    if filename != "8-native.json":
                        return data
                    series = json.loads(data)
                    for row, timing in zip(series["runs"], [0.25, 2, 4]):
                        row["request_ms"] = timing
                    return json.dumps(series).encode()
                with patch.object(gate, "evidence", side_effect=noisy_evidence):
                    with self.assertRaisesRegex(ValueError, "timing variation"):
                        gate.validate_matrix(pack, head, "series")
                subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", "test-key"], check=True)
                subprocess.run(["ssh-keygen", "-Y", "sign", "-f", "test-key", "-n", "cke-runtime-evidence",
                                str(destination)], check=True, capture_output=True)
                allowed = "test-reviewer " + Path("test-key.pub").read_text().strip()
                Path("test-key").unlink()
                Path("test-key.pub").unlink()
                signed = commit()
                with patch.dict(os.environ, {"CK_PERF_ALLOWED_SIGNERS": allowed}):
                    self.assertEqual(gate.check(base, signed), set())
                    log.write_text("changed evidence")
                    changed = commit()
                    with self.assertRaisesRegex(ValueError, "changed evidence"):
                        gate.check(signed, changed)
                with self.assertRaisesRegex(ValueError, "require performance"):
                    gate.validate(dict(pack, classification="no_new_runtime_dependency"), head)
                with self.assertRaisesRegex(ValueError, "remaining_headroom"):
                    gate.validate(dict(pack, remaining_headroom="TBD"), head)
                with self.assertRaisesRegex(ValueError, "end-to-end"):
                    gate.validate(dict(pack, native_provider="vendor", external_provider="native"), head)
                with self.assertRaisesRegex(ValueError, "matched"):
                    gate.validate(dict(pack, series=pack["series"][1:]), head)
                with self.assertRaisesRegex(ValueError, "exceeds attainable"):
                    gate.validate(dict(pack, native_ceiling={"achieved": 99, "attainable": 10, "unit": "GB/s"}), head)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    gate.validate(dict(pack, parity_artifact="missing"), head)
                pack.update(classification="no_new_runtime_dependency", covers=["src/main.c loader:dlopen(path"],
                            reason="CKE-owned runtime", verification_artifact=str(log))
                self.assertEqual(gate.validate(pack, head), set(pack["covers"]))
            finally:
                os.chdir(old)
