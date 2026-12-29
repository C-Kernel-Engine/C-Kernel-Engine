import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.check_openmp_policy import violations


class OpenMPPolicyTest(unittest.TestCase):
    def test_native_and_build_opt_ins(self):
        for code in ("#pragma omp parallel for", "#include <omp.h>", "#ifdef _OPENMP",
                     "lib.omp_set_num_threads(2)", "openmp=args.threads > 1",
                     "options += ['-fopenmp']", "target_link_libraries(x OpenMP::OpenMP_C)"):
            with self.subTest(code=code):
                self.assertEqual(list(violations("+++ b/a.c\n@@ -0,0 +8 @@\n+" + code)),
                                 ["a.c:8: " + code])

    def test_migration_can_remove_openmp(self):
        diff = "+++ b/a.c\n@@ -1 +1 @@\n-#pragma omp parallel for\n+ck_threadpool_dispatch(pool, fn, args);"
        self.assertEqual(list(violations(diff)), [])

    def test_inserting_registry_rows_preserves_legacy_flags(self):
        policy = Path(__file__).resolve().parents[1] / "scripts/check_openmp_policy.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = root / "version/v8/kernel_maps/KERNEL_REGISTRY.json"
            registry.parent.mkdir(parents=True)
            # Isolate this repository from a parent git hook's index and worktree.
            env = {"PATH": os.environ["PATH"]}

            def git(*args):
                subprocess.run(["git", *args], check=True, cwd=root, env=env)

            def commit(ids, flags):
                entries = [dict(id=f"k{i}", op="gemv", inputs=["in"] * 60,
                                flags=["-fopenmp"] if i in flags else [], outputs=["o"] * 60)
                           for i in ids]
                registry.write_text(json.dumps(entries, indent=2) + "\n")
                git("add", ".")
                git("-c", "user.name=Test", "-c", "user.email=test@example.com",
                    "commit", "-qm", "registry")

            git("init", "-q")
            commit(range(10), {3, 6})
            expanded = [0, 1, 2, 20, 21, 22, 3, 4, 5, 23, 24, 25, 6, 7, 8, 9]
            for flags, expected in [({3, 6}, 0), ({3, 6, 21}, 1)]:
                commit(expanded, flags)
                result = subprocess.run([sys.executable, str(policy), "HEAD^"], cwd=root,
                                        env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                self.assertEqual(result.stdout.count("-fopenmp"), expected)
