"""Exercise queue and PR comparisons without network access or repository credentials."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MergeQueueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(PATH=f"{self.path}:{os.environ['PATH']}", GITHUB_EVENT_NAME="merge_group",
                        GITHUB_REPOSITORY="example/test", GITHUB_ENV=str(self.path / "env"),
                        GROUP_REF="refs/heads/gh-readonly-queue/main/pr-42-abc")

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=self.path, env=self.env,
                                           text=True).strip()

        git("init", "-q")
        git("config", "user.name", "Fixture")
        git("config", "user.email", "fixture@example.org")
        tree = git("write-tree")
        self.common = git("commit-tree", tree, "-m", "common")
        base = git("commit-tree", tree, "-p", self.common, "-m", "base")
        head = git("commit-tree", tree, "-p", self.common, "-m", "pr")
        group = git("commit-tree", tree, "-p", base, "-p", head, "-m", "integration")
        git("update-ref", "HEAD", group)
        self.env.update(EVENT_BASE=base, GROUP_HEAD=group, PR_HEAD=head)
        self.pr = dict(number=42, state="open", base=dict(ref="main"), head=dict(sha=head),
                       body="Execution: infrastructure test merge queue checks")
        gh = self.path / "gh"
        gh.write_text('#!/bin/sh\n[ "$*" = "api repos/example/test/pulls/42" ] || exit 1\ncat pr.json\n')
        gh.chmod(0o700)

    def invoke(self, script, **changes):
        (self.path / "pr.json").write_text(json.dumps(self.pr))
        return subprocess.run(["bash", ROOT / ".github/scripts" / script], cwd=self.path,
                              env={**self.env, **changes}, capture_output=True, text=True)

    def test_queue_checks_integrated_tree(self):
        result = self.invoke("resolve-change-range.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.path / "env").read_text(),
                         "BASE_SHA={EVENT_BASE}\nHEAD_SHA={GROUP_HEAD}\n".format(**self.env))

    def test_pr_compares_only_branch_changes(self):
        result = self.invoke("resolve-change-range.sh", GITHUB_EVENT_NAME="pull_request")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.path / "env").read_text(),
                         f"BASE_SHA={self.common}\nHEAD_SHA={self.env['PR_HEAD']}\n")

    def test_wrong_checkout_fails(self):
        for key in ("EVENT_BASE", "GROUP_HEAD"):
            for script in ("resolve-change-range.sh", "queue-pr-body.sh"):
                self.assertNotEqual(self.invoke(script, **{key: self.common}).returncode, 0)

    def test_declaration_bound_to_pr(self):
        result = self.invoke("queue-pr-body.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), self.pr["body"])
        self.assertNotEqual(self.invoke("queue-pr-body.sh", GROUP_REF="refs/heads/main").returncode, 0)
        for key, value in (("number", 43), ("state", "closed"), ("head", dict(sha=self.common)),
                           ("base", dict(ref="dev")), ("body", None), ("body", "")):
            original = self.pr[key]
            self.pr[key] = value
            self.assertNotEqual(self.invoke("queue-pr-body.sh").returncode, 0)
            self.pr[key] = original
