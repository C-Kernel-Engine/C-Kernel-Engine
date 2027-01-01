"""Opt-in inventory of the checked bundles built by passing pytest cases."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import pytest


def pytest_configure(config):
    directory = os.environ.get("CK_LOWERED_CONSUMER_DIR")
    if directory:
        config.pluginmanager.register(_Consumers(Path(directory).resolve()), "cke-lowered-consumers")


class _Consumers:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix="run-", dir=directory))
        self.builds = None
        self.revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1], text=True).strip()
        root = Path(__file__).resolve().parents[1]
        self.clean_checkout = not subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=root)
        sys.addaudithook(self.observe)

    def observe(self, event, args):
        if event == "cke.training.certified" and self.builds is not None:
            providers, identity, edges = args
            self.builds[identity] = dict(circuit="native_training", entry="ck_train_step_ex",
                                         phase="training", build=identity, providers=providers, gradient_edges=edges)
        if event in ("cke.checked_bundle.loaded", "cke.init.replayed", "cke.attention.replayed", "cke.cross.replayed") and self.builds is not None:
            from version.v8.scripts.lowered_consumers_v8 import summarize
            graph, plan, providers, identity = args
            if identity not in self.builds:
                self.builds[identity] = summarize(graph, plan, providers, identity)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item):
        self.builds = {}
        self.duration = 0.0
        self.passed = False
        self.clean = True
        try:
            yield
            if self.passed and self.clean and self.builds:
                from version.v8.scripts.lowered_consumers_v8 import save
                root = Path(__file__).resolve().parents[1]
                node = str(item.path.relative_to(root)) + "::" + item.nodeid.split("::", 1)[1]
                save(self.directory, self.revision, node, self.builds, self.duration, self.clean_checkout)
        finally:
            self.builds = None

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        result = yield
        report = result.get_result()
        self.duration += report.duration
        if not report.passed or hasattr(report, "wasxfail"):
            self.clean = False
        if report.when == "call":
            self.passed = report.passed
