"""Regression for concurrent Make invocations in the same nightly workspace."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_concurrent_build_stamp_updates(tmp_path):
    stamp = tmp_path / ".ck_build_flags"

    def build(flag):
        subprocess.run(
            ["make", "--no-print-directory", f"BUILD_DIR={tmp_path}",
             f"PYTHON={sys.executable}", f"CFLAGS={flag}", str(stamp)],
            cwd=ROOT, check=True, timeout=60,
            env={k: v for k, v in os.environ.items()
                 if k not in ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES")},
        )

    build("-O2")
    original = stamp.read_bytes()
    assert b"CFLAGS=-O2\n" in original
    # Give the stamp an old timestamp to detect accidental rewrites even on
    # filesystems with coarse time resolution.
    os.utime(stamp, (1_600_000_000, 1_600_000_000))
    timestamp = stamp.stat().st_mtime_ns
    # A different writer's in-progress file must never be replaced or removed.
    other = stamp.with_suffix(".tmp")
    other.write_bytes(b"other writer")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(build, ["-O2"] * 4))
    assert stamp.read_bytes() == original
    assert stamp.stat().st_mtime_ns == timestamp
    assert other.read_bytes() == b"other writer"

    build("-O3")
    assert stamp.read_bytes() == original.replace(b"CFLAGS=-O2\n", b"CFLAGS=-O3\n")
    assert stamp.stat().st_mtime_ns > timestamp
    assert set(tmp_path.iterdir()) == {stamp, other}
