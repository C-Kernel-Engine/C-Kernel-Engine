#!/usr/bin/env python3
"""Reject changes to any tracked file, symlink or mode in the v7 archive."""
import argparse
import subprocess

FROZEN_TREE = "1b698c861629fdc889bf5ff7e7a3896326e8c754"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="Inspect the index instead of HEAD")
    args = parser.parse_args()
    tree = git("write-tree") if args.staged else "HEAD"
    actual = git("ls-tree", tree, "--", "version/v7")
    if actual != f"040000 tree {FROZEN_TREE}\tversion/v7":
        raise SystemExit("version/v7 is frozen. Keep the archive intact and make changes in version/v8.")
    print("Frozen v7 archive verified.")


if __name__ == "__main__":
    main()
