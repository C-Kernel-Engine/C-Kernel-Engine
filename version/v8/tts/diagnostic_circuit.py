"""Write an authored diagnostic circuit, or compare a materialized copy."""
import argparse
import hashlib
import json
from pathlib import Path


def emit_diagnostic(build_graph, default_output, snapshot_sha256, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = args.output or default_output
    content = json.dumps(build_graph(), indent=2) + "\n"
    if args.check:
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != snapshot_sha256:
            raise SystemExit(f"{default_output.name} differs from its pinned snapshot")
        if args.output is None and not output.exists():
            return
        if output.read_text(encoding="utf-8") != content:
            raise SystemExit(f"{output} differs from authoring")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content, encoding="utf-8")
