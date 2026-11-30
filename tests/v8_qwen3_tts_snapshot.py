"""Pin the former canonical expanded JSON bytes without storing a second graph."""
import hashlib
import json
from pathlib import Path


def assert_diagnostic_snapshot(case, graph, expected_sha256):
    circuits = Path(__file__).resolve().parents[1] / "version/v8/circuits"
    case.assertFalse((circuits / (graph["name"] + ".json")).exists(),
                     "Materialize diagnostic graphs in the build directory")
    encoded = (json.dumps(graph, indent=2) + "\n").encode("utf-8")
    case.assertEqual(hashlib.sha256(encoded).hexdigest(), expected_sha256)
