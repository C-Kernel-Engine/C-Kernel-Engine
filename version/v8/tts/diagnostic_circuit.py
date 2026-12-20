"""Compatibility import for Qwen speech diagnostic builder CLIs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_diagnostic_circuit_v8 import catalog, emit_diagnostic


def snapshot_sha256(output: Path) -> str:
    """Share the pinned digest used by the catalog and the command-line exporter."""
    return catalog()[output.stem.removesuffix("_generated")]["sha256"]
