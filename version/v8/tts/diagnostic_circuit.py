"""Compatibility import for Qwen speech diagnostic builder CLIs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_diagnostic_circuit_v8 import emit_diagnostic
