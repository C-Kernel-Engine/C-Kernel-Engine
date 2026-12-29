"""Bind the pinned request circuit to the shared generated runner."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "version/v8/scripts"))
from run_mapped_circuit_v8 import main

if __name__ == "__main__":
    main(root / "version/v8/circuits/requests/lingsante.json")
