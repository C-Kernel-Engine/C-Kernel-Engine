"""CKE v8 DSL compiler stages."""

import sys
from pathlib import Path

# Compiler stages share the standalone v8 tools' existing import names.
_scripts = str(Path(__file__).resolve().parents[1] / "scripts")
if _scripts not in sys.path:
    sys.path.insert(0, _scripts)
