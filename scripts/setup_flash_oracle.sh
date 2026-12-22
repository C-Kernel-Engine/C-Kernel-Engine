#!/usr/bin/env bash
# The AMX provider is defined against PyTorch 2.8 even in newer CPU jobs.
set -euo pipefail
if ! grep -qw amx_bf16 /proc/cpuinfo || python -c 'import torch, sys; sys.exit(torch.__version__.split("+")[0] != "2.8.0")'; then
    exit 0
fi
python -m venv "${RUNNER_TEMP}/flash28"
ref="${RUNNER_TEMP}/flash28/bin/python"
"$ref" -m pip install -c .github/requirements-nightly-torch28-constraints.txt torch --index-url https://download.pytorch.org/whl/cpu
"$ref" -m pip install numpy
echo "CK_TORCH28_PYTHON=$ref" >> "$GITHUB_ENV"
