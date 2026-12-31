#!/usr/bin/env bash
# Verify the disposable image before any repository tests use its offline dependencies.
set -euo pipefail
test "$CKE_RUNNER_ENVIRONMENT" = self-hosted
test "$(git rev-parse HEAD)" = "$GITHUB_SHA"
test "$(git rev-parse HEAD^2)" = "$PR_HEAD"
test "$(git rev-parse HEAD^1)" = "$PR_BASE"
test "$(nproc)" -eq 16
python - <<'PY'
from pathlib import Path
from importlib import metadata
import sys
import numpy, pytest, safetensors, ml_dtypes, jsonschema, torch
assert sys.version_info[:2] == (3, 11)
reqs = Path(".github/requirements-nightly-constraints.txt").read_text().splitlines()
assert "torch==" + torch.__version__.split("+")[0] in reqs
assert torch.version.cuda is None
assert tuple(map(int, metadata.version("jsonschema").split(".")[:2])) >= (4, 18)
assert metadata.version("mkl-include") == "2026.0.0"
print(sys.version, torch.__version__)
PY
# Match the repository gitlink, even when the hosted path would fetch lazily.
dst=third_party/oracles/llama.cpp
test "$(git -C /opt/cke/ggml rev-parse HEAD)" = "$(git rev-parse "HEAD:$dst")"
test -z "$(git -C /opt/cke/ggml status --porcelain --untracked-files=no)"
cp -a /opt/cke/ggml/. "$dst/"
test -f "$dst/build/bin/libggml-cpu.so"
test -f "$C_INCLUDE_PATH/mkl.h"
test -f "$DNNL_ROOT/lib/libdnnl.so.3.12"
test -f "$DNNL37_ROOT/lib/libdnnl.so.3.7"
command -v clang aarch64-linux-gnu-gcc qemu-aarch64 sde64
sde64 -spr -- /bin/true
