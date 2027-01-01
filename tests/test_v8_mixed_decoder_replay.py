"""Replay published mixed presets against llama.cpp with the same token IDs."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.test_v8_artifact_compile_matrix import assert_mixed_bindings


ROOT = Path(__file__).resolve().parents[1]
PROBES = json.loads((ROOT / "version/v8/reports/llama_mixed_probes.json").read_text())


@pytest.fixture(scope="module")
def checkpoint():
    location = os.getenv("CK_MIXED_GGUF")
    run = os.getenv("CK_Q4_K_M_RUN")
    if not location or not run:
        pytest.skip("requires CK_MIXED_GGUF and CK_Q4_K_M_RUN")
    gguf, folder = Path(location).resolve(), Path(run).resolve()
    with gguf.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    matches = [m for m in PROBES["models"] if digest in m["sha256"].values()]
    assert len(matches) == 1, "expected a pinned mixed preset"
    model = matches[0]
    manifest = json.loads((folder / "weights_manifest.json").read_text())
    assert manifest["model"] == PROBES["circuit"]
    assert manifest["chat_contract"]["name"] == model["chat_contract"]
    assert hashlib.sha256((folder / "chat_template.jinja").read_bytes()).hexdigest() == model["template_sha256"]
    assert Counter(e["dtype"] for e in manifest["entries"]
                   if e["dtype"].startswith(("q", "iq"))) == model["packed_tensors"]
    for phase in ("prefill", "decode"):
        lowered = json.loads((folder / f"lowered_{phase}.json").read_text())
        assert lowered["mode"] == phase
        assert_mixed_bindings(manifest, lowered["operations"])
    return model, gguf, folder


@pytest.mark.parametrize("mode", ["batched", "sequential"])
@pytest.mark.parametrize("prompt", ["fixed", "natural"])
def test_mixed_decoder(checkpoint, tmp_path, prompt, mode):
    model, gguf, folder = checkpoint
    ids = PROBES["fixed"] if prompt == "fixed" else model["prompt_ids"]
    result = tmp_path / "comparison.json"
    cmd = [sys.executable, str(ROOT / "version/v8/scripts/compare_first_token_logits_v8.py"),
           "--model-dir", str(folder), "--gguf", str(gguf), "--tokens", ",".join(map(str, ids)),
           "--ctx-len", str(PROBES["context"]), "--threads", str(PROBES["threads"]),
           "--ck-repeatability-runs", "2", "--json-out", str(result)]
    if mode == "sequential":
        cmd.extend(["--ck-prefill-mode", "sequential", "--llama-decode-mode", "sequential"])
    completed = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(
        [str(folder), os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)))
    assert result.is_file(), completed.returncode
    row = json.loads(result.read_text())
    assert row["tokens"] == ids
    assert row["schedule_pairing"]["matched"] and row["schedule_pairing"]["llama"] == mode
    assert row["ck"]["repeatability"]["exact"]
    assert completed.returncode == 0 and row["pass"], row["compare"]
