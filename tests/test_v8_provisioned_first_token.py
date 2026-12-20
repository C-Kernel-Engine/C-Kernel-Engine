"""Compare saved CKE IDs against a live CPU oracle on provisioned runners."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


V8 = Path(__file__).resolve().parents[1] / "version/v8"
CASES = json.loads((V8 / "testing/first_token_cases.json").read_text())


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("mode", ["batched", "sequential"])
def test_provisioned_first_token(name, mode, tmp_path):
    root = os.getenv("CK_FIRST_TOKEN_GGUFS")
    if not root:
        pytest.skip("set CK_FIRST_TOKEN_GGUFS to the provisioned GGUF directory")
    case = CASES[name]
    gguf = Path(root) / case["checkpoint"]
    with gguf.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == case["sha256"]
    report = tmp_path / "report.json"
    options = ["--sequential-text", "--dump-pass", "decode"] if mode == "sequential" else ["--dump-pass", "prefill"]
    result = subprocess.run([
        sys.executable, str(V8 / "scripts/decoder_first_token_parity_v8.py"),
        "--gguf", str(gguf), "--workdir", str(tmp_path / "build"),
        "--tokens", ",".join(map(str, case["ids"])), "--ctx-len", "2048",
        "--threads", "4", "--llama-flash-attention", "auto", "--no-ck-strict-parity",
        # Keep both limits explicit. Without them the verifier must return incomplete,
        # even for byte-identical logits. Preserve the independent X-Ray tolerances.
        "--max-abs-threshold", "0.001", "--max-rmse-threshold", "0.0001",
        "--dump-dir", str(tmp_path / "dumps"), *options,
        "--dump-names", "attn_norm-0,Qcur-0,Kcur-0,Vcur-0,kqv_out-0,ffn_norm-0,ffn_out-0,l_out-0",
        "--json-out", str(report),
    ])
    evidence = json.loads(report.read_text())
    assert evidence["tokens"] == case["ids"]
    assert evidence["thresholds"]["numerical_contract_declared"]
    trace = evidence["dump_compare"]
    assert trace["llama_decode_mode"] == mode
    assert {"attn_norm", "q_proj", "k_proj", "v_proj", "qcur_rope", "kcur_rope",
            "kqv_out", "ffn_norm", "mlp_down", "layer_out"} <= {r["op"] for r in trace["results"]}
    assert result.returncode == 0 and evidence["pass"] and evidence["compare"]["top1_match"], (
        evidence["compare"], trace["first_issue"]
    )
