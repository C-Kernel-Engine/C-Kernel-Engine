"""Exercise the model compiler through emitted C using metadata only."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from version.v8.tools.audit_prefill_bindings_v8 import audit

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "version/v8"
PROVIDERS = ["gemm_nt_q5_1", "gemm_nt_q5_k"]


def test_generated_projection_activation_and_workspace(tmp_path):
    # Gemma 3 270M Q5_K_M tensor metadata. Always compile the current circuit.
    manifest = json.loads((ROOT / "tests/fixtures/v8/gemma3-q5-projections.json").read_text())
    manifest["template"] = json.loads((V8 / "circuits/gemma3.json").read_text())
    path = tmp_path / "weights_manifest.json"
    path.write_text(json.dumps(manifest))
    for phase in ("decode", "prefill"):
        subprocess.run([
            sys.executable, V8 / "scripts/build_ir_v8.py", "--mode", phase,
            "--manifest", path, "--context-len", "1024",
            "--output", tmp_path / f"ir1_{phase}.json",
            "--layout-output", tmp_path / f"layout_{phase}.json",
            "--lowered-output", tmp_path / f"lowered_{phase}.json",
            "--call-output", tmp_path / f"calls_{phase}.json",
        ], cwd=ROOT, check=True)
    source = tmp_path / "model_v8.c"
    subprocess.run([
        sys.executable, V8 / "scripts/codegen_v8.py",
        "--ir", tmp_path / "calls_decode.json", "--layout", tmp_path / "layout_decode.json",
        "--prefill", tmp_path / "calls_prefill.json",
        "--prefill-layout", tmp_path / "layout_prefill.json", "--output", source,
    ], cwd=ROOT, check=True)

    def inspect():
        return audit(tmp_path, source, PROVIDERS, {"main_stream": "embedded_input"})

    clean = inspect()
    assert clean["checked"] == 180
    assert not clean["failures"] and not clean["hazards"]
    # Mutate the delivered code only. All compiler artifacts still claim success.
    good = source.read_text()
    read = "(const float*)(model->bump + A_ATTN_SCRATCH),"
    scratch = "(void*)(model->bump + (A_MLP_SCRATCH + 8388608)),"
    bad = good.replace(read, read.replace("A_ATTN_SCRATCH", "A_MAIN_STREAM_Q8"))
    bad = bad.replace(scratch, "(void*)(model->bump + A_MLP_SCRATCH),")
    source.write_text(bad)
    report = inspect()
    assert report["operations"] == {"out_proj": 36}
    assert report["scratch_hazards"] == 18
    assert all(h["actual_overlaps"] and h["op"] == "mlp_down" for h in report["hazards"])


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_physical_dtype_wins_over_claimed_fp32(phase, monkeypatch):
    monkeypatch.syspath_prepend(str(V8 / "scripts"))
    from version.v8.dsl_compiler.ir_lower_2 import validate_fp32_activation_storage
    binding = {"buffer": "packed", "dtype": "fp32"}
    op = {"op": "projection", "kernel": "fixture", "activations": {"A": binding},
          "interface_validation": {"status": "validated",
                                   "port_dtypes": {"inputs": {"A": "fp32"}}}}
    buffers = [{"name": "packed", "dtype": "q8_k"}]
    with pytest.raises(RuntimeError, match="port=A expected=fp32 buffer=packed physical=q8_k"):
        validate_fp32_activation_storage({"mode": phase, "operations": [op],
                                         "memory": {"activations": {"buffers": buffers}}})
