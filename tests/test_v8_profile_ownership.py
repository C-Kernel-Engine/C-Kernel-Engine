"""Keep v8 profiling usable in checkouts without the legacy tree."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "version/v8/scripts/generate_profile_summary_v8.py"


def test_profile_recipes_are_native():
    makefile = (ROOT / "Makefile").read_text()
    recipes = makefile.split("profile-v8-prepare-runtime:\n", 1)[1].split("v8-perf-gate:", 1)[0]
    helpers = makefile.split("\nPROFILE_V8_SCRIPT :=", 1)[1].split("endef", 1)[0]
    assert "v7" not in (helpers + recipes).lower()
    assert "./build/ck-cli-v8" in recipes
    assert "CK_PROFILE_CSV=" in recipes


def test_profile_summary_separates_modes_and_rejects_empty_capture(tmp_path):
    csv = tmp_path / "profile_decode.csv"
    header = "mode,op,layer,time_us,token_id\n"
    cmd = [sys.executable, str(SUMMARY), "--work-dir", str(tmp_path)]
    csv.write_text(header)
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0
    assert "No profiling events" in result.stderr
    assert not (tmp_path / "profile_summary.json").exists()
    csv.write_text(header + "prefill,embed,0,12,0\ndecode,gemm,1,5,1\n")
    subprocess.run(cmd, check=True)
    summary = json.loads((tmp_path / "profile_summary.json").read_text())
    assert summary["by_mode"]["decode"]["total_us"] == 5
    assert summary["by_mode"]["prefill"]["total_us"] == 12
