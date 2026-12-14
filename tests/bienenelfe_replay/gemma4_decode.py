"""Compile both pinned GGML decode reductions from the converted Gemma4 circuit."""

import json
from pathlib import Path
import shutil
import subprocess

# Newer GGML folds PLE scales and retains FP32 queries. Older builds have
# different contracts and must continue through the ordinary production gate.
PIN = "c0c90515ab6c9f3c891e6a8e138d6f5a55d83c61"


def uses_fp32_input(repo):
    path = Path(repo).resolve()
    if not (path / ".git").exists():
        return False
    return (
        subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        == PIN
    )


def specialize(template, mode):
    kind = {"auto": "online", "disabled": "regular"}[mode]
    if template["name"] != "gemma4":
        raise ValueError("expected a Gemma4 circuit")
    for group in ("full", "sliding"):
        op = template["required_contracts"]["decoder.attention.gemma4_" + group]
        request = op["phases"]["decode"]
        requires = request["requires"]
        if requires["numerics.attention_reduction"] != "f16_regular_fp32_noscale":
            raise ValueError("unexpected Gemma4 decode contract")
        requires["numerics.attention_reduction"] = f"f16_{kind}_fp32_input_noscale"
        request["evidence"] = "CPU decode replay against pinned GGML c0c90515"
        for name in op["template_ops"]:
            template["kernels"][name + "_decode"] += f"_{kind}_fp32_input"


def compile_mode(work, mode):
    from version.v8.scripts import ck_run_v8 as runner

    work = Path(work).resolve()
    target = work / ("decode-" + mode)
    target.mkdir(exist_ok=True)
    manifest = json.loads((work / "weights_manifest.json").read_text())
    specialize(manifest["template"], mode)
    path = target / "weights_manifest.json"
    encoded = json.dumps(manifest)
    if not path.is_file() or path.read_text() != encoded:
        path.write_text(encoded)
    for name in ("config.json", "chat_template.jinja"):
        if (work / name).is_file():
            shutil.copy2(work / name, target / name)
    weights = target / "weights.bump"
    if not weights.exists():
        weights.symlink_to(work / weights.name)
    if not weights.samefile(work / weights.name):
        raise ValueError("stale Gemma4 replay weights")
    ir = runner.step_build_ir(path, target, context_len=2048, refresh_circuit=False)
    calls = json.loads(ir["decode_call"].read_text())
    selected = [
        op for op in calls["operations"] if op["function"].endswith("_gemma4_contract")
    ]
    kind = {"auto": "online", "disabled": "regular"}[mode]
    expected = f"f16_{kind}_fp32_input_noscale"
    if sorted(op["layer"] for op in selected) != list(range(35)) or any(
        op["numerical_reduction_order"] != expected for op in selected
    ):
        raise ValueError("incomplete Gemma4 E2B decode profile")
    source = runner.step_codegen(target, ir)
    library = target / "libmodel.so"
    stale = library.is_file() and path.stat().st_mtime_ns > library.stat().st_mtime_ns
    runner.step_compile(source, target, force=stale)
    return target
