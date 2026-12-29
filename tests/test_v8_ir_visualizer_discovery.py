"""Exercise the same offline report path exposed to operators."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "version/v8/scripts/cks-v8-run"


def discover(*args, ok=True):
    result = subprocess.run([RUN, "discover", *args], capture_output=True, text=True,
                            env={**os.environ, "CK_V8_PYTHON": sys.executable})
    assert (result.returncode == 0) == ok, result.stdout[-400:] + result.stderr[-500:]
    return result.stdout if ok else result.stderr


def fixture(root, training):
    root.mkdir()
    ops = [{"op": "rmsnorm"}]
    if training:
        (root / "generated_train_runtime_v8.c").write_text("void train(void) {}")
        files = {"ir1_train_forward": {"ops": ops}, "ir2_train_backward": {"backward": ops},
                 "layout_train": {"tensors": [{"name": "x"}]}, "train_exec_plan": {"ops": ops * 2}}
    else:
        (root / "model_v8.c").write_text("void eval(void) {}")
        files = {"profile_summary": {"entries": [{"op": "rmsnorm", "time_us": 12}]}}
        for mode in ("prefill", "decode"):
            files[f"ir1_{mode}"] = {"ops": ops}
            files[f"layout_{mode}"] = {"memory": {"total_bytes": 64}}
            files[f"lowered_{mode}_call"] = {"mode": mode, "operations": ops, "errors": []}
    for name, value in files.items():
        (root / (name + ".json")).write_text(json.dumps(value))


def test_offline_reports(tmp_path):
    build, train, out = (tmp_path / x for x in ("build", "train", "reports"))
    fixture(build, False)
    fixture(train, True)
    args = ["ir", "--inference", build, "--training", train, "--output", out]
    discover(*args)
    evidence = json.loads((out / "ir-evidence.json").read_text())
    for mode in ("inference", "training"):
        html = (out / mode / "ir_report.html").read_text()
        assert "<script src=" not in html
        assert "d3@7.9.0" in html and "d3-sankey@0.12.3" in html
    assert evidence["training"]["operations"] == {"forward": 1, "backward": 1, "scheduled": 2}
    assert evidence["inference"]["kernel_profile"]
    assert not evidence["training"]["kernel_profile"]
    discover(*args, "--verify-only")
    (build / "model_v8.c").write_text("changed")
    assert "stale inference" in discover(*args, "--verify-only", ok=False)
    (train / "ir2_train_backward.json").write_text('{"backward":[]}')
    assert "ir2_train" in discover("ir", "--training", train, "--output", out, "--verify-only", ok=False)


def test_aliases_are_not_evidence(tmp_path):
    train = tmp_path / "train"
    fixture(train, True)
    assert "ir1_prefill" in discover("ir", "--inference", train, "--output", tmp_path / "bad", ok=False)
    (train / "ir2_train_backward.json").unlink()
    assert "ir2_train" in discover("ir", "--training", train, "--output", tmp_path / "bad2", ok=False)


def test_family_visualizer_column(tmp_path):
    from version.v8.scripts import run_regression_v8 as regression
    assert "discover ir" in discover()
    assert regression.audit_inference_visualizer(tmp_path)["status"] == "SKIP"
    root = tmp_path / "build"
    fixture(root, False)
    assert regression.audit_inference_visualizer(root)["status"] == "PASS"
    (root / "layout_decode.json").unlink()
    assert regression.audit_inference_visualizer(root)["status"] == "FAIL"
    family = dict(family_id="sample", model="checkpoint", run_dir=".", build_status="PASS",
                  smoke_status="PASS", coherence_status="PASS", contract_status="PASS",
                  visualizer_status="FAIL", status="FAIL")
    for render in (regression.render_terminal_matrix, regression.render_markdown_report):
        report = render({"families": [family]})
        assert "IR visualizer" in report and report.count("FAIL") >= 2


def test_run_tokenizer_uses_local_source_and_rejects_stale_captures(tmp_path):
    import hashlib
    from version.v8.tools.open_ir_visualizer_v8 import _bundle_tokenizer

    manifest = {"tokenizer_contract": {"tokenizer_type": None}, "vocab_size": 262144}
    raw = json.dumps(manifest).encode()
    (tmp_path / "weights_manifest.json").write_bytes(raw)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": [
        {"name": "tools", "template": "other"}, {"name": "default", "template": "{{ fallback }}"}]}))
    assert _bundle_tokenizer(tmp_path, manifest)["template"]["text"] == "{{ fallback }}"
    template = tmp_path / "chat_template.jinja"
    template.write_bytes(b"{{ message }}\r\n")
    capture = {"manifest_sha256": hashlib.sha256(raw).hexdigest(),
               "runtime_sha256": hashlib.sha256(b"runtime").hexdigest(),
               "rows": [{"id": 0, "piece": "a"}],
               "samples": [{"text": "a", "ids": [0], "decoded": "a"}]}
    (tmp_path / "tokenizer_examples.json").write_text(json.dumps(capture))
    bundle = _bundle_tokenizer(tmp_path, manifest)
    assert bundle["contract"]["tokenizer_type"] is None
    assert bundle["template"]["text"] == "{{ message }}\r\n"
    assert bundle["samples"] == capture["samples"]
    runtime = tmp_path / "libmodel.so"
    runtime.write_bytes(b"stale")
    assert "samples" not in _bundle_tokenizer(tmp_path, manifest)
    runtime.unlink()
    (tmp_path / "weights_manifest.json").write_bytes(raw + b" ")
    assert "samples" not in _bundle_tokenizer(tmp_path, manifest)
    template.unlink()
    template.symlink_to(tmp_path / "weights_manifest.json")
    assert "template" not in _bundle_tokenizer(tmp_path, manifest)


def test_vocabulary_requires_complete_aligned_id_sequence(tmp_path):
    import base64
    import struct
    from version.v8.tools.open_ir_visualizer_v8 import _packed_vocabulary, _generated_tokenizer_path

    weights = tmp_path / "weights.bump"
    pieces = b"a\0\xff\0\0"
    manifest = {"vocab_size": 3, "entries": [
        dict(name="vocab_offsets", dtype="i32", file_offset=0, size=12),
        dict(name="vocab_strings", dtype="u8", file_offset=12, size=len(pieces))]}
    weights.write_bytes(struct.pack("<III", 0, 2, 4) + pieces + b"other")
    assert base64.b64decode(_packed_vocabulary(tmp_path, manifest)) == pieces
    for offsets, raw in [((0, 2, 3), pieces), ((0, 2, 4), pieces[:-1]), ((0, 2, 4), pieces[:-1]+b"x")]:
        weights.write_bytes(struct.pack("<III", *offsets) + raw)
        assert _packed_vocabulary(tmp_path, manifest) is None
    assert _generated_tokenizer_path("ck_true_bpe_encode(") is None
    assert _generated_tokenizer_path("ck_true_bpe_encode(); ck_true_bpe_decode();") == "true_bpe"
