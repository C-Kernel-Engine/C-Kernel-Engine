"""A missing measurement must never count as a model pass."""

import json
import pytest
from version.v8.scripts import bringup_checklist_v8 as checklist


def test_profile_rejects_stale_source_and_wrong_context(tmp_path):
    import hashlib
    from version.v8.scripts.checked_bundle_evidence_v8 import digest_json

    doc = {'context': 2048}
    inputs = {}
    for name, field in [('circuit.json', 'circuit_sha256'), ('generated.c', 'generated_source_sha256'),
                        ('layout.json', 'layout_sha256'), ('call.json', 'call_ir_sha256')]:
        data = json.dumps(doc).encode() if name == 'circuit.json' else name.encode()
        (tmp_path / name).write_bytes(data)
        inputs[field] = hashlib.sha256(data).hexdigest()
    (tmp_path / 'generated.so').write_bytes(b'fixture')
    identity = dict(identity_inputs=inputs, build_identity_sha256=digest_json(inputs),
                    library_sha256=hashlib.sha256(b'fixture').hexdigest())
    (tmp_path / 'build-identity.json').write_text(json.dumps(identity))
    assert checklist.verify_profile(doc, tmp_path) == identity['build_identity_sha256']
    with pytest.raises(ValueError, match='context'):
        checklist.verify_profile({'context': 128}, tmp_path)
    (tmp_path / 'generated.c').write_text('stale')
    with pytest.raises(ValueError, match='generated.c'):
        checklist.verify_profile(doc, tmp_path)


def test_worker_profile_does_not_pass_without_oracle_or_worker():
    entry = dict(circuit=dict(status='pass'), arithmetic=dict(status='pass'),
                 generated=dict(memory='pass', structure='pass', build_identity_sha256='pinned'))
    checks = dict(base=entry, draft=entry)
    runs = {'pytorch': {'1024': dict(status='pass', ranking=True, build_identity_sha256='pinned'), '2048': dict(status='blocked')}}
    profile = checklist.nano_profile(checks, runs, 2048, dict(status='pass'))
    assert profile['status'] == 'blocked' and 4096 in profile['outside_capacity']
    assert checklist.nano_profile(checks, runs, 1024, dict(status='blocked'))['status'] == 'blocked'
    assert checklist.nano_profile(checks, runs, 128, dict(status='pass'))['status'] == 'blocked'
    assert checklist.nano_profile(checks, runs, 1024, dict(status='pass'))['status'] == 'pass'
    runs['pytorch']['1024']['build_identity_sha256'] = 'different'
    assert checklist.nano_profile(checks, runs, 1024, dict(status='pass'))['status'] == 'fail'


def test_missing_evidence(tmp_path):
    assert checklist.xray(tmp_path, "gemma4", "pytorch", 1024)["status"] == "blocked"
    assert checklist.trace({}, tmp_path)["memory"] == "blocked"
    assert checklist.check_native_stage(tmp_path)["status"] == "blocked"
    assert checklist.CONTEXTS == (1024, 2048, 4096, 8192, 10240, 32768, 65536)


@pytest.mark.parametrize("fault", ["model", "tokens", "backend", "length"])
def test_reject_unrelated_capture(tmp_path, fault):
    root = tmp_path / "pytorch" / "2"
    root.mkdir(parents=True)
    subject = {"run": {"model": "gemma4", "phase": "prefill"}, "backend": "cke"}
    oracle = {"run": dict(subject["run"]), "backend": "pytorch"}
    tokens = {"subject": [1, 2], "oracle": [1, 2]}
    if fault == "model":
        oracle["run"]["model"] = "gemma3"
    if fault == "tokens":
        tokens["subject"][0] = 9
    if fault == "backend":
        oracle["backend"] = "cke"
    if fault == "length":
        tokens = {"subject": [1], "oracle": [1]}
    for name, obj in [("profile", {}), ("subject", subject), ("oracle", oracle), ("tokens", tokens)]:
        (root / (name + ".json")).write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="mismatch"):
        checklist.xray(tmp_path, "gemma4", "pytorch", 2)


def test_capture_capacity_and_token_range(tmp_path, monkeypatch):
    # Refuse unsupported prefixes before executing either runtime.
    monkeypatch.setattr(checklist.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected capture"))
    config = {"model": "qwen2", "context_length": 2048, "max_seq_len": 1024, "vocab_size": 10}
    (tmp_path / "lowered_prefill_call.json").write_text(json.dumps({"config": config}))
    plan = {"runtime": str(tmp_path), "checkpoint": str(tmp_path), "tokens": [10] * 2048}
    (tmp_path / "capture.json").write_text(json.dumps(plan))
    assert checklist.capture_pytorch(tmp_path, "qwen2", 2048)["status"] == "blocked"
    with pytest.raises(ValueError, match="invalid capture token"):
        checklist.capture_pytorch(tmp_path, "qwen2", 1024)


@pytest.mark.parametrize("timeout", [0, -1, 7201, 0.5, True])
def test_worker_budget_rejected_before_launch(timeout):
    with pytest.raises(ValueError, match="timeout"):
        checklist.run_worker_replay([], timeout)


@pytest.mark.parametrize("args", [
    ["--nano-worker-timeout", "600"],
    ["--nano-worker", "--nano-bundle", ".", "--nano-worker-timeout", "7201"],
])
def test_worker_clock_scope(monkeypatch, args, capsys):
    monkeypatch.setattr(checklist.sys, "argv", ["check", "verify", "--model", checklist.NANO, *args])
    with pytest.raises(SystemExit) as error:
        checklist.main()
    assert error.value.code == 2
    assert "--nano-worker-timeout requires" in capsys.readouterr().err


@pytest.mark.parametrize("options,limit", [([], 240), ([7200], 7200)])
def test_worker_budget_is_forwarded(tmp_path, monkeypatch, options, limit):
    (tmp_path / "ck-chat").write_bytes(b"fixture")

    def run(command, timeout):
        assert timeout == limit
        raise checklist.subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(checklist, "run_worker_replay", run)
    row = checklist.attempt(checklist.worker_probe, tmp_path, 2048, *options)
    assert row["status"] == "fail" and "TimeoutExpired" in row["reason"]


def test_worker_real_timeout_stops_descendant(tmp_path):
    # A descendant holding the replay lock would block the next verification.
    import fcntl
    lock = tmp_path / "lock"
    child = "import fcntl,sys,time; f=open(sys.argv[1],'w'); fcntl.flock(f,2); f.write('ready'); f.flush(); time.sleep(15)"
    parent = "import subprocess,sys; subprocess.run([sys.executable,'-c',*sys.argv[1:]])"
    row = checklist.attempt(checklist.run_worker_replay,
                            [checklist.sys.executable, "-c", parent, child, str(lock)], 1)
    assert row["status"] == "fail" and "TimeoutExpired" in row["reason"]
    assert lock.read_text() == "ready"
    with lock.open() as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_family_inventory_config_identity_and_drift(tmp_path):
    from version.v8.scripts import ai_families_v8 as families
    import hashlib

    target, = families.report("DeepSeek-V4.1-Flash-1214")["targets"]
    assert target["facts"]["nextn_layers"] == 3
    assert target["facts"]["vision_section"]
    assert "circuit" not in target
    assert families.verify_config(target, tmp_path) == "missing"
    path = tmp_path / target["repo"] / target["file"]
    path.parent.mkdir(parents=True)
    data = b'{"text_config":{"num_hidden_layers":40},"vision_config":{}}'
    path.write_bytes(data)
    assert families.verify_config(target, tmp_path) == "digest_mismatch"
    row = dict(target, sha256=hashlib.sha256(data).hexdigest())
    assert families.verify_config(row, tmp_path) == "facts_mismatch"
    row["facts"] = dict(layers=40, vision_section=True, mtp_section=False)
    assert families.verify_config(row, tmp_path) == "match"
    with pytest.raises(ValueError, match="unknown circuit"):
        families.report("unregistered_model")


def test_family_inventory_rejects_stale_mapping_and_incomplete_draft(tmp_path):
    from version.v8.scripts import ai_families_v8 as families

    file = tmp_path / "targets.json"
    row = dict(repo="org/repo", revision="a"*40, sha256="b"*64, file="params.json", circuit="stale")
    file.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="invalid"):
        families.read_targets({}, file)
    file.write_text(json.dumps([row, row]))
    with pytest.raises(ValueError, match="duplicate"):
        families.read_targets({"stale"}, file)
    checks = dict(base=dict(arithmetic=dict(status="pass")), draft=dict(arithmetic=dict(status="blocked")))
    assert families.status(checks, "arithmetic") == "blocked"
    assert families.status({}, "arithmetic") == "blocked"
    assert families.status(dict(status="fail"), "arithmetic") == "error"


def test_ordered_exact_does_not_imply_upstream_ranking(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from tests.replay_checked_prefixes import compare, sha256_file

    seq = SimpleNamespace(d={"vocab": 3}, values={"predictions": "scores"})
    monkeypatch.setattr(checklist, "checked_decoder", lambda *_: seq)
    ordered = dict(status="pass", ranking=True, bit_exact=True, build_identity_sha256="a"*64)
    monkeypatch.setattr(checklist, "xray", lambda *_: ordered)
    tokens = [1, 2]
    (tmp_path / "capture.json").write_text(json.dumps(dict(tokens=tokens)))
    for n in (1, 2):
        folder = tmp_path / "pytorch" / str(n)
        folder.mkdir(parents=True)
        (folder / "tokens.json").write_text(json.dumps(dict(subject=tokens[:n])))
        (folder / "ranking.json").write_text(json.dumps(dict(subject=0, oracle=0)))
        logits = folder / "scores.bin"
        np.array([2, 1, 0], np.float32).tofile(logits)
        item = dict(checkpoint_id="scores", tensor_path=str(logits), sha256=sha256_file(logits),
                    physical_shape=[3], logical_shape=[3], exported_dtype="fp32",
                    physical_axis_names=["channel"], axis_names=["channel"])
        (folder / "subject.json").write_text(json.dumps(dict(checkpoints=[item])))
    path = tmp_path / "upstream.npz"
    args = dict(model="toy", tokens=tokens, source="fixture",
                logits=np.array([[2, 1, 0], [1, 2, 0]], np.float32))
    np.savez(path, **args)
    report = compare(tmp_path, "toy", path)
    assert report["ordered_bit_exact"] and report["first_rank_difference"] == 2
    assert report["positions"][1]["upstream_margin"] == 1.0
    assert report["positions"][1]["native_gap"] == report["positions"][1]["upstream_gap"] == 1
    tied = args["logits"].copy()
    tied[1] = [2, 2, 0]
    np.savez(path, **(args | dict(logits=tied)))
    row = compare(tmp_path, "toy", path)["positions"][1]
    assert row["upstream_ties"] == 2 and row["upstream_margin"] == 0
    assert row["native_ties"] == 1 and row["native_margin"] == 1
    for change, message in [
        (dict(model="another"), "model"),
        (dict(tokens=[2, 1]), "token mismatch"),
        (dict(logits=np.zeros((2, 2), np.float32)), "invalid upstream"),
        (dict(logits=np.full((2, 3), np.nan, dtype=np.float32)), "invalid upstream"),
    ]:
        np.savez(path, **(args | change))
        with pytest.raises(ValueError, match=message):
            compare(tmp_path, "toy", path)
    np.savez(path, **args)
    ordered["bit_exact"] = False
    with pytest.raises(ValueError, match="ordered comparison"):
        compare(tmp_path, "toy", path)
    ordered["bit_exact"] = True
    logits.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum mismatch"):
        compare(tmp_path, "toy", path)


def test_verified_timing_replays_fresh_native_state(tmp_path):
    import hashlib
    from tests.test_v8_lfm2 import miniature
    from tests.test_v8_wide_decoder import fill_miniature
    from tests.wide_decoder_reference import replay_checked_sequence, time_checked_sequence
    from version.v8.scripts.checked_sequence_v8 import compile_sequence

    seq = miniature()
    layout, ir, *_ = compile_sequence(tmp_path, seq)
    memory = layout["memory"]
    arena = bytearray(memory["arena"]["total_size"])
    fill_miniature(memory, arena)
    (tmp_path / "arena.bin").write_bytes(arena)
    tokens = [7, 19, 8, 1]
    expected = []

    def record(key, native, reference):
        if key == seq.values["predictions"]:
            assert native.equal(reference)
            expected.append(hashlib.sha256(native.numpy().tobytes()).hexdigest())

    replay_checked_sequence(tmp_path, seq, ir, tokens, None,
                            boundaries={i: record for i in range(1, 5)})
    assert len(expected) == 4
    samples = time_checked_sequence(tmp_path, seq, ir, tokens, expected, 2)
    assert len(samples) == 2 and all(len(row) == 4 and min(row) >= 0 for row in samples)
    expected[-1] = "0" * 64
    with pytest.raises(ValueError, match="timed logits differ at prefix 4"):
        time_checked_sequence(tmp_path, seq, ir, tokens, expected, 1)


def test_glm_publisher_edge_order_and_missing_capture():
    from tests.xray_glm4v_pytorch_v8 import BLOCK, bindings

    keys = [suffix for suffix, _ in BLOCK] + ["rms_then_scale_hidden", "bf16_matvec_predictions"]
    items = [{"checkpoint_id": f"step{i}_{key}"} for i, key in enumerate(keys)]
    mapping = bindings(items, 1)
    assert len(mapping) == 15
    assert "<layers.0.post_attention_layernorm" in mapping.values()
    assert "layers.0" in mapping.values()
    with pytest.raises(ValueError):
        bindings(items[:-1], 1)
    items[1], items[2] = items[2], items[1]
    with pytest.raises(ValueError, match="unexpected checkpoint"):
        bindings(items, 1)


def test_glm_publisher_transient_drift_and_bad_inputs(tmp_path):
    import hashlib
    import numpy as np
    from tests.xray_glm4v_pytorch_v8 import diagnose

    path = tmp_path / "tensor"
    path.write_bytes(np.array([1, 2], dtype=np.float32).tobytes())
    mapping = {"step2_bf16_affine_q": "q", "step9_residual_add_bf16_x": "attn",
               "step15_residual_add_bf16_x": "block"}
    items = [dict(checkpoint_id=k, tensor_path=str(path), exported_dtype="fp32",
                  physical_shape=[2], logical_shape=[2], physical_axis_names=["channel"],
                  axis_names=["channel"], sha256=hashlib.sha256(path.read_bytes()).hexdigest())
             for k in mapping]
    values = dict(q=np.array([[1, 3]]), attn=np.array([[1, 2]]), block=np.array([[0, 2]]))
    result = diagnose(items, mapping, values, 1)
    assert result["first_difference"]["edge"] == "q"
    assert result["first_residual_difference"]["edge"] == "block"
    assert result["exact_residuals"] == ["step9_residual_add_bf16_x"]
    for bad in ([[1]], [[1, np.nan]]):
        with pytest.raises(ValueError, match="invalid tensors"):
            diagnose(items, mapping, dict(values, q=np.array(bad)), 1)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        diagnose(items, mapping, values, 1)


@pytest.mark.parametrize("options", [
    ["verify", "--model", "all", "--native-tool-port", "8080", "--native-tool-bundle", "."],
    ["verify", "--model", "qwen38", "--native-tool-port", "8080"],
    ["preflight", "--model", "qwen38", "--native-tool-port", "8080", "--native-tool-bundle", "."],
])
def test_native_tool_probe_requires_one_explicit_worker(monkeypatch, options):
    monkeypatch.setattr(checklist.sys, "argv", ["check", *options])
    with pytest.raises(SystemExit) as exc:
        checklist.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("family", ["lfm2", "gpt_oss", "glm4v"])
def test_isolated_native_execution(tmp_path, family):
    """Use existing generated fixtures and the same gate for every checked ABI."""
    from tests import test_v8_lfm2, test_v8_gpt_oss, test_v8_glm4v
    from tests.test_v8_wide_decoder import fill_miniature
    from version.v8.scripts.checked_sequence_v8 import compile_sequence

    builders = {
        "lfm2": test_v8_lfm2.miniature,
        "gpt_oss": test_v8_gpt_oss.miniature,
        "glm4v": lambda: test_v8_glm4v.decoder(4, template=test_v8_glm4v.miniature()),
    }
    seq = builders[family]()
    layout, *_ = compile_sequence(tmp_path, seq)
    memory = layout["memory"]
    arena = bytearray(memory["arena"]["total_size"])
    fill_miniature(memory, arena)
    bound = tmp_path / "arena.bin"
    bound.write_bytes(arena)
    report = checklist.check_native_stage(tmp_path)
    assert report["status"] == "pass", report
    assert report["native"]["status"] == "pass", report
    assert report["native"]["isolated"] is True
    assert report["native"]["generated_c_sha256"] == report["sha256"]
    assert bound.read_bytes() == arena
    if family == "lfm2":
        bound.unlink()
        assert checklist.check_native_stage(tmp_path)["status"] == "blocked"
        bound.write_bytes(b"x")
        assert checklist.check_native_stage(tmp_path)["status"] == "fail"


def test_native_ownership_and_selected_reduction():
    from version.v8.scripts.resolve_serving_bundle_v8 import plan_dependencies

    provider = dict(id="proj", _source_file="proj.json", impl={"function": "ck_proj"})
    op = dict(function="ck_proj", call_abi=dict(owner="kernel_map", kernel_id="proj",
                                               source_file="proj.json"))

    def resolve():
        return plan_dependencies([{"operations": [op]}], {"kernels": [provider]}, strict=True)

    assert resolve() == []
    provider["constraints"] = {"external_runtime": "vendor"}
    assert resolve() == ["vendor"]
    del provider["constraints"]
    provider["supported_reductions"] = {
        "fast": dict(selector="vendor", runtime_dependencies=["blas"]),
        "exact": dict(selector="serial"),
    }
    with pytest.raises(ValueError, match="selector"):
        resolve()
    op["resolved_contract"] = dict(contract_id="exact", selector="serial")
    assert resolve() == []
    op["resolved_contract"] = dict(contract_id="fast", selector="vendor")
    assert resolve() == ["blas"]
    op["function"] = "other"
    with pytest.raises(ValueError, match="changed"):
        resolve()
    del op["call_abi"]
    with pytest.raises(ValueError, match="unowned"):
        resolve()


def test_tool_probe_rejects_non_circuit_names(tmp_path):
    from server.native.tool_parity import probe

    (tmp_path / "chat_template.jinja").write_text("")
    for name in ("", "../qwen3", "/tmp/other"):
        with pytest.raises(ValueError, match="circuit basename"):
            probe(tmp_path, 8080, name)
